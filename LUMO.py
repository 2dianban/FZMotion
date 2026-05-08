#!/usr/bin/env python3
import os
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION'] = 'python'

import argparse
import time
import json
import numpy as np
from scipy.spatial.transform import Rotation as R
from collections import deque
import redis
import mujoco
import mujoco.viewer

import LuMoSDKClient

REDIS_KEY_MIMIC = "action_mimic_g1"
REDIS_KEY_HAND  = "action_hand_g1"

_WRIST_IDS = [19, 24]
_OTHER_IDS  = [i for i in range(25) if i not in _WRIST_IDS]

# ── 四元数工具函数（对齐 motion_lib 实现）──────────────────────

def quat_diff(q0, q1):
    """
    计算从 q0 到 q1 的相对旋转：q_diff = q0^{-1} * q1
    输入格式：[x, y, z, w]（scipy 约定）
    """
    r0 = R.from_quat(q0)
    r1 = R.from_quat(q1)
    return (r0.inv() * r1).as_quat()  # [x, y, z, w]

def quat_to_exp_map(q_xyzw):
    """
    四元数 → 指数映射（旋转向量），即角速度方向 × 旋转角度
    输入格式：[x, y, z, w]
    输出：3维向量，单位 rad/frame，需乘以 fps 得到 rad/s
    """
    xyz = q_xyzw[:3]
    w   = np.clip(q_xyzw[3], -1.0, 1.0)
    norm = np.linalg.norm(xyz)
    if norm < 1e-8:
        return np.zeros(3, dtype=np.float32)
    angle = 2.0 * np.arctan2(norm, w)
    return (angle / norm * xyz).astype(np.float32)


class LuMoTwistSimController:

    JOINT_MAP = {
        'L_LEG_HIP_PITCH':  'left_hip_pitch_joint',
        'L_LEG_HIP_ROLL':   'left_hip_roll_joint',
        'L_LEG_HIP_YAW':    'left_hip_yaw_joint',
        'L_LEG_KNEE':       'left_knee_joint',
        'L_LEG_ANKLE_PITCH':'left_ankle_pitch_joint',
        'L_LEG_ANKLE_ROLL': 'left_ankle_roll_joint',
        'R_LEG_HIP_PITCH':  'right_hip_pitch_joint',
        'R_LEG_HIP_ROLL':   'right_hip_roll_joint',
        'R_LEG_HIP_YAW':    'right_hip_yaw_joint',
        'R_LEG_KNEE':       'right_knee_joint',
        'R_LEG_ANKLE_PITCH':'right_ankle_pitch_joint',
        'R_LEG_ANKLE_ROLL': 'right_ankle_roll_joint',
        'WAIST_YAW':        'waist_yaw_joint',
        'WAIST_ROLL':       'waist_roll_joint',
        'WAIST_PITCH':      'waist_pitch_joint',
        'L_SHOULDER_PITCH': 'left_shoulder_pitch_joint',
        'L_SHOULDER_ROLL':  'left_shoulder_roll_joint',
        'L_SHOULDER_YAW':   'left_shoulder_yaw_joint',
        'L_ELBOW':          'left_elbow_joint',
        'L_WRIST_ROLL':     'left_wrist_roll_joint',
        'L_WRIST_PITCH':    'left_wrist_pitch_joint',
        'L_WRIST_YAW':      'left_wrist_yaw_joint',
        'R_SHOULDER_PITCH': 'right_shoulder_pitch_joint',
        'R_SHOULDER_ROLL':  'right_shoulder_roll_joint',
        'R_SHOULDER_YAW':   'right_shoulder_yaw_joint',
        'R_ELBOW':          'right_elbow_joint',
        'R_WRIST_ROLL':     'right_wrist_roll_joint',
        'R_WRIST_PITCH':    'right_wrist_pitch_joint',
        'R_WRIST_YAW':      'right_wrist_yaw_joint',
    }

    JOINT_ORDER = [
        'left_hip_pitch_joint',      'left_hip_roll_joint',      'left_hip_yaw_joint',
        'left_knee_joint',           'left_ankle_pitch_joint',   'left_ankle_roll_joint',
        'right_hip_pitch_joint',     'right_hip_roll_joint',     'right_hip_yaw_joint',
        'right_knee_joint',          'right_ankle_pitch_joint',  'right_ankle_roll_joint',
        'waist_yaw_joint',           'waist_roll_joint',          'waist_pitch_joint',
        'left_shoulder_pitch_joint', 'left_shoulder_roll_joint', 'left_shoulder_yaw_joint',
        'left_elbow_joint',          'left_wrist_roll_joint',    'left_wrist_pitch_joint',
        'left_wrist_yaw_joint',
        'right_shoulder_pitch_joint','right_shoulder_roll_joint','right_shoulder_yaw_joint',
        'right_elbow_joint',          'right_wrist_roll_joint',  'right_wrist_pitch_joint',
        'right_wrist_yaw_joint',
    ]

    # 滑动窗口大小：对齐 motion_lib 的 smooth(box_pts=19)
    _SMOOTH_WIN = 19

    def __init__(self, lumo_ip="192.168.1.105",
                 xml_file="assets/g1/g1_sim2sim_with_wrist_roll.xml",
                 redis_host="localhost", redis_port=6379):

        self.lumo_ip    = lumo_ip
        self.scale      = 0.001
        self.control_dt = 0.02   # 50Hz
        self._fps       = 1.0 / self.control_dt  # 50.0

        # ── 自适应高度 ─────────────────────────────────────────
        self.is_initialized      = False
        self.ground_level        = None
        self.hips_to_ground_init = None
        self.initial_root_z      = 0.793
        self._frame_count        = 0

        # ── 根节点速度（固定步长，IIR滤波）────────────────────
        self._prev_root_pos = None
        self._filtered_vel  = np.zeros(3, dtype=np.float32)
        self._vel_alpha     = 0.4

        # ── 角速度：四元数差分 + 19帧均值滑动窗口 ─────────────
        self._prev_rot_xyzw  = None                          # 上一帧四元数 [x,y,z,w]
        self._ang_vel_window = deque(maxlen=self._SMOOTH_WIN) # 存 3维 exp_map 值

        # default_dof_pos（23维）
        self.default_dof_pos = np.array([
            -0.2, 0.0, 0.0, 0.4, -0.2, 0.0,
            -0.2, 0.0, 0.0, 0.4, -0.2, 0.0,
             0.0, 0.0, 0.0,
             0.0, 0.4, 0.0, 1.2,
             0.0,-0.4, 0.0, 1.2,
        ], dtype=np.float32)

        # ── MuJoCo ────────────────────────────────────────────
        print(f"[MuJoCo] 加载: {xml_file}")
        self.mj_model = mujoco.MjModel.from_xml_path(xml_file)
        self.mj_data  = mujoco.MjData(self.mj_model)
        self.viewer   = mujoco.viewer.launch_passive(
            self.mj_model, self.mj_data,
            show_left_ui=False, show_right_ui=False)
        self.viewer.cam.distance  = 3.0
        self.viewer.cam.azimuth   = 90
        self.viewer.cam.elevation = -15
        print("[MuJoCo] ? 可视化窗口启动")

        # ── Redis ─────────────────────────────────────────────
        print(f"[Redis] 连接 {redis_host}:{redis_port} ...")
        self.r = redis.Redis(host=redis_host, port=redis_port,
                             db=0, decode_responses=True, socket_timeout=2.0)
        try:
            self.r.ping()
            print("[Redis] ? 连接成功")
        except redis.ConnectionError as e:
            raise RuntimeError(f"[Redis] ? {e}\n请先执行: redis-server --daemonize yes")

        d = np.zeros(33, dtype=np.float32)
        d[0] = 0.78
        self.r.set(REDIS_KEY_MIMIC, json.dumps(d.tolist()))
        self.r.set(REDIS_KEY_HAND,  json.dumps([0.] * 6))
        print(f"[Redis] key='{REDIS_KEY_MIMIC}' 已初始化")

        self.frame_count = 0

    # ── LuMo 连接 ─────────────────────────────────────────────
    def connect_lumo(self):
        LuMoSDKClient.Init()
        LuMoSDKClient.Connnect(self.lumo_ip)
        print(f"[LuMo] ? 已连接 {self.lumo_ip}")

    # ── 骨骼查找 ──────────────────────────────────────────────
    def find_bone(self, skeleton, name_contains):
        if isinstance(name_contains, list):
            for pattern in name_contains:
                for bone in skeleton.skeletonBones:
                    if pattern.lower() in bone.Name.lower():
                        return bone
            return None
        for bone in skeleton.skeletonBones:
            if name_contains.lower() in bone.Name.lower():
                return bone
        return None

    # ── 坐标转换 ──────────────────────────────────────────────
    def convert_position_to_ros(self, pos):
        return np.array([pos[2], pos[0], pos[1]], dtype=np.float64)

    def convert_rotation_to_ros(self, qw, qx, qy, qz):
        q = np.array([qw, qx, qy, qz], dtype=np.float64)
        q /= np.linalg.norm(q)
        r = R.from_quat([qx, qy, qz, qw])
        rot_mat = r.as_matrix()
        T = np.array([[0,0,1],[1,0,0],[0,1,0]], dtype=np.float64)
        new_rot_mat = T @ rot_mat @ T.T
        new_r = R.from_matrix(new_rot_mat)
        new_q = new_r.as_quat()  # [x,y,z,w]
        return np.array([new_q[3], new_q[0], new_q[1], new_q[2]], dtype=np.float64)

    # ── 脚部位置获取 ──────────────────────────────────────────
    def get_foot_positions(self, skeleton):
        left_foot = (self.find_bone(skeleton, "left_foot") or
                     self.find_bone(skeleton, "l_foot") or
                     self.find_bone(skeleton, "left_ankle") or
                     self.find_bone(skeleton, "l_ankle"))
        right_foot = (self.find_bone(skeleton, "right_foot") or
                      self.find_bone(skeleton, "r_foot") or
                      self.find_bone(skeleton, "right_ankle") or
                      self.find_bone(skeleton, "r_ankle"))
        left_pos = right_pos = None
        if left_foot:
            raw = np.array([left_foot.X, left_foot.Y, left_foot.Z]) * self.scale
            left_pos = self.convert_position_to_ros(raw)
        if right_foot:
            raw = np.array([right_foot.X, right_foot.Y, right_foot.Z]) * self.scale
            right_pos = self.convert_position_to_ros(raw)
        return left_pos, right_pos

    # ── 根节点提取 ────────────────────────────────────────────
    def extract_root(self, skeleton):
        hips = self.find_bone(skeleton, "hips")
        if hips is None:
            hips = skeleton.skeletonBones[1]

        hips_raw = np.array([hips.X, hips.Y, hips.Z], dtype=np.float64) * self.scale
        hips_pos = self.convert_position_to_ros(hips_raw)

        left_foot_pos, right_foot_pos = self.get_foot_positions(skeleton)

        if not self.is_initialized:
            foot_heights = []
            if left_foot_pos  is not None: foot_heights.append(left_foot_pos[2])
            if right_foot_pos is not None: foot_heights.append(right_foot_pos[2])
            self.ground_level        = min(foot_heights) if foot_heights else hips_pos[2] - 0.85
            self.hips_to_ground_init = hips_pos[2] - self.ground_level
            print(f"[Init] Ground level: {self.ground_level:.3f}m")
            print(f"[Init] Initial hips height: {hips_pos[2]:.3f}m")
            print(f"[Init] Hips-to-ground offset: {self.hips_to_ground_init:.3f}m")
            self.is_initialized = True

        current_hips_to_ground = hips_pos[2] - self.ground_level
        height_change = current_hips_to_ground - self.hips_to_ground_init

        root_pos = np.array([
            hips_pos[0],
            hips_pos[1],
            self.initial_root_z + height_change,
        ], dtype=np.float32)

        if root_pos[2] < 0.4:
            root_pos[2] = 0.4

        self._frame_count += 1
        if self._frame_count % 60 == 0:
            print(f"[Frame {self._frame_count}] "
                  f"hips_z={hips_pos[2]:.3f}, "
                  f"above_ground={current_hips_to_ground:.3f}, "
                  f"height_change={height_change:+.3f}, "
                  f"root_z={root_pos[2]:.3f}")

        root_rot_wxyz = self.convert_rotation_to_ros(hips.qw, hips.qx, hips.qy, hips.qz)
        root_rot_xyzw = np.array([
            root_rot_wxyz[1], root_rot_wxyz[2],
            root_rot_wxyz[3], root_rot_wxyz[0]
        ])

        return root_pos, root_rot_xyzw, root_rot_wxyz

    # ── 关节角提取 ────────────────────────────────────────────
    def extract_joints(self, motor_angles):
        mapped = {}
        for lumo_key, value in motor_angles.items():
            g1_key = self.JOINT_MAP.get(lumo_key, lumo_key)
            mapped[g1_key] = value
        joints = np.zeros(29, dtype=np.float64)
        for i, name in enumerate(self.JOINT_ORDER):
            joints[i] = mapped.get(name, 0.0)
        return joints

    # ── 29维 → 23维 ──────────────────────────────────────────
    def map_29_to_23(self, joints_29):
        g1 = self.default_dof_pos.copy()
        g1[0:6]   = joints_29[0:6]
        g1[6:12]  = joints_29[6:12]
        g1[12]    = joints_29[12]
        g1[13]    = joints_29[13]
        g1[14]    = joints_29[14]
        g1[15:19] = joints_29[15:19]
        g1[19:23] = joints_29[22:26]
        return g1

    # ── 构造33维 mimic_obs ───────────────────────────────────
    def build_mimic_obs_33(self, root_pos, root_rot_xyzw,
                           dof23, left_wrist, right_wrist):
        """
        [7] 位角速度计算，完全对齐 motion_lib._load_motions：
          Step1: quat_diff(q_prev, q_curr)     → 相邻帧相对旋转
          Step2: quat_to_exp_map(q_diff)       → 指数映射（旋转向量）
          Step3: × fps                         → rad/s
          Step4: 推入 deque(maxlen=19)          → 19帧均值滤波
          Step5: 旋转到体系（yaw-aligned），取 z 分量
        """
        eu = R.from_quat(root_rot_xyzw).as_euler('xyz', degrees=False)
        roll, pitch, yaw = float(eu[0]), float(eu[1]), float(eu[2])

        # ── 线速度（固定步长 + IIR）─────────────────────────
        if self._prev_root_pos is not None:
            vw = (root_pos - self._prev_root_pos) / self.control_dt
            cy, sy = np.cos(yaw), np.sin(yaw)#去掉负号，因为方向相反了
            raw_vel = np.array([
                 cy * vw[0] + sy * vw[1],
                -sy * vw[0] + cy * vw[1],
                 vw[2],
            ], dtype=np.float32)
            self._filtered_vel = (self._vel_alpha * raw_vel
                                  + (1.0 - self._vel_alpha) * self._filtered_vel)
            root_vel = self._filtered_vel.copy()
        else:
            root_vel = np.zeros(3, dtype=np.float32)
        self._prev_root_pos = root_pos.copy()

        # ── 角速度：四元数差分 + 指数映射 + 19帧均值滤波 ────
        if self._prev_rot_xyzw is not None:
            # Step1+2: 差分 → 指数映射（世界系，3维）
            q_diff   = quat_diff(self._prev_rot_xyzw, root_rot_xyzw)
            exp_map  = quat_to_exp_map(q_diff)          # rad/frame

            # Step3: 转换为 rad/s
            ang_vel_world = exp_map * self._fps          # shape (3,)

            # Step4: 推入滑动窗口
            self._ang_vel_window.append(ang_vel_world)

            # 19帧均值（窗口未满时用现有帧均值，与 motion_lib padding 行为一致）
            ang_vel_smoothed = np.mean(self._ang_vel_window, axis=0)  # (3,)

            # Step5: 旋转到 yaw-aligned 体系，取 z 分量
            # quat_rotate_inverse 等价于：R_yaw^{-1} @ v
            r_yaw = R.from_euler('z', yaw)
            ang_vel_body = r_yaw.inv().apply(ang_vel_smoothed)
            ang_vel_z = float(ang_vel_body[2])

            # 限幅保护（正常转身 ±5 rad/s，宽裕留量）
            ang_vel_z = float(np.clip(ang_vel_z, -5.0, 5.0))
        else:
            ang_vel_z = 0.0

        self._prev_rot_xyzw = root_rot_xyzw.copy()

        # ── 拼 25维 dof_pos ──────────────────────────────────
        dof_pos_25 = np.zeros(25, dtype=np.float32)
        dof_pos_25[_OTHER_IDS] = dof23
        dof_pos_25[19] = left_wrist
        dof_pos_25[24] = right_wrist

        # ── 拼 33维 ──────────────────────────────────────────
        mimic_33 = np.concatenate([
            [root_pos[2]],        # [0]   根节点高度 z
            [roll, pitch, yaw],   # [1:4] 骨盆姿态
            root_vel,             # [4:7] 体系线速度
            [ang_vel_z],          # [7]   体系 z 轴角速度（对齐 motion_lib）
            dof_pos_25,           # [8:33] 关节角
        ]).astype(np.float32)

        assert mimic_33.shape == (33,)
        return mimic_33

    # ── 写 Redis ──────────────────────────────────────────────
    def send_to_redis(self, root_pos, root_rot_xyzw, joints_29):
        dof23       = self.map_29_to_23(joints_29).astype(np.float32)
        left_wrist  = float(joints_29[19]) if len(joints_29) > 19 else 0.0
        right_wrist = float(joints_29[26]) if len(joints_29) > 26 else 0.0

        mimic_33 = self.build_mimic_obs_33(
            root_pos, root_rot_xyzw, dof23, left_wrist, right_wrist)

        pipe = self.r.pipeline(transaction=False)
        pipe.set(REDIS_KEY_MIMIC, json.dumps(mimic_33.tolist()))
        pipe.set(REDIS_KEY_HAND,  json.dumps([0.] * 6))
        pipe.execute()

        self.frame_count += 1
        if self.frame_count % 150 == 0:
            print(f"[Redis] 帧{self.frame_count:5d} | "
                  f"z={mimic_33[0]:.3f} "
                  f"rpy=({mimic_33[1]:.2f},{mimic_33[2]:.2f},{mimic_33[3]:.2f}) "
                  f"vel=({mimic_33[4]:.2f},{mimic_33[5]:.2f},{mimic_33[6]:.2f}) "
                  f"ang_vel_z={mimic_33[7]:.3f} "
                  f"腿L={mimic_33[8:11].round(2)} "
                  f"臂L={mimic_33[23:27].round(2)}")

    # ── MuJoCo 可视化 ─────────────────────────────────────────
    def update_mocap_viewer(self, root_pos, root_rot_wxyz, joints_29):
        self.mj_data.qpos[0:3] = root_pos
        self.mj_data.qpos[3]   = root_rot_wxyz[0]
        self.mj_data.qpos[4]   = root_rot_wxyz[1]
        self.mj_data.qpos[5]   = root_rot_wxyz[2]
        self.mj_data.qpos[6]   = root_rot_wxyz[3]

        qpos_joints = np.zeros(25, dtype=np.float64)
        qpos_joints[0:6]   = joints_29[0:6]
        qpos_joints[6:12]  = joints_29[6:12]
        qpos_joints[12:15] = joints_29[12:15]
        qpos_joints[15:19] = joints_29[15:19]
        qpos_joints[19]    = joints_29[19]
        qpos_joints[20:24] = joints_29[22:26]
        qpos_joints[24]    = joints_29[26]

        self.mj_data.qpos[7:32] = qpos_joints
        self.mj_data.qvel[:] = 0
        mujoco.mj_forward(self.mj_model, self.mj_data)

        try:
            pelvis_id = self.mj_model.body("pelvis").id
            self.viewer.cam.lookat = self.mj_data.xpos[pelvis_id]
        except Exception:
            pass

        self.viewer.sync()

    # ── 主循环 ────────────────────────────────────────────────
    def run(self):
        self.connect_lumo()

        print("\n" + "="*55)
        print("  ? LuMo → TWIST → MuJoCo 仿真（四元数角速度版）")
        print("  按 Ctrl+C 退出")
        print("="*55 + "\n")

        try:
            while self.viewer.is_running():
                t_start = time.time()

                frame = LuMoSDKClient.ReceiveData(0)
                if frame is None or not frame.skeletons:
                    self.viewer.sync()
                    time.sleep(0.001)
                    continue

                for skeleton in frame.skeletons:
                    if not skeleton.IsTrack:
                        continue

                    r_pos, r_rot_xyzw, r_rot_wxyz = self.extract_root(skeleton)
                    d_pos = self.extract_joints(skeleton.MotorAngle)

                    self.send_to_redis(r_pos, r_rot_xyzw, d_pos)
                    self.update_mocap_viewer(r_pos, r_rot_wxyz, d_pos)

                elapsed = time.time() - t_start
                remaining = self.control_dt - elapsed
                if remaining > 0:
                    time.sleep(remaining)

        except KeyboardInterrupt:
            print("\n[Main] Ctrl+C 中断")
        finally:
            d = np.zeros(33, dtype=np.float32)
            d[0] = 0.78
            self.r.set(REDIS_KEY_MIMIC, json.dumps(d.tolist()))
            self.r.set(REDIS_KEY_HAND,  json.dumps([0.] * 6))
            print("[Redis] 已写回默认姿态")
            self.viewer.close()
            LuMoSDKClient.Close()
            print("[LuMo] 已关闭")


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--lumo-ip',    default='192.168.1.105')
    parser.add_argument('--xml-file',   default='assets/g1/g1_sim2sim_with_wrist_roll.xml')
    parser.add_argument('--redis-host', default='localhost')
    parser.add_argument('--redis-port', type=int, default=6379)
    args = parser.parse_args()

    LuMoTwistSimController(
        lumo_ip=args.lumo_ip,
        xml_file=args.xml_file,
        redis_host=args.redis_host,
        redis_port=args.redis_port,
    ).run()


if __name__ == "__main__":
    main()