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


def quat_conjugate_np(q_xyzw):
    """q^{-1}??????��????????��?????????????"""
    return np.array([-q_xyzw[0], -q_xyzw[1], -q_xyzw[2], q_xyzw[3]],
                    dtype=np.float64)

def quat_mul_np(q0_xyzw, q1_xyzw):
    """
    ???????? q0 * q1
    ???? isaacgym.torch_utils.quat_mul???????????? [x,y,z,w]
    """
    x0, y0, z0, w0 = q0_xyzw
    x1, y1, z1, w1 = q1_xyzw
    return np.array([
        w0*x1 + x0*w1 + y0*z1 - z0*y1,
        w0*y1 - x0*z1 + y0*w1 + z0*x1,
        w0*z1 + x0*y1 - y0*x1 + z0*w1,
        w0*w1 - x0*x1 - y0*y1 - z0*z1,
    ], dtype=np.float64)

def quat_diff_np(q0_xyzw, q1_xyzw):
    """
    ???? torch_utils.quat_diff??
        dq = quat_mul(q1, quat_conjugate(q0))
    ?? q1 * q0^{-1}?????"?? q0 ??? q1 ?????"
    """
    return quat_mul_np(q1_xyzw, quat_conjugate_np(q0_xyzw))

def quat_to_exp_map_np(q_xyzw):
    """
    ???? torch_utils.quat_to_exp_map?????? quat_to_angle_axis????
        sin_theta = sqrt(1 - qw^2)
        angle     = 2 * acos(qw)???? normalize_angle
        axis      = [qx,qy,qz] / sin_theta
        exp_map   = angle * axis

    normalize_angle???? angle ??????? [-??, ??]
    ?? sin_theta < 1e-5 ???axis ???? [0,0,1]??angle ? 0
    ???? [x,y,z,w]????? 3??????????rad/frame??
    """
    x, y, z, w = q_xyzw
    # ???????
    w = np.clip(w, -1.0, 1.0)

    sin_theta = np.sqrt(max(1.0 - w * w, 0.0))
    angle = 2.0 * np.arccos(abs(w))       

    # normalize_angle ?? [-??, ??]
    angle = (angle + np.pi) % (2 * np.pi) - np.pi

    min_theta = 1e-5
    if sin_theta > min_theta:
        axis = np.array([x, y, z], dtype=np.float64) / sin_theta
    else:
        axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        angle = 0.0

    return (angle * axis).astype(np.float32)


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

    _SMOOTH_WIN = 19   # ???? motion_lib smooth(box_pts=19)

    def __init__(self, lumo_ip="192.168.1.105",
                 xml_file="assets/g1/g1_sim2sim_with_wrist_roll.xml",
                 redis_host="localhost", redis_port=6379):

        self.lumo_ip     = lumo_ip
        self.scale       = 0.001
        self.control_dt  = 0.02
        self._fps        = 1.0 / self.control_dt  # 50.0

        self.is_initialized      = False
        self.ground_level        = None
        self.hips_to_ground_init = None
        self.initial_root_z      = 0.793
        self._frame_count        = 0

        # ?????
        self._prev_root_pos = None
        self._filtered_vel  = np.zeros(3, dtype=np.float32)
        self._vel_alpha     = 0.4

        # ?????????????? + 19????????
        self._prev_rot_xyzw  = None
        self._ang_vel_window = deque(maxlen=self._SMOOTH_WIN)

        self.default_dof_pos = np.array([
            -0.2, 0.0, 0.0, 0.4, -0.2, 0.0,
            -0.2, 0.0, 0.0, 0.4, -0.2, 0.0,
             0.0, 0.0, 0.0,
             0.0, 0.4, 0.0, 1.2,
             0.0,-0.4, 0.0, 1.2,
        ], dtype=np.float32)

        print(f"[MuJoCo] ????: {xml_file}")
        self.mj_model = mujoco.MjModel.from_xml_path(xml_file)
        self.mj_data  = mujoco.MjData(self.mj_model)
        self.viewer   = mujoco.viewer.launch_passive(
            self.mj_model, self.mj_data,
            show_left_ui=False, show_right_ui=False)
        self.viewer.cam.distance  = 3.0
        self.viewer.cam.azimuth   = 90
        self.viewer.cam.elevation = -15
        print("[MuJoCo] ? ?????????????")

        self.r = redis.Redis(host=redis_host, port=redis_port,
                             db=0, decode_responses=True, socket_timeout=2.0)
        try:
            self.r.ping()
            print("[Redis] ? ??????")
        except redis.ConnectionError as e:
            raise RuntimeError(f"[Redis] ? {e}")

        d = np.zeros(33, dtype=np.float32)
        d[0] = 0.78
        self.r.set(REDIS_KEY_MIMIC, json.dumps(d.tolist()))
        self.r.set(REDIS_KEY_HAND,  json.dumps([0.] * 6))

        self.frame_count = 0

    def connect_lumo(self):
        LuMoSDKClient.Init()
        LuMoSDKClient.Connnect(self.lumo_ip)
        print(f"[LuMo] ? ?????? {self.lumo_ip}")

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
            print(f"[Init] Ground={self.ground_level:.3f}m  "
                  f"Hips={hips_pos[2]:.3f}m  "
                  f"Offset={self.hips_to_ground_init:.3f}m")
            self.is_initialized = True

        height_change = (hips_pos[2] - self.ground_level) - self.hips_to_ground_init
        root_pos = np.array([
            hips_pos[0], hips_pos[1],
            max(self.initial_root_z + height_change, 0.4),
        ], dtype=np.float32)

        self._frame_count += 1
        if self._frame_count % 60 == 0:
            print(f"[Frame {self._frame_count}] root_z={root_pos[2]:.3f}")

        root_rot_wxyz = self.convert_rotation_to_ros(hips.qw, hips.qx, hips.qy, hips.qz)
        root_rot_xyzw = np.array([
            root_rot_wxyz[1], root_rot_wxyz[2],
            root_rot_wxyz[3], root_rot_wxyz[0]
        ])
        return root_pos, root_rot_xyzw, root_rot_wxyz

    def extract_joints(self, motor_angles):
        mapped = {}
        for lumo_key, value in motor_angles.items():
            mapped[self.JOINT_MAP.get(lumo_key, lumo_key)] = value
        joints = np.zeros(29, dtype=np.float64)
        for i, name in enumerate(self.JOINT_ORDER):
            joints[i] = mapped.get(name, 0.0)
        return joints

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

    # ???? ??????? motion_lib + torch_utils ??????????????? ????
    def build_mimic_obs_33(self, root_pos, root_rot_xyzw,
                           dof23, left_wrist, right_wrist):

        eu = R.from_quat(root_rot_xyzw).as_euler('xyz', degrees=False)
        roll, pitch, yaw = float(eu[0]), float(eu[1]), float(eu[2])

        # ???? ????????????? + IIR ?????????????????????????????????????????????????
        if self._prev_root_pos is not None:
            vw = (root_pos - self._prev_root_pos) / self.control_dt
            cy, sy = np.cos(yaw), np.sin(yaw)#去掉了负号
            raw_vel = np.array([
                 cy*vw[0] + sy*vw[1],
                -sy*vw[0] + cy*vw[1],
                 vw[2],
            ], dtype=np.float32)
            self._filtered_vel = (self._vel_alpha * raw_vel
                                  + (1.0 - self._vel_alpha) * self._filtered_vel)
            root_vel = self._filtered_vel.copy()
        else:
            root_vel = np.zeros(3, dtype=np.float32)
        self._prev_root_pos = root_pos.copy()

        # ???? ????????????? torch_utils + motion_lib ??????????????????
        if self._prev_rot_xyzw is not None:

            dq = quat_diff_np(self._prev_rot_xyzw, root_rot_xyzw)

            exp_map = quat_to_exp_map_np(dq)

            ang_vel_world = exp_map * self._fps   # ????? 3??????

            self._ang_vel_window.append(ang_vel_world)
            ang_vel_smoothed = np.mean(self._ang_vel_window, axis=0)  # (3,)

            r_yaw     = R.from_euler('z', yaw)
            ang_vel_body = r_yaw.inv().apply(ang_vel_smoothed.astype(np.float64))
            ang_vel_z = float(np.clip(ang_vel_body[2], -5.0, 5.0))

        else:
            ang_vel_z = 0.0

        self._prev_rot_xyzw = root_rot_xyzw.copy()

        # ???? ? 25? dof_pos ????????????????????????????????????????????????????????????????????
        dof_pos_25 = np.zeros(25, dtype=np.float32)
        dof_pos_25[_OTHER_IDS] = dof23
        dof_pos_25[19] = left_wrist
        dof_pos_25[24] = right_wrist

        # ???? ? 33? ????????????????????????????????????????????????????????????????????????????????????
        mimic_33 = np.concatenate([
            [root_pos[2]],
            [roll, pitch, yaw],
            root_vel,
            [ang_vel_z],     # [7] ??? z ??????
            dof_pos_25,
        ]).astype(np.float32)

        assert mimic_33.shape == (33,)
        return mimic_33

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
            print(f"[Redis] ?{self.frame_count:5d} | "
                  f"z={mimic_33[0]:.3f} "
                  f"rpy=({mimic_33[1]:.2f},{mimic_33[2]:.2f},{mimic_33[3]:.2f}) "
                  f"vel=({mimic_33[4]:.2f},{mimic_33[5]:.2f},{mimic_33[6]:.2f}) "
                  f"ang_vel_z={mimic_33[7]:.3f}")

    def update_mocap_viewer(self, root_pos, root_rot_wxyz, joints_29):
        self.mj_data.qpos[0:3] = root_pos
        self.mj_data.qpos[3:7] = root_rot_wxyz  # [w,x,y,z]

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

    def run(self):
        self.connect_lumo()
        print("\n" + "="*55)
        print("  ? LuMo ?? TWIST ?? MuJoCo??torch_utils ????????��")
        print("  ?? Ctrl+C ???")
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

                remaining = self.control_dt - (time.time() - t_start)
                if remaining > 0:
                    time.sleep(remaining)

        except KeyboardInterrupt:
            print("\n[Main] Ctrl+C ?��?")
        finally:
            d = np.zeros(33, dtype=np.float32)
            d[0] = 0.78
            self.r.set(REDIS_KEY_MIMIC, json.dumps(d.tolist()))
            self.r.set(REDIS_KEY_HAND,  json.dumps([0.] * 6))
            self.viewer.close()
            LuMoSDKClient.Close()
            print("[LuMo] ????")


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