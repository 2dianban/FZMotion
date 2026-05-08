#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
import threading
import time
import sys
import select
import termios
import tty
from pathlib import Path
from typing import Optional

import numpy as np
import mujoco
import mujoco.viewer
import redis
from scipy.spatial.transform import Rotation as R

try:
    from config import REBOCAP_TO_G1_MAPPING, ROOT_HEIGHT_OFFSET, ROOT_ROTATION_CONFIG
except ImportError as e:
    print(f"❌ 导入 config.py 失败: {e}")
    sys.exit(1)


# ── Redis Key ─────────────────────────────────────────────────
REDIS_KEY_MIMIC = "action_mimic_g1"
REDIS_KEY_HAND  = "action_hand_g1"
REDIS_KEY_STATE = "state_body_g1"

_WRIST_IDS = [19, 24]
_OTHER_IDS  = [i for i in range(25) if i not in _WRIST_IDS]

DOF_NAMES_23 = [
    "left_hip_pitch_joint",    "left_hip_roll_joint",    "left_hip_yaw_joint",
    "left_knee_joint",         "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint",   "right_hip_roll_joint",   "right_hip_yaw_joint",
    "right_knee_joint",        "right_ankle_pitch_joint","right_ankle_roll_joint",
    "waist_yaw_joint",         "waist_roll_joint",        "waist_pitch_joint",
    "left_shoulder_pitch_joint",  "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",    "left_elbow_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",   "right_elbow_joint",
]
assert len(DOF_NAMES_23) == 23


# ════════════════════════════════════════════════════════════════
# Unity → ROS 坐标系转换（旋转矩阵方式，与 lumo_twist_sim.py 完全一致）
# ════════════════════════════════════════════════════════════════

class UnityToROSConverter:
    """
    Unity（左手系）→ ROS/MuJoCo（右手系）坐标转换。

    使用旋转矩阵基变换 T @ R @ T^T，与 lumo_twist_sim.py 的
    convert_rotation_to_ros / convert_position_to_ros 逻辑完全对齐。

    坐标轴映射：
      Unity:  X右,  Y上,  Z前
      ROS:    X前,  Y左,  Z上

    变换矩阵 T：
      ROS.X =  Unity.Z  → T 第0行: [ 0, 0, 1]
      ROS.Y = -Unity.X  → T 第1行: [-1, 0, 0]
      ROS.Z =  Unity.Y  → T 第2行: [ 0, 1, 0]

    旋转变换：R_ros = T @ R_unity @ T^T
    位置变换：pos_ros = T @ pos_unity
    """

    T = np.array([
        [ 0,  0,  1],
        [-1,  0,  0],
        [ 0,  1,  0],
    ], dtype=np.float64)

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        if enabled:
            print("🔄 Unity→ROS 坐标转换：已启用（旋转矩阵方式，与 lumo_twist_sim.py 对齐）")
        else:
            print("⏭️  Unity→ROS 坐标转换：已跳过（数据已为 ROS 坐标系）")

    def position(self, unity_pos) -> np.ndarray:
        """
        位置转换：pos_ros = T @ pos_unity
        输入: array-like [x, y, z] (Unity)
        输出: ndarray [x, y, z] (ROS)
        """
        p = np.asarray(unity_pos, dtype=np.float64)
        if not self.enabled:
            return p
        return self.T @ p

    def quaternion(self, unity_quat) -> np.ndarray:
        """
        四元数转换（旋转矩阵基变换）：
          1. Unity 四元数 → 旋转矩阵 R_unity
          2. 基变换：R_ros = T @ R_unity @ T^T
          3. R_ros → ROS 四元数

        与 lumo_twist_sim.py convert_rotation_to_ros() 完全等价。

        输入: array-like [x, y, z, w] (Unity, scipy 格式)
        输出: ndarray [x, y, z, w] (ROS, scipy 格式)
        """
        q = np.asarray(unity_quat, dtype=np.float64)
        if not self.enabled:
            return q

        norm = np.linalg.norm(q)
        if norm < 1e-8:
            return np.array([0., 0., 0., 1.], dtype=np.float64)
        q = q / norm

        rot_mat = R.from_quat(q).as_matrix()
        new_rot_mat = self.T @ rot_mat @ self.T.T
        new_q = R.from_matrix(new_rot_mat).as_quat()
        return new_q.astype(np.float64)

    def velocity(self, unity_vel) -> np.ndarray:
        """
        速度转换：vel_ros = T @ vel_unity
        输入: array-like [vx, vy, vz] (Unity)
        输出: ndarray [vx, vy, vz] (ROS)
        """
        v = np.asarray(unity_vel, dtype=np.float64)
        if not self.enabled:
            return v
        return self.T @ v

    def pose24(self, unity_pose24) -> list:
        return [self.quaternion(q) for q in unity_pose24]

    def convert_mocap_frame(self, mocap: dict) -> dict:
        if not self.enabled or mocap is None:
            return mocap
        result = dict(mocap)
        if 'tran' in mocap:
            result['tran'] = self.position(mocap['tran']).tolist()
        if 'pose24' in mocap:
            result['pose24'] = self.pose24(mocap['pose24'])
        return result


# ════════════════════════════════════════════════════════════════
# 数学工具
# ════════════════════════════════════════════════════════════════

def normalize(v):
    n = np.linalg.norm(v)
    return v if n < 1e-8 else v / n

def quat_mul(q1, q2):
    x1,y1,z1,w1 = q1;  x2,y2,z2,w2 = q2
    return np.array([w1*x2+x1*w2+y1*z2-z1*y2,
                     w1*y2-x1*z2+y1*w2+z1*x2,
                     w1*z2+x1*y2-y1*x2+z1*w2,
                     w1*w2-x1*x2-y1*y2-z1*z2])

def quat_conj(q):
    return np.array([-q[0],-q[1],-q[2],q[3]])

def relative_quat(child, parent):
    return quat_mul(quat_conj(normalize(np.array(parent))),
                    normalize(np.array(child)))

def quat_to_euler_dict(q):
    try:
        eu = R.from_quat(normalize(np.array(q))).as_euler('xyz', degrees=False)
        return {'x': float(eu[0]), 'y': float(eu[1]), 'z': float(eu[2])}
    except Exception:
        return {'x': 0., 'y': 0., 'z': 0.}

def quat_to_rpy(q):
    eu = R.from_quat(normalize(np.array(q))).as_euler('xyz', degrees=False)
    return float(eu[0]), float(eu[1]), float(eu[2])


# ════════════════════════════════════════════════════════════════
# 键盘
# ════════════════════════════════════════════════════════════════

class KeyboardHandler:
    def __init__(self): self._old = None
    def start(self):
        try: self._old = termios.tcgetattr(sys.stdin); tty.setcbreak(sys.stdin.fileno())
        except termios.error: self._old = None
    def stop(self):
        if self._old:
            try: termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._old)
            except: pass
    def check_key(self):
        if select.select([sys.stdin],[],[],0)==([sys.stdin],[],[]):
            return sys.stdin.read(1)
        return None


# ════════════════════════════════════════════════════════════════
# WebSocket 接收器
# ════════════════════════════════════════════════════════════════

class RemoteReceiver:
    def __init__(self):
        self._lock = threading.Lock()
        self._data = None
        self.running = self.connected = False

    def connect(self, url):
        self._url = url; self.running = True
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(self._listen())

    async def _listen(self):
        import websockets
        while self.running:
            try:
                print(f"🔗 连接 {self._url} ...")
                async with websockets.connect(self._url, ping_interval=20, ping_timeout=10) as ws:
                    print("✅ ReboCap 已连接！"); self.connected = True
                    async for msg in ws:
                        if not self.running: break
                        try:
                            with self._lock: self._data = json.loads(msg)
                        except: pass
            except Exception as e:
                self.connected = False
                print(f"⚠️  断开: {e}，3s 后重试..."); await asyncio.sleep(3)

    def get_latest(self):
        with self._lock: return self._data

    def stop(self): self.running = False


# ════════════════════════════════════════════════════════════════
# 动作转换器
# ════════════════════════════════════════════════════════════════

class MotionConverter:
    def __init__(self, model=None):
        self.model = model
        self.joint_map = {}
        if model:
            for i in range(model.njnt):
                n = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
                if n:
                    self.joint_map[n] = {'qpos_idx': model.jnt_qposadr[i],
                                          'joint_id': i}
        self.neutral_pose = None
        self.is_calibrated = False
        self._limits = self._build_limits()
        self._prev_dof = None
        self._prev_t   = time.time()

    def _build_limits(self):
        lim = {}
        if not self.model: return lim
        for n in DOF_NAMES_23:
            if n in self.joint_map:
                jid = self.joint_map[n]['joint_id']
                if self.model.jnt_limited[jid]:
                    lo, hi = self.model.jnt_range[jid]
                    lim[n] = (float(lo), float(hi))
        return lim

    def calibrate(self, frames):
        if not frames: return False
        print(f"📐 处理 {len(frames)} 帧...")
        acc = np.zeros((24, 4))
        for f in frames:
            poses = np.array(f['pose24'])
            for i in range(len(poses)):
                q = normalize(poses[i])
                if acc[i].dot(q) < 0: q = -q
                acc[i] += q
        self.neutral_pose = [normalize(acc[i]).tolist() for i in range(24)]
        self.is_calibrated = True
        print("✅ T-Pose 校准完成！")
        return True

    def _joint_angle(self, m, pose24):
        ci, pi = m['sensor'], m.get('parent_sensor')
        if ci >= len(pose24): return 0.
        cq  = normalize(np.array(pose24[ci]))
        rel = (relative_quat(cq, pose24[pi])
               if pi is not None and pi < len(pose24) else cq)
        if self.is_calibrated and self.neutral_pose:
            rel = relative_quat(rel, self.neutral_pose[ci])
        eu  = quat_to_euler_dict(rel)
        ang = eu[m['axis']] * m.get('scale', 1.0) + m.get('offset', 0.0)
        n   = m['joint']
        if n in self._limits:
            ang = float(np.clip(ang, *self._limits[n]))
        return float(ang)

    def compute_dof23_and_wrists(self, pose24):
        joints = {m['joint']: self._joint_angle(m, pose24)
                  for m in REBOCAP_TO_G1_MAPPING}
        dof23  = np.array([joints.get(n, 0.) for n in DOF_NAMES_23], dtype=np.float32)
        now = time.time(); dt = max(now - self._prev_t, 1e-3); self._prev_t = now
        if self._prev_dof is not None:
            mx = 3. * np.pi * dt
            dof23 = self._prev_dof + np.clip(dof23 - self._prev_dof, -mx, mx)
        self._prev_dof = dof23.copy()
        return dof23, float(joints.get('left_wrist_roll_joint', 0.)), \
                      float(joints.get('right_wrist_roll_joint', 0.))

    def to_qpos(self, mocap, qpos):
        q = qpos.copy()
        if not mocap or 'pose24' not in mocap: return q
        p24 = mocap['pose24']
        if 'tran' in mocap:
            t = mocap['tran']
            q[0], q[1] = float(t[0]), float(t[1])
            q[2] = float(t[2]) + ROOT_HEIGHT_OFFSET
        pq = p24[0]
        rq = (relative_quat(pq, self.neutral_pose[0])
              if self.is_calibrated else normalize(np.array(pq)))

        # 坐标转换后轴已对齐 ROS/MuJoCo，直接用 xyz 对应 roll/pitch/yaw
        eu = quat_to_euler_dict(rq)
        re = [eu['x'] if ROOT_ROTATION_CONFIG.get('use_roll',  False) else 0.,
              eu['y'] if ROOT_ROTATION_CONFIG.get('use_pitch', False) else 0.,
              eu['z'] if ROOT_ROTATION_CONFIG.get('use_yaw',   True)  else 0.]
        rr = R.from_euler('xyz', re).as_quat()
        q[3],q[4],q[5],q[6] = rr[3],rr[0],rr[1],rr[2]
        for m in REBOCAP_TO_G1_MAPPING:
            n = m['joint']
            if n in self.joint_map:
                q[self.joint_map[n]['qpos_idx']] = self._joint_angle(m, p24)
        return q

    def ground_clamp(self, data, offset=0.045):
        if not self.model: return
        mujoco.mj_kinematics(self.model, data)
        try:
            lz = data.body('left_ankle_roll_link').xpos[2]
            rz = data.body('right_ankle_roll_link').xpos[2]
            mn = min(lz, rz)
            if mn < offset: data.qpos[2] += (offset - mn)
        except: pass

    def reset_vel(self): self._prev_dof = None


# ════════════════════════════════════════════════════════════════
# 构造33维 mimic_obs
# ════════════════════════════════════════════════════════════════

def build_mimic_obs_33(mocap, conv, prev_root, dt):
    pose24 = mocap.get('pose24', [])
    tran   = mocap.get('tran',   [0., 0., 0.])

    root_pos = np.array([float(tran[0]),
                          float(tran[1]),
                          float(tran[2]) + ROOT_HEIGHT_OFFSET], dtype=np.float32)

    pq = pose24[0] if pose24 else [0.,0.,0.,1.]
    if conv.is_calibrated and conv.neutral_pose:
        pq = relative_quat(np.array(pq), conv.neutral_pose[0])
    roll, pitch, yaw = quat_to_rpy(pq)

    if prev_root is not None and dt > 1e-4:
        vw = (root_pos - prev_root) / dt
        cy, sy = np.cos(-yaw), np.sin(-yaw)
        root_vel = np.array([cy*vw[0]+sy*vw[1], -sy*vw[0]+cy*vw[1], vw[2]], dtype=np.float32)
    else:
        root_vel = np.zeros(3, dtype=np.float32)

    dof23, lw, rw = conv.compute_dof23_and_wrists(pose24)

    dof_pos_25 = np.zeros(25, dtype=np.float32)
    dof_pos_25[_OTHER_IDS] = dof23
    dof_pos_25[19] = lw
    dof_pos_25[24] = rw

    mimic_33 = np.concatenate([
        [root_pos[2]],
        [roll, pitch, yaw],
        root_vel,
        [0.],
        dof_pos_25,
    ]).astype(np.float32)

    assert mimic_33.shape == (33,)
    return mimic_33, root_pos


# ════════════════════════════════════════════════════════════════
# Redis 发送器
# ════════════════════════════════════════════════════════════════

class RedisSender:
    def __init__(self, host='localhost', port=6379):
        self.r = redis.Redis(host=host, port=port, db=0,
                             decode_responses=True, socket_timeout=2.0)
        self.r.ping()
        self.frame = 0
        d = np.zeros(33, dtype=np.float32); d[0] = 0.78
        self.r.set(REDIS_KEY_MIMIC, json.dumps(d.tolist()))
        self.r.set(REDIS_KEY_HAND,  json.dumps([0.]*6))
        print(f"[Redis] ✅ 连接成功，key='{REDIS_KEY_MIMIC}' 已初始化")

    def send(self, mimic_33):
        p = self.r.pipeline(transaction=False)
        p.set(REDIS_KEY_MIMIC, json.dumps(mimic_33.tolist()))
        p.set(REDIS_KEY_HAND,  json.dumps([0.]*6))
        p.execute()
        self.frame += 1
        if self.frame % 150 == 0:
            print(f"[Redis] 帧{self.frame:5d} | "
                  f"z={mimic_33[0]:.3f} "
                  f"rpy=({mimic_33[1]:.2f},{mimic_33[2]:.2f},{mimic_33[3]:.2f}) "
                  f"腿={mimic_33[8:11].round(2)} 臂={mimic_33[23:27].round(2)}")

    def shutdown(self):
        d = np.zeros(33, dtype=np.float32); d[0] = 0.78
        self.r.set(REDIS_KEY_MIMIC, json.dumps(d.tolist()))
        print("[Redis] 已写回默认姿态")


# ════════════════════════════════════════════════════════════════
# 校准
# ════════════════════════════════════════════════════════════════

def run_calibration(rx, coord_conv, duration=3.0):
    print("\n" + "="*50)
    print("  T-Pose 校准：双臂平伸呈 T 字形")
    print("  按 ENTER 开始采集...")
    input()
    buf, last, end = [], None, time.time() + duration
    while time.time() < end:
        d = rx.get_latest()
        if d and d is not last: buf.append(d); last = d
        print(f"\r  ⏳ {duration-(end-time.time()):.1f}/{duration:.1f}s  帧:{len(buf)}",
              end="", flush=True)
        time.sleep(0.033)
    print(f"\n  ✅ 完成，共 {len(buf)} 帧")
    if len(buf) < 30:
        print("  ⚠️  帧数较少，建议重新校准")
    # 校准帧同样经过坐标转换，保证 neutral_pose 与后续数据坐标系一致
    return [coord_conv.convert_mocap_frame(f) for f in buf]


# ════════════════════════════════════════════════════════════════
# 主程序
# ════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--host",           default="192.168.1.105")
    parser.add_argument("--port",           type=int, default=8080)
    parser.add_argument("--model_path",     default="xml/scene.xml")
    parser.add_argument("--calibrate",      action="store_true")
    parser.add_argument("--redis_host",     default="localhost")
    parser.add_argument("--redis_port",     type=int, default=6379)
    parser.add_argument("--switch_delay",   type=float, default=3.0)
    parser.add_argument("--no_unity_coord", action="store_true",
                        help="跳过 Unity→ROS 坐标系转换")
    args = parser.parse_args()

    coord_conv = UnityToROSConverter(enabled=not args.no_unity_coord)

    rx = RemoteReceiver()
    rx.connect(f"ws://{args.host}:{args.port}")
    print("⏳ 等待 ReboCap 数据...")
    dl = time.time() + 15.
    while not rx.get_latest():
        if time.time() > dl: print("❌ 超时，检查 ReboCap 连接"); sys.exit(1)
        time.sleep(0.1)
    print("✅ 数据流就绪！")

    p = Path(args.model_path)
    if not p.exists():
        print(f"⚠️  MuJoCo 模型不存在: {p}，仅运行无可视化模式")
        model = data = None
    else:
        model = mujoco.MjModel.from_xml_path(str(p))
        data  = mujoco.MjData(model)
        print(f"✅ MuJoCo 模型: {p.name}")
    conv = MotionConverter(model)

    if args.calibrate:
        converted_frames = run_calibration(rx, coord_conv)
        conv.calibrate(converted_frames)
    else:
        print("⚠️  未校准（建议加 --calibrate）")

    sender = None
    try:
        sender = RedisSender(args.redis_host, args.redis_port)
        print("\n" + "!"*55)
        print("  低层控制器启动命令：")
        print("  python server_low_level_policy_sim.py \\")
        print("         --policy_path assets/twist_general_motion_tracker.pt")
        print("!"*55 + "\n")
    except Exception as e:
        print(f"⚠️  Redis 连接失败: {e}，仅运行仿真预览模式")

    kb = KeyboardHandler(); kb.start()

    print("\n" + "="*55)
    print("  🤖 WEBRECEIVER REDIS BRIDGE 就绪")
    print(f"  坐标转换: {'Unity→ROS 旋转矩阵（与lumo_twist_sim.py一致）' if coord_conv.enabled else '已跳过'}")
    print("  [r] 开始遥操作  [s] 返回仿真  [q] 退出")
    print("="*55 + "\n")

    mode = "SIMULATION"
    switch_t = None
    prev_root: Optional[np.ndarray] = None
    prev_t = time.time()

    def get_converted_mocap():
        raw = rx.get_latest()
        return None if raw is None else coord_conv.convert_mocap_frame(raw)

    try:
        if model and data:
            with mujoco.viewer.launch_passive(model, data) as viewer:
                viewer.cam.azimuth=90; viewer.cam.elevation=-15
                viewer.cam.distance=3.; viewer.cam.lookat[:]=[0.,0.,0.8]
                while viewer.is_running():
                    key = kb.check_key()
                    if key == 'q': break
                    elif key == 'r' and mode == "SIMULATION":
                        if sender:
                            conv.reset_vel(); prev_root = None
                            switch_t = time.time(); mode = "SWITCHING"
                            print(f"\n🚀 {args.switch_delay}s 后开始遥操作...")
                    elif key == 's' and mode != "SIMULATION":
                        mode = "SIMULATION"; print("↩️  切回仿真预览")

                    mocap = get_converted_mocap()
                    if mocap:
                        data.qpos[:] = conv.to_qpos(mocap, data.qpos)
                        data.qvel[:] = 0
                        conv.ground_clamp(data)
                    mujoco.mj_forward(model, data)
                    viewer.sync()

                    now = time.time(); dt = now - prev_t; prev_t = now

                    if mode == "SWITCHING" and switch_t:
                        rem = args.switch_delay - (now - switch_t)
                        if rem > 0:
                            print(f"\r⏳ {rem:.1f}s ...", end="", flush=True)
                        else:
                            print(); mode = "TELEOP"
                            print("="*55)
                            print("✅ 遥操作已启动！")
                            print(f"   写入 Redis: '{REDIS_KEY_MIMIC}'")
                            print("   [s] 暂停  [q] 退出")
                            print("="*55)
                    elif mode == "TELEOP" and mocap:
                        mimic_33, prev_root = build_mimic_obs_33(mocap, conv, prev_root, dt)
                        if sender: sender.send(mimic_33)

                    time.sleep(0.01)
        else:
            print("⚠️  无 MuJoCo 模型，跳过仿真预览")
            while True:
                key = kb.check_key()
                if key == 'q': break
                elif key == 'r' and mode == "SIMULATION":
                    if sender:
                        conv.reset_vel(); prev_root = None
                        switch_t = time.time(); mode = "SWITCHING"
                        print(f"\n🚀 {args.switch_delay}s 后开始遥操作...")
                elif key == 's' and mode != "SIMULATION":
                    mode = "SIMULATION"; print("↩️  停止遥操作")

                mocap = get_converted_mocap()
                now = time.time(); dt = now - prev_t; prev_t = now

                if mode == "SWITCHING" and switch_t:
                    rem = args.switch_delay - (now - switch_t)
                    if rem > 0:
                        print(f"\r⏳ {rem:.1f}s ...", end="", flush=True)
                    else:
                        print(); mode = "TELEOP"; print("✅ 遥操作启动！")
                elif mode == "TELEOP" and mocap:
                    mimic_33, prev_root = build_mimic_obs_33(mocap, conv, prev_root, dt)
                    if sender: sender.send(mimic_33)

                time.sleep(0.01)

    except KeyboardInterrupt:
        print("\n⚡ 中断")
    finally:
        kb.stop(); rx.stop()
        if sender: sender.shutdown()
        print("✅ 安全关闭")


if __name__ == "__main__":
    main()