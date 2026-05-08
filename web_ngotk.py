#!/usr/bin/env python3
"""
WEBRECEIVER: Remote G1 Viewer (Global Rotation Mode) + Real Robot Support
- 先仿真模式，按 'r' 键切换到真实机器人
- 切换后延迟 1 秒开始遥操作
"""

import argparse
import asyncio
import json
import threading
import time
import numpy as np
import mujoco
import mujoco.viewer
import websockets
from scipy.spatial.transform import Rotation as R
from pathlib import Path
import sys
import select
import termios
import tty

# Import Config
try:
    from config import (
        REBOCAP_TO_G1_MAPPING,
        ROOT_HEIGHT_OFFSET,
        ROOT_ROTATION_CONFIG
    )
except ImportError as e:
    print(f"? Import Error: {e}")
    print("Make sure 'config.py' is in this folder.")
    sys.exit(1)

# ============================================
# G1 REAL ROBOT IMPORTS (Optional)
# ============================================
try:
    from robot_control.g1_wrapper import G1RealWorldEnv
    from robot_control.config import Config
    from robot_control.common.remote_controller import KeyMap
    G1_ROBOT_AVAILABLE = True
except ImportError:
    G1_ROBOT_AVAILABLE = False
    print("?? G1 robot control module not found. Real robot mode disabled.")

# ============================================
# HELPER MATH FUNCTIONS
# ============================================
def normalize(v):
    norm = np.linalg.norm(v)
    return v if norm < 1e-8 else v / norm

def quat_mul(q1, q2):
    """Multiply two quaternions [x, y, z, w]"""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
        w1*w2 - x1*x2 - y1*y2 - z1*z2
    ])

def quat_conj(q):
    """Conjugate of quaternion [x, y, z, w]"""
    return np.array([-q[0], -q[1], -q[2], q[3]])

def compute_relative_quat(child_quat, parent_quat):
    """Compute relative rotation: child relative to parent"""
    parent_inv = quat_conj(normalize(np.array(parent_quat)))
    child_norm = normalize(np.array(child_quat))
    return quat_mul(parent_inv, child_norm)

# ============================================
# KEYBOARD INPUT HANDLER
# ============================================
class KeyboardHandler:
    """非阻塞键盘输入处理"""
    def __init__(self):
        self.old_settings = None
    
    def start(self):
        """启动键盘监听"""
        self.old_settings = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())
    
    def stop(self):
        """恢复终端设置"""
        if self.old_settings:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.old_settings)
    
    def check_key(self):
        """检查是否有按键（非阻塞）"""
        if select.select([sys.stdin], [], [], 0) == ([sys.stdin], [], []):
            return sys.stdin.read(1)
        return None

# ============================================
# WEBSOCKET CLIENT
# ============================================
class RemoteReceiver:
    def __init__(self):
        self.latest_data = None
        self.running = False
        self.connected = False

    def connect(self, url):
        self.url = url
        self.running = True
        t = threading.Thread(target=self._run_loop, daemon=True)
        t.start()

    def _run_loop(self):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(self._listen())

    async def _listen(self):
        while self.running:
            try:
                print(f"? Connecting to {self.url}...")
                async with websockets.connect(self.url) as ws:
                    print("? Connected to Ngrok Tunnel!")
                    self.connected = True
                    async for msg in ws:
                        if not self.running: 
                            break
                        try: 
                            self.latest_data = json.loads(msg)
                        except: 
                            pass
            except Exception as e:
                self.connected = False
                print(f"?? Connection lost: {e}. Retrying in 3s...")
                await asyncio.sleep(3)

    def get_latest(self):
        return self.latest_data

    def stop(self):
        self.running = False

# ============================================
# MOTION CONVERTER (ReboCap pose24 -> G1)
# ============================================
class MotionConverter:
    def __init__(self, model=None):
        self.model = model
        self.joint_map = {}
        
        if model is not None:
            for i in range(model.njnt):
                n = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
                if n: 
                    self.joint_map[n] = {
                        'qpos_idx': model.jnt_qposadr[i],
                        'joint_id': i
                    }
        
        self.neutral_pose = None
        self.is_calibrated = False

    def calibrate(self, buffer_data):
        """T-pose calibration: average pose24 frames"""
        if not buffer_data: 
            return False
        
        count = len(buffer_data)
        print(f"? Processing {count} calibration frames...")
        
        sum_pose = np.zeros((24, 4))
        for frame in buffer_data:
            sum_pose += np.array(frame['pose24'])
        avg_pose = sum_pose / count
        self.neutral_pose = [normalize(q).tolist() for q in avg_pose]
        self.is_calibrated = True
        
        print(f"? Calibration complete!")
        return True

    def quat_to_euler(self, q):
        """Convert quaternion [x,y,z,w] to Euler angles [x,y,z]"""
        try:
            x, y, z, w = normalize(np.array(q))
            rot = R.from_quat([x, y, z, w])
            eu = rot.as_euler('xyz', degrees=False)
            return {'x': eu[0], 'y': eu[1], 'z': eu[2]}
        except: 
            return {'x': 0.0, 'y': 0.0, 'z': 0.0}

    def apply_ground_clamping(self, data, foot_offset=0.045):
        """Keep robot feet above ground (MuJoCo only)"""
        if self.model is None:
            return
            
        mujoco.mj_kinematics(self.model, data)
        try:
            l_z = data.body('left_ankle_roll_link').xpos[2]
            r_z = data.body('right_ankle_roll_link').xpos[2]
            lowest = min(l_z, r_z)
            if lowest < foot_offset:
                data.qpos[2] += (foot_offset - lowest)
        except: 
            pass

    def _compute_joint_angle(self, mapping, pose24):
        """Compute single joint angle from ReboCap pose24 data"""
        child_idx = mapping['sensor']
        parent_idx = mapping.get('parent_sensor', None)
        
        if child_idx >= len(pose24):
            return 0.0
        
        child_quat_global = pose24[child_idx]
        
        if parent_idx is not None and parent_idx < len(pose24):
            parent_quat_global = pose24[parent_idx]
            quat_relative = compute_relative_quat(child_quat_global, parent_quat_global)
        else:
            quat_relative = child_quat_global
        
        if self.is_calibrated and child_idx < len(self.neutral_pose):
            neutral_quat = self.neutral_pose[child_idx]
            quat_relative = compute_relative_quat(quat_relative, neutral_quat)
        
        euler = self.quat_to_euler(quat_relative)
        axis = mapping['axis']
        angle = euler[axis] * mapping.get('scale', 1.0) + mapping.get('offset', 0.0)
        
        return angle

    def convert_to_qpos(self, mocap_data, current_qpos):
        """
        Convert ReboCap data to MuJoCo qpos (29 DOF with root)
        Used for: MuJoCo simulation visualization
        """
        qpos = current_qpos.copy()
        if not mocap_data or "pose24" not in mocap_data:
            return qpos
        
        pose24 = mocap_data['pose24']
        
        # 1. Root Position
        if 'tran' in mocap_data:
            t = mocap_data['tran']
            qpos[0] = t[0]
            qpos[1] = t[1]
            qpos[2] = t[2] + ROOT_HEIGHT_OFFSET

        # 2. Root Rotation (Pelvis - index 0)
        pelvis_quat = pose24[0]
        
        if self.is_calibrated:
            neutral_pelvis = self.neutral_pose[0]
            rel_quat = compute_relative_quat(pelvis_quat, neutral_pelvis)
        else:
            rel_quat = normalize(np.array(pelvis_quat))
        
        euler = self.quat_to_euler(rel_quat)
        
        root_euler = [
            euler['x'] if ROOT_ROTATION_CONFIG['use_roll'] else 0.0,
            euler['z'] if ROOT_ROTATION_CONFIG['use_pitch'] else 0.0,
            euler['y'] if ROOT_ROTATION_CONFIG['use_yaw'] else 0.0,
        ]
        
        root_rot = R.from_euler('xyz', root_euler, degrees=False)
        root_quat = root_rot.as_quat()
        
        qpos[3] = root_quat[3]
        qpos[4] = root_quat[0]
        qpos[5] = root_quat[1]
        qpos[6] = root_quat[2]
        
        # 3. Process all joint mappings
        for mapping in REBOCAP_TO_G1_MAPPING:
            joint_name = mapping['joint']
            angle = self._compute_joint_angle(mapping, pose24)
            
            if joint_name in self.joint_map:
                info = self.joint_map[joint_name]
                q_idx = info['qpos_idx']
                j_id = info['joint_id']
                
                if self.model.jnt_limited[j_id]:
                    min_limit, max_limit = self.model.jnt_range[j_id]
                    angle = np.clip(angle, min_limit, max_limit)
                
                qpos[q_idx] = angle
        
        return qpos

    def convert_to_robot_action(self, mocap_data):
        """
        Convert ReboCap data to G1 robot 23-dim action
        Used for: Real robot control
        """
        if not mocap_data or "pose24" not in mocap_data:
            return None, 0.0, 0.0
        
        pose24 = mocap_data['pose24']
        
        joints_29 = {}
        for mapping in REBOCAP_TO_G1_MAPPING:
            joint_name = mapping['joint']
            angle = self._compute_joint_angle(mapping, pose24)
            joints_29[joint_name] = angle
        
        target_dof = np.zeros(23, dtype=np.float64)
        
        # Left leg [0:6]
        target_dof[0] = joints_29.get('left_hip_pitch_joint', 0.0)
        target_dof[1] = joints_29.get('left_hip_roll_joint', 0.0)
        target_dof[2] = joints_29.get('left_hip_yaw_joint', 0.0)
        target_dof[3] = joints_29.get('left_knee_joint', 0.0)
        target_dof[4] = joints_29.get('left_ankle_pitch_joint', 0.0)
        target_dof[5] = joints_29.get('left_ankle_roll_joint', 0.0)
        
        # Right leg [6:12]
        target_dof[6] = joints_29.get('right_hip_pitch_joint', 0.0)
        target_dof[7] = joints_29.get('right_hip_roll_joint', 0.0)
        target_dof[8] = joints_29.get('right_hip_yaw_joint', 0.0)
        target_dof[9] = joints_29.get('right_knee_joint', 0.0)
        target_dof[10] = joints_29.get('right_ankle_pitch_joint', 0.0)
        target_dof[11] = joints_29.get('right_ankle_roll_joint', 0.0)
        
        # Waist [12:15]
        target_dof[12] = joints_29.get('waist_yaw_joint', 0.0)
        target_dof[13] = joints_29.get('waist_roll_joint', 0.0)
        target_dof[14] = joints_29.get('waist_pitch_joint', 0.0)
        
        # Left arm [15:19]
        target_dof[15] = joints_29.get('left_shoulder_pitch_joint', 0.0)
        target_dof[16] = joints_29.get('left_shoulder_roll_joint', 0.0)
        target_dof[17] = joints_29.get('left_shoulder_yaw_joint', 0.0)
        target_dof[18] = joints_29.get('left_elbow_joint', 0.0)
        
        # Right arm [19:23]
        target_dof[19] = joints_29.get('right_shoulder_pitch_joint', 0.0)
        target_dof[20] = joints_29.get('right_shoulder_roll_joint', 0.0)
        target_dof[21] = joints_29.get('right_shoulder_yaw_joint', 0.0)
        target_dof[22] = joints_29.get('right_elbow_joint', 0.0)
        
        left_wrist = joints_29.get('left_wrist_roll_joint', 0.0)
        right_wrist = joints_29.get('right_wrist_roll_joint', 0.0)
        
        return target_dof, left_wrist, right_wrist

# ============================================
# G1 ROBOT CONTROLLER
# ============================================
class G1RobotController:
    """Wrapper for real G1 robot control"""
    
    def __init__(self, config_path="robot_control/configs/g1.yaml", net_interface="enp2s0"):
        if not G1_ROBOT_AVAILABLE:
            raise ImportError("G1 robot control module not available")
        
        print("[G1] Initializing robot...")
        self.cfg = Config(config_path)
        self.env = G1RealWorldEnv(net=net_interface, config=self.cfg)
        
        self.control_dt = 0.02
        self.default_dof_pos = np.concatenate([
            self.cfg.default_angles,
            self.cfg.arm_waist_target
        ], axis=0)
        
        print(f"[G1] Default DOF pos: {self.default_dof_pos}")
        print(f"[G1] Total joints: {len(self.default_dof_pos)}")
        self.frame_count = 0
        
    def reset(self):
        """G1 reset procedure"""
        print("[G1] Zero torque, press START...")
        self.env.zero_torque_state()
        
        print("[G1] Move to default, press START...")
        self.env.move_to_default_pos()
        
        print("[G1] Press A to continue...")
        self.env.default_pos_state()
        print("[G1] Ready!")
        
    def send_action(self, target_dof, left_wrist=0.0, right_wrist=0.0):
        """Send action to robot"""
        try:
            self.env.send_robot_action(
                target_dof,
                kp_scale=1.0,
                kd_scale=1.0,
                left_wrist_roll=left_wrist,
                right_wrist_roll=right_wrist
            )
            self.frame_count += 1
            
            if self.frame_count % 60 == 0:
                print(f"[Frame {self.frame_count}] Sent action")
                print(f"  Legs L: {target_dof[0:3].round(2)}, R: {target_dof[6:9].round(2)}")
                
        except Exception as e:
            print(f"[G1 Error] {e}")
            
    def check_exit(self):
        """Check if select button pressed to exit"""
        return self.env.remote_controller.button[KeyMap.select] == 1
        
    def stop(self):
        """Stop robot"""
        print("[G1] Stopping...")
        self.env.zero_torque_state()

# ============================================
# MAIN
# ============================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", type=str, default="wss://improvable-maile-unquerulously.ngrok-free.dev", 
                        help="Ngrok URL for ReboCap WebSocket")
    parser.add_argument("--model_path", default="xml/scene.xml", help="MuJoCo model path")
    parser.add_argument("--calibrate", action="store_true", help="Enable T-pose calibration")
    parser.add_argument("--g1-config", default="robot_control/configs/g1.yaml", help="G1 config path")
    parser.add_argument("--g1-net", default="enp2s0", help="Network interface for G1")
    parser.add_argument("--switch-delay", type=float, default=1.0, help="Delay after switch to real robot (seconds)")
    args = parser.parse_args()

    if not args.url:
        print("\n" + "="*60)
        args.url = input("? Enter Ngrok URL (from webserver.py): ").strip()
        print("="*60 + "\n")
        
    # Auto-fix protocol
    if "http" in args.url: 
        args.url = args.url.replace("http", "ws")
    if not args.url.startswith("ws"): 
        args.url = "wss://" + args.url

    # Setup receiver
    rx = RemoteReceiver()
    rx.connect(args.url)

    print("? Waiting for ReboCap stream...")
    while not rx.get_latest(): 
        time.sleep(0.1)
    print("? Receiving ReboCap data!")

    # 检查 G1 模块是否可用
    if not G1_ROBOT_AVAILABLE:
        print("?? G1 robot control module not available, running in SIMULATION ONLY mode")
        run_simulation_only(rx, args)
        return

    # 加载 MuJoCo 模型
    if not Path(args.model_path).exists():
        print(f"? Model file not found: {args.model_path}")
        return

    print(f"\n? Loading MuJoCo model: {args.model_path}")
    model = mujoco.MjModel.from_xml_path(args.model_path)
    data = mujoco.MjData(model)
    conv = MotionConverter(model)

    # T-Pose 校准（可选）
    if args.calibrate:
        print("\n" + "="*40)
        print("? CALIBRATION MODE")
        print("1. Stand in T-pose")
        print("2. Press ENTER to start...")
        input()
        print("? Capturing 3 seconds...")
        
        buf = []
        end = time.time() + 3
        while time.time() < end:
            d = rx.get_latest()
            if d: 
                buf.append(d)
            time.sleep(0.05)
        
        conv.calibrate(buf)
        print("? Calibrated!")

    # 初始化键盘监听
    kb = KeyboardHandler()
    kb.start()

    # 状态变量
    mode = "SIMULATION"  # 初始模式：仿真
    robot = None
    switch_time = None
    robot_ready = False

    print("\n" + "="*60)
    print("? DUAL MODE CONTROL")
    print("="*60)
    print("当前模式: [SIMULATION] MuJoCo 仿真")
    print("按 'r' 键切换到真实机器人模式")
    print("按 'q' 键退出")
    print("="*60 + "\n")

    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.azimuth = 90
            viewer.cam.elevation = -15
            viewer.cam.distance = 3.0
            viewer.cam.lookat[:] = [0, 0, 0.8]
            
            last_time = time.time()
            
            while viewer.is_running():
                # 检查键盘输入
                key = kb.check_key()
                if key == 'r' and mode == "SIMULATION":
                    print("\n" + "!"*60)
                    print("? SWITCHING TO REAL ROBOT MODE")
                    print("!"*60)
                    
                    # 初始化机器人
                    try:
                        robot = G1RobotController(config_path=args.g1_config, net_interface=args.g1_net)
                        
                        # 执行复位流程
                        print("\n? Robot reset procedure:")
                        robot.reset()
                        
                        # 记录切换时间
                        switch_time = time.time()
                        mode = "SWITCHING"
                        print(f"\n? Waiting {args.switch_delay}s before teleoperation starts...")
                        print("!"*60 + "\n")
                        
                    except Exception as e:
                        print(f"\n? Failed to initialize robot: {e}")
                        print("Continuing in simulation mode...")
                        robot = None
                
                elif key == 'q':
                    print("\n? Quit requested")
                    break

                # 获取动捕数据
                mocap_data = rx.get_latest()
                
                # 更新仿真显示（始终运行）
                if mocap_data:
                    data.qpos[:] = conv.convert_to_qpos(mocap_data, data.qpos)
                    data.qvel[:] = 0
                    conv.apply_ground_clamping(data)
                
                mujoco.mj_forward(model, data)
                viewer.sync()

                # 模式状态机
                if mode == "SWITCHING":
                    elapsed = time.time() - switch_time
                    remaining = args.switch_delay - elapsed
                    
                    if remaining > 0:
                        # 显示倒计时
                        if int(elapsed * 10) % 10 == 0:  # 每0.1秒更新（避免刷屏）
                            print(f"\r? Starting in {remaining:.1f}s...", end="", flush=True)
                    else:
                        print(f"\n? Robot teleoperation STARTED!")
                        mode = "REAL_ROBOT"
                        robot_ready = True
                        print("="*60)
                        print("当前模式: [REAL ROBOT] 真实 G1 控制")
                        print("按 SELECT 键退出")
                        print("="*60 + "\n")

                # 真实机器人控制
                if mode == "REAL_ROBOT" and robot_ready and robot and mocap_data:
                    target_dof, left_wrist, right_wrist = conv.convert_to_robot_action(mocap_data)
                    if target_dof is not None:
                        robot.send_action(target_dof, left_wrist, right_wrist)
                    
                    # 检查退出
                    if robot.check_exit():
                        print("\n[Robot] SELECT pressed, exiting...")
                        break
                
                # 控制频率
                time.sleep(0.01)

    except KeyboardInterrupt:
        print("\n[Main] Interrupted by user")
    
    finally:
        kb.stop()
        rx.stop()
        
        if robot:
            print("[G1] Stopping robot...")
            robot.stop()
        
        print("? Shutdown complete")

def run_simulation_only(rx, args):
    """纯仿真模式（无 G1 模块时）"""
    if not Path(args.model_path).exists():
        print(f"? Model file not found: {args.model_path}")
        return

    model = mujoco.MjModel.from_xml_path(args.model_path)
    data = mujoco.MjData(model)
    conv = MotionConverter(model)

    print("\n? SIMULATION ONLY MODE")
    
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.azimuth = 90
        viewer.cam.elevation = -15
        viewer.cam.distance = 3.0
        viewer.cam.lookat[:] = [0, 0, 0.8]
        
        while viewer.is_running():
            d = rx.get_latest()
            if d:
                data.qpos[:] = conv.convert_to_qpos(d, data.qpos)
                data.qvel[:] = 0
                conv.apply_ground_clamping(data)
            
            mujoco.mj_forward(model, data)
            viewer.sync()
            time.sleep(0.01)

    rx.stop()
    print("? Viewer closed")

if __name__ == "__main__":
    main()