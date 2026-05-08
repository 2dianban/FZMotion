#!/usr/bin/env python3
"""
WEBRECEIVER: Remote G1 Viewer (Global Rotation Mode) + Real Robot Support
- 智能连接：优先局域网直连，支持Ngrok回退
- 双模式切换：仿真模式按 'r' 键切换到真实机器人
- 延迟优化：队列深度1、100Hz控制、零拷贝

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
import socket
import subprocess
import platform

# Import Config
try:
    from config import (
        REBOCAP_TO_G1_MAPPING,
        ROOT_HEIGHT_OFFSET,
        ROOT_ROTATION_CONFIG
    )
except ImportError as e:
    print(f"❌ Import Error: {e}")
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
    print("⚠️ G1 robot control module not found. Real robot mode disabled.")

# ============================================
# CONNECTION MANAGER (新增：智能连接管理)
# ============================================
class ConnectionManager:
    """智能连接管理：优先局域网，支持Ngrok回退"""
    
    # 常见ReboCap服务器IP（可根据实验室环境修改）
    COMMON_IPS = [
        # 常见路由器网段
        [f"192.168.1.{i}" for i in range(100, 110)],
        [f"192.168.0.{i}" for i in range(100, 110)],
        [f"192.168.31.{i}" for i in range(100, 110)],  # 小米路由器
        [f"192.168.50.{i}" for i in range(100, 110)],  # 华硕路由器
        [f"10.0.0.{i}" for i in range(100, 110)],
        [f"10.42.0.{i}" for i in range(1, 20)],        # Ubuntu默认热点
    ]
    
    def __init__(self, prefer_local=True, ngrok_url=None):
        self.prefer_local = prefer_local
        self.ngrok_url = ngrok_url
        self.local_url = None
        self.use_ngrok = False
        
    def scan_local_network(self, port=8080, timeout=0.2):
        """扫描局域网寻找ReboCap WebServer"""
        print("🔍 Scanning local network for ReboCap server...")
        
        # 扁平化IP列表
        all_ips = [ip for subnet in self.COMMON_IPS for ip in subnet]
        
        # 添加本机常见别名（如果Windows和Linux是双系统或虚拟机）
        all_ips.extend([
            "host.docker.internal",  # Docker环境
            "host.local",            # macOS
            "gateway",               # 某些Linux
        ])
        
        found = []
        for ip in all_ips:
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.settimeout(timeout)
                result = sock.connect_ex((ip, port))
                sock.close()
                if result == 0:
                    # 尝试WebSocket握手验证
                    if self._verify_websocket(ip, port):
                        found.append(f"ws://{ip}:{port}")
                        print(f"  ✅ Found: {ip}:{port}")
                        break  # 找到一个就停止
            except:
                pass
        
        return found[0] if found else None
    
    def _verify_websocket(self, ip, port, timeout=1):
        """验证是否为WebSocket服务（而非普通HTTP）"""
        try:
            import urllib.request
            # WebSocket服务器通常会接受HTTP请求但返回特定响应
            response = urllib.request.urlopen(
                f"http://{ip}:{port}", 
                timeout=timeout
            )
            # 如果返回101或能连接，基本确认
            return True
        except urllib.error.HTTPError as e:
            # 400/404等错误说明有HTTP服务，可能是WebSocket
            return e.code in [400, 404, 426]
        except:
            return False
    
    def get_connection_url(self, user_url=None):
        """
        获取最终连接URL，优先级：
        1. 用户显式指定
        2. 局域网自动发现
        3. Ngrok（如果提供）
        4. 交互式输入
        """
        # 优先级1：用户显式指定
        if user_url and user_url not in ["auto", "ngrok"]:
            print(f"🔗 Using user-specified URL: {user_url}")
            return user_url, "user"
        
        # 优先级2：局域网扫描（如果prefer_local为True）
        if self.prefer_local and user_url != "ngrok":
            local_url = self.scan_local_network()
            if local_url:
                self.local_url = local_url
                print(f"🎯 Local connection: {local_url} (latency: ~1-3ms)")
                return local_url, "local"
            else:
                print("⚠️ No local server found")
        
        # 优先级3：Ngrok
        if self.ngrok_url:
            self.use_ngrok = True
            print(f"🌐 Ngrok connection: {self.ngrok_url} (latency: ~30-80ms)")
            return self.ngrok_url, "ngrok"
        
        # 优先级4：交互式选择
        print("\n" + "="*60)
        print("🔌 CONNECTION SETUP")
        print("="*60)
        print("Options:")
        print("  1. Local network (low latency)")
        print("  2. Ngrok tunnel (internet)")
        print("  3. Manual entry")
        
        choice = input("\nSelect (1/2/3): ").strip()
        
        if choice == "1":
            ip = input("Enter Windows IP (e.g., 192.168.1.100): ").strip()
            return f"ws://{ip}:8080", "local"
        elif choice == "2":
            url = input("Enter Ngrok URL: ").strip()
            return url, "ngrok"
        else:
            url = input("Enter full WebSocket URL: ").strip()
            return url, "manual"
    
    def print_connection_info(self, url, conn_type):
        """打印连接信息和建议"""
        print("\n" + "="*60)
        if conn_type == "local":
            print("✅ LOCAL MODE (Low Latency)")
            print(f"   URL: {url}")
            print("   Expected latency: 1-5ms")
            print("   Tips: Ensure Windows firewall allows port 8080")
        elif conn_type == "ngrok":
            print("🌐 NGROK MODE (Internet)")
            print(f"   URL: {url}")
            print("   Expected latency: 30-80ms")
            print("   Tips: Stable internet required")
        else:
            print(f"🔗 CUSTOM MODE")
            print(f"   URL: {url}")
        print("="*60 + "\n")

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
        w1*z2 + x1*y2 - y1*x2 + q1[3]*q2[3],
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
# WEBSOCKET CLIENT (优化版)
# ============================================
class RemoteReceiver:
    def __init__(self, maxsize=1):
        self.latest_data = None
        self.running = False
        self.connected = False
        self._lock = threading.Lock()
        self._url = None
        self.connection_type = None  # 新增：记录连接类型

    def connect(self, url, conn_type="unknown"):
        self._url = url
        self.connection_type = conn_type
        self.running = True
        t = threading.Thread(target=self._run_loop, daemon=True)
        t.start()

    def _run_loop(self):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(self._listen())

    async def _listen(self):
        # 根据连接类型调整超时
        ping_interval = 5 if self.connection_type == "local" else 10
        ping_timeout = 3 if self.connection_type == "local" else 5
        
        while self.running:
            try:
                print(f"🔄 Connecting to {self._url}...")
                async with websockets.connect(
                    self._url,
                    ping_interval=ping_interval,
                    ping_timeout=ping_timeout,
                    close_timeout=2
                ) as ws:
                    print("✅ Connected!")
                    self.connected = True
                    async for msg in ws:
                        if not self.running:
                            break
                        try:
                            data = json.loads(msg)
                            with self._lock:
                                self.latest_data = data
                        except json.JSONDecodeError:
                            pass
            except Exception as e:
                self.connected = False
                print(f"⚠️ Connection lost: {e}. Retrying in 1s...")
                await asyncio.sleep(1)

    def get_latest(self):
        """线程安全获取最新数据"""
        with self._lock:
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
        print(f"📊 Processing {count} calibration frames...")
        
        sum_pose = np.zeros((24, 4))
        for frame in buffer_data:
            sum_pose += np.array(frame['pose24'])
        avg_pose = sum_pose / count
        self.neutral_pose = [normalize(q).tolist() for q in avg_pose]
        self.is_calibrated = True
        
        print(f"✅ Calibration complete!")
        return True

    def quat_to_euler(self, q):
        """Convert quaternion [x,y,z,w] to Euler angles [x,y,z]"""
        try:
            x, y, z, w = normalize(np.array(q))
            rot = R.from_quat([x, y, z, w])
            eu = rot.as_euler('xyz', degrees=False)
            return {'x': eu[0], 'y': eu[1], 'z': eu[2]}
        except Exception:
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
        except Exception:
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
        优化：直接修改传入数组，减少拷贝
        """
        if not mocap_data or "pose24" not in mocap_data:
            return current_qpos
        
        pose24 = mocap_data['pose24']
        qpos = current_qpos  # 直接引用，不拷贝
        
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
        优化：预分配数组，避免动态扩容
        """
        if not mocap_data or "pose24" not in mocap_data:
            return None, 0.0, 0.0
        
        pose24 = mocap_data['pose24']
        
        # 优化：字典推导式批量计算
        joints_29 = {
            mapping['joint']: self._compute_joint_angle(mapping, pose24)
            for mapping in REBOCAP_TO_G1_MAPPING
        }
        
        # 预分配目标数组
        target_dof = np.zeros(23, dtype=np.float64)
        
        # 硬编码映射（避免循环开销）
        target_dof[0] = joints_29.get('left_hip_pitch_joint', 0.0)
        target_dof[1] = joints_29.get('left_hip_roll_joint', 0.0)
        target_dof[2] = joints_29.get('left_hip_yaw_joint', 0.0)
        target_dof[3] = joints_29.get('left_knee_joint', 0.0)
        target_dof[4] = joints_29.get('left_ankle_pitch_joint', 0.0)
        target_dof[5] = joints_29.get('left_ankle_roll_joint', 0.0)
        target_dof[6] = joints_29.get('right_hip_pitch_joint', 0.0)
        target_dof[7] = joints_29.get('right_hip_roll_joint', 0.0)
        target_dof[8] = joints_29.get('right_hip_yaw_joint', 0.0)
        target_dof[9] = joints_29.get('right_knee_joint', 0.0)
        target_dof[10] = joints_29.get('right_ankle_pitch_joint', 0.0)
        target_dof[11] = joints_29.get('right_ankle_roll_joint', 0.0)
        target_dof[12] = joints_29.get('waist_yaw_joint', 0.0)
        target_dof[13] = joints_29.get('waist_roll_joint', 0.0)
        target_dof[14] = joints_29.get('waist_pitch_joint', 0.0)
        target_dof[15] = joints_29.get('left_shoulder_pitch_joint', 0.0)
        target_dof[16] = joints_29.get('left_shoulder_roll_joint', 0.0)
        target_dof[17] = joints_29.get('left_shoulder_yaw_joint', 0.0)
        target_dof[18] = joints_29.get('left_elbow_joint', 0.0)
        target_dof[19] = joints_29.get('right_shoulder_pitch_joint', 0.0)
        target_dof[20] = joints_29.get('right_shoulder_roll_joint', 0.0)
        target_dof[21] = joints_29.get('right_shoulder_yaw_joint', 0.0)
        target_dof[22] = joints_29.get('right_elbow_joint', 0.0)
        
        left_wrist = joints_29.get('left_wrist_roll_joint', 0.0)
        right_wrist = joints_29.get('right_wrist_roll_joint', 0.0)
        
        return target_dof, left_wrist, right_wrist

# ============================================
# G1 ROBOT CONTROLLER (优化版)
# ============================================
class G1RobotController:
    """Wrapper for real G1 robot control"""
    
    def __init__(self, config_path="robot_control/configs/g1.yaml", net_interface="enp2s0"):
        if not G1_ROBOT_AVAILABLE:
            raise ImportError("G1 robot control module not available")
        
        print("[G1] Initializing robot...")
        self.cfg = Config(config_path)
        self.env = G1RealWorldEnv(net=net_interface, config=self.cfg)
        
        # 优化：提高到100Hz控制频率
        self.control_dt = 0.01  # 100Hz
        self.default_dof_pos = np.concatenate([
            self.cfg.default_angles,
            self.cfg.arm_waist_target
        ], axis=0)
        
        print(f"[G1] Default DOF pos shape: {self.default_dof_pos.shape}")
        print(f"[G1] Control frequency: {1.0/self.control_dt:.0f}Hz")
        self.frame_count = 0
        self._last_action_time = 0
        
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
        """Send action to robot with rate limiting"""
        now = time.time()
        if now - self._last_action_time < self.control_dt:
            return
            
        try:
            self.env.send_robot_action(
                target_dof,
                kp_scale=1.0,
                kd_scale=1.0,
                left_wrist_roll=left_wrist,
                right_wrist_roll=right_wrist
            )
            self._last_action_time = now
            self.frame_count += 1
            
            if self.frame_count % 100 == 0:
                print(f"[Frame {self.frame_count}]")
                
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
# MAIN (智能连接 + 双模式切换)
# ============================================
def main():
    parser = argparse.ArgumentParser(
        description="ReboCap G1 遥控制 - 智能连接版",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
连接模式说明：
─────────────────────────────────────────
1. 智能模式（默认）: 自动扫描局域网，失败则交互式选择
   $ python web_to_robot.py

2. 强制局域网: 跳过Ngrok，只尝试本地连接
   $ python web_to_robot.py --local-only

3. 强制Ngrok: 使用指定Ngrok URL
   $ python web_to_robot.py --url wss://xxx.ngrok.io

4. 手动指定: 直接提供完整URL
   $ python web_to_robot.py --url ws://192.168.1.100:8080
─────────────────────────────────────────
        """
    )
    
    # 连接参数（新增智能连接选项）
    parser.add_argument("--url", type=str, default="auto",
                       help="WebSocket URL: 'auto'=智能选择, 'ngrok'=强制Ngrok, 或具体URL")
    parser.add_argument("--ngrok-url", type=str, default=None,
                       help="Ngrok URL (用于自动回退)")
    parser.add_argument("--local-only", action="store_true",
                       help="仅尝试局域网连接，不使用Ngrok")
    parser.add_argument("--scan-timeout", type=float, default=0.2,
                       help="局域网扫描超时（秒）")
    
    # 其他参数
    parser.add_argument("--model_path", default="xml/scene.xml")
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--g1-config", default="robot_control/configs/g1.yaml")
    parser.add_argument("--g1-net", default="enp2s0")
    parser.add_argument("--switch-delay", type=float, default=3.0)
    parser.add_argument("--freq", type=float, default=100.0)
    
    args = parser.parse_args()

    # 自动修复URL协议
    if "http" in args.url and "ws" not in args.url:
        args.url = args.url.replace("http", "ws").replace("https", "wss")

    # 计算延迟参数
    control_period = 1.0 / args.freq

    # ═══════════════════════════════════════════════════════
    # 智能连接管理（新增核心功能）
    # ═══════════════════════════════════════════════════════
    print("\n" + "="*60)
    print("🔌 SMART CONNECTION MANAGER")
    print("="*60)
    
    conn_mgr = ConnectionManager(
        prefer_local=not args.local_only,
        ngrok_url=args.ngrok_url
    )
    
    # 获取连接URL
    final_url, conn_type = conn_mgr.get_connection_url(args.url)
    
    # 修复协议
    if "http" in final_url:
        final_url = final_url.replace("http://", "ws://").replace("https://", "wss://")
    elif not final_url.startswith("ws"):
        final_url = "wss://" + final_url
    
    # 打印连接信息
    conn_mgr.print_connection_info(final_url, conn_type)
    
    # 启动接收器
    rx = RemoteReceiver(maxsize=1)
    rx.connect(final_url, conn_type)

    # 等待连接（带超时）
    print(f"⏳ Connecting to {final_url}...")
    wait_start = time.time()
    timeout = 15 if conn_type == "ngrok" else 5  # Ngrok需要更长超时
    
    while not rx.get_latest():
        if time.time() - wait_start > timeout:
            print("❌ Connection timeout")
            if conn_type == "local":
                print("💡 Tip: Check Windows firewall or try Ngrok with --ngrok-url")
            return
        time.sleep(0.01)
    
    print("✅ Receiving data!")

    # 检查G1模块
    if not G1_ROBOT_AVAILABLE:
        print("⚠️ G1 module not available, simulation only")
        run_simulation_only(rx, args, control_period)
        return

    # 加载MuJoCo模型
    if not Path(args.model_path).exists():
        print(f"❌ Model not found: {args.model_path}")
        return

    print(f"\n📂 Loading: {args.model_path}")
    model = mujoco.MjModel.from_xml_path(args.model_path)
    data = mujoco.MjData(model)
    conv = MotionConverter(model)

    # T-Pose校准
    if args.calibrate:
        print("\n" + "="*40)
        print("🎯 CALIBRATION")
        print("Stand in T-pose, press ENTER...")
        input()
        print("⏳ Capturing 3s...")
        
        buf = []
        end = time.time() + 3
        while time.time() < end:
            d = rx.get_latest()
            if d:
                buf.append(d)
            time.sleep(0.01)
        
        conv.calibrate(buf)
        print("✅ Calibrated!")

    # 初始化键盘
    kb = KeyboardHandler()
    kb.start()

    # 状态机变量
    mode = "SIMULATION"
    robot = None
    switch_time = None
    robot_ready = False

    print("\n" + "="*60)
    print("🎮 DUAL MODE CONTROL")
    print("="*60)
    print("[SIMULATION] MuJoCo viewer running")
    print("Press 'r' → Real robot (with 1s safety delay)")
    print("Press 'q' → Quit")
    print("="*60)

    # 主循环
    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.azimuth = 90
            viewer.cam.elevation = -15
            viewer.cam.distance = 3.0
            viewer.cam.lookat[:] = [0, 0, 0.8]
            
            last_frame_time = time.time()
            
            while viewer.is_running():
                now = time.time()
                
                # 严格频率控制
                if now - last_frame_time < control_period:
                    continue
                last_frame_time = now

                # 检查键盘
                key = kb.check_key()
                if key == 'r' and mode == "SIMULATION":
                    print("\n" + "!"*60)
                    print("🤖 SWITCHING TO REAL ROBOT")
                    print("!"*60)
                    
                    try:
                        robot = G1RobotController(
                            config_path=args.g1_config,
                            net_interface=args.g1_net
                        )
                        robot.reset()
                        
                        switch_time = now
                        mode = "SWITCHING"
                        print(f"⏳ Safety delay: {args.switch_delay}s...")
                        
                    except Exception as e:
                        print(f"❌ Robot init failed: {e}")
                        robot = None
                
                elif key == 'q':
                    print("\n👋 Quit requested")
                    break

                # 获取最新数据
                mocap_data = rx.get_latest()

                # 始终更新仿真
                if mocap_data:
                    conv.convert_to_qpos(mocap_data, data.qpos)
                    data.qvel[:] = 0
                
                mujoco.mj_forward(model, data)
                viewer.sync()

                # 状态机：SWITCHING → REAL_ROBOT
                if mode == "SWITCHING":
                    elapsed = now - switch_time
                    remaining = args.switch_delay - elapsed
                    
                    if remaining <= 0:
                        print(f"\n🚀 ROBOT ACTIVE! Control freq: {args.freq}Hz")
                        mode = "REAL_ROBOT"
                        robot_ready = True
                    else:
                        if int(elapsed * 2) != int((elapsed - control_period) * 2):
                            print(f"  Starting in {remaining:.1f}s...")

                # 真实机器人控制
                if mode == "REAL_ROBOT" and robot_ready and robot and mocap_data:
                    target_dof, left_wrist, right_wrist = conv.convert_to_robot_action(mocap_data)
                    if target_dof is not None:
                        robot.send_action(target_dof, left_wrist, right_wrist)
                    
                    if robot.check_exit():
                        print("\n[Robot] SELECT pressed, exiting...")
                        break

    except KeyboardInterrupt:
        print("\n[Main] Interrupted")
    
    finally:
        kb.stop()
        rx.stop()
        
        if robot:
            print("[G1] Stopping robot...")
            robot.stop()
        
        print("✅ Shutdown complete")

def run_simulation_only(rx, args, control_period):
    """纯仿真模式"""
    if not Path(args.model_path).exists():
        print(f"❌ Model not found: {args.model_path}")
        return

    model = mujoco.MjModel.from_xml_path(args.model_path)
    data = mujoco.MjData(model)
    conv = MotionConverter(model)

    print("\n🖥️ SIMULATION ONLY")
    
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.azimuth = 90
        viewer.cam.elevation = -15
        viewer.cam.distance = 3.0
        viewer.cam.lookat[:] = [0, 0, 0.8]
        
        last_time = time.time()
        
        while viewer.is_running():
            now = time.time()
            if now - last_time < control_period:
                continue
            last_time = now
            
            d = rx.get_latest()
            if d:
                conv.convert_to_qpos(d, data.qpos)
                data.qvel[:] = 0
            
            mujoco.mj_forward(model, data)
            viewer.sync()

    rx.stop()
    print("✅ Closed")

if __name__ == "__main__":
    main()