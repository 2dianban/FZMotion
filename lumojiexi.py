#!/usr/bin/env python3
# =============================================================================
# lumo_twist_sim_controller_annotated.py
#
# 功能：将 LuMo 动作捕捉设备的骨骼数据实时转换为 G1 人形机器人的控制观测量，
#       写入 Redis 供 RL policy 消费，同时驱动 MuJoCo 仿真器做可视化预览。
#
# 数据流：
#   LuMo SDK → 骨骼帧
#       ├─ extract_root()    → 根节点位置 + 四元数
#       └─ extract_joints()  → 29DOF 关节角
#                ↓
#       build_mimic_obs_33() → 33 维 mimic 观测（与 RL 训练端完全对齐）
#                ↓
#       Redis (action_mimic_g1)   +   MuJoCo Viewer（可视化）
#
# 坐标系约定：
#   LuMo SDK  : X=右, Y=上, Z=前  (单位: mm)
#   ROS/机器人 : X=前, Y=左, Z=上 (单位: m)
#   MuJoCo    : 四元数格式为 [w, x, y, z]
#   scipy/RL  : 四元数格式为 [x, y, z, w]
# =============================================================================

import os
# 强制 protobuf 使用纯 Python 实现，避免 C 扩展与 SDK 的版本冲突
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

import LuMoSDKClient  # LuMo 动捕 SDK，提供 Init / Connect / ReceiveData / Close

# =============================================================================
# Redis 键名：RL policy 进程通过这两个键读取控制指令
# =============================================================================
REDIS_KEY_MIMIC = "action_mimic_g1"   # 33 维 mimic 观测向量（根状态 + 关节角）
REDIS_KEY_HAND  = "action_hand_g1"    # 手部 6DOF 指令（本脚本中始终置 0）

# =============================================================================
# 腕关节在 25DOF 排列中的特殊位置
# RL policy 将腕 roll 单独放在索引 19（左）和 24（右），
# 其余 23 个关节占据 _OTHER_IDS 对应的槽位。
# =============================================================================
_WRIST_IDS = [19, 24]
_OTHER_IDS  = [i for i in range(25) if i not in _WRIST_IDS]  # 共 23 个


# =============================================================================
# ── 四元数工具函数 ──
# 以下四个函数完整复刻 Isaac Gym torch_utils 的对应实现，
# 保证推理端与训练端的观测计算数值完全一致。
# 所有函数均使用 [x, y, z, w] 格式（scipy / Isaac Gym 惯例）。
# =============================================================================

def quat_conjugate_np(q_xyzw):
    """
    计算四元数的共轭（对单位四元数等价于求逆旋转）。

    公式：
        q      = [x,  y,  z, w]
        q^{-1} = [-x, -y, -z, w]

    物理含义：若 q 表示"从 A 系到 B 系"的旋转，
              则 q^{-1} 表示"从 B 系到 A 系"。

    参数
    ----
    q_xyzw : array-like, shape (4,)  格式 [x, y, z, w]

    返回
    ----
    ndarray, shape (4,)  float64
    """
    return np.array(
        [-q_xyzw[0], -q_xyzw[1], -q_xyzw[2], q_xyzw[3]],
        dtype=np.float64
    )


def quat_mul_np(q0_xyzw, q1_xyzw):
    """
    四元数乘法：q_result = q0 * q1。

    物理含义：先施加 q0 旋转，再施加 q1 旋转（右乘约定，与 Isaac Gym 一致）。

    Hamilton 乘积展开（[x,y,z,w] 格式）：
        x = w0*x1 + x0*w1 + y0*z1 - z0*y1
        y = w0*y1 - x0*z1 + y0*w1 + z0*x1
        z = w0*z1 + x0*y1 - y0*x1 + z0*w1
        w = w0*w1 - x0*x1 - y0*y1 - z0*z1

    参数
    ----
    q0_xyzw, q1_xyzw : array-like, shape (4,)  格式 [x, y, z, w]

    返回
    ----
    ndarray, shape (4,)  float64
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
    计算从姿态 q0 变化到姿态 q1 所需的"差分四元数"。

    复刻 torch_utils.quat_diff：
        dq = q1 * q0^{-1}

    物理含义：dq 描述"在世界系下，从 q0 到 q1 经历了多少旋转"，
              后续通过 quat_to_exp_map_np 转换为角速度。

    参数
    ----
    q0_xyzw : array-like, shape (4,)  上一帧四元数 [x,y,z,w]
    q1_xyzw : array-like, shape (4,)  当前帧四元数 [x,y,z,w]

    返回
    ----
    ndarray, shape (4,)  float64  差分四元数 [x,y,z,w]
    """
    return quat_mul_np(q1_xyzw, quat_conjugate_np(q0_xyzw))


def quat_to_exp_map_np(q_xyzw):
    """
    将四元数转换为指数映射（旋转向量，也称 axis-angle 紧凑形式）。

    复刻 torch_utils.quat_to_exp_map（内部调用 quat_to_angle_axis）：

    算法步骤：
        1. sin_theta = sqrt(max(1 - qw?, 0))   ← 旋转半角的正弦
        2. angle     = 2 * acos(|qw|)           ← 旋转全角（弧度）
        3. angle     归一化到 [-π, π]            ← 防止帧间角度跳变（normalize_angle）
        4. if sin_theta > 1e-5:
               axis = [qx, qy, qz] / sin_theta  ← 单位旋转轴
           else:
               axis = [0, 0, 1], angle = 0       ← 几乎不转时的退化情况
        5. exp_map = angle * axis                 ← 旋转向量，模长 = 转角（弧度）

    单位：rad/帧。
    将返回值乘以帧率（fps）即可得到角速度（rad/s）。

    参数
    ----
    q_xyzw : array-like, shape (4,)  格式 [x, y, z, w]

    返回
    ----
    ndarray, shape (3,)  float32  指数映射向量（旋转向量）
    """
    x, y, z, w = q_xyzw

    # clip 防止数值误差导致 acos 域外
    w = np.clip(w, -1.0, 1.0)

    sin_theta = np.sqrt(max(1.0 - w * w, 0.0))
    # 使用 |w| 确保角度在 [0, π]，之后 normalize 到 [-π, π]
    angle = 2.0 * np.arccos(abs(w))

    # normalize_angle：将角度折叠到 [-π, π]，消除 2π 跳变
    angle = (angle + np.pi) % (2 * np.pi) - np.pi

    min_theta = 1e-5  # 低于此值认为"几乎不旋转"
    if sin_theta > min_theta:
        axis = np.array([x, y, z], dtype=np.float64) / sin_theta
    else:
        # 退化情形：轴方向无意义，旋转角归零
        axis  = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        angle = 0.0

    return (angle * axis).astype(np.float32)


# =============================================================================
# ── 主控制器类 ──
# =============================================================================

class LuMoTwistSimController:
    """
    LuMo 动捕 → G1 机器人 MuJoCo 仿真控制器。

    职责：
        1. 连接 LuMo SDK，实时接收骨骼帧
        2. 将骨骼数据转换为机器人根节点状态（位置、姿态、速度）
        3. 将关节角映射为 RL policy 期望的 DOF 格式
        4. 构建 33 维 mimic 观测向量，写入 Redis
        5. 同步更新 MuJoCo 可视化窗口
    """

    # -------------------------------------------------------------------------
    # 关节名称映射：LuMo SDK 键名 → G1 URDF 标准关节名
    # -------------------------------------------------------------------------
    JOINT_MAP = {
        # 左腿（6 DOF）
        'L_LEG_HIP_PITCH':   'left_hip_pitch_joint',
        'L_LEG_HIP_ROLL':    'left_hip_roll_joint',
        'L_LEG_HIP_YAW':     'left_hip_yaw_joint',
        'L_LEG_KNEE':        'left_knee_joint',
        'L_LEG_ANKLE_PITCH': 'left_ankle_pitch_joint',
        'L_LEG_ANKLE_ROLL':  'left_ankle_roll_joint',
        # 右腿（6 DOF）
        'R_LEG_HIP_PITCH':   'right_hip_pitch_joint',
        'R_LEG_HIP_ROLL':    'right_hip_roll_joint',
        'R_LEG_HIP_YAW':     'right_hip_yaw_joint',
        'R_LEG_KNEE':        'right_knee_joint',
        'R_LEG_ANKLE_PITCH': 'right_ankle_pitch_joint',
        'R_LEG_ANKLE_ROLL':  'right_ankle_roll_joint',
        # 腰部（3 DOF）
        'WAIST_YAW':         'waist_yaw_joint',
        'WAIST_ROLL':        'waist_roll_joint',
        'WAIST_PITCH':       'waist_pitch_joint',
        # 左臂（7 DOF：肩×3 + 肘×1 + 腕×3）
        'L_SHOULDER_PITCH':  'left_shoulder_pitch_joint',
        'L_SHOULDER_ROLL':   'left_shoulder_roll_joint',
        'L_SHOULDER_YAW':    'left_shoulder_yaw_joint',
        'L_ELBOW':           'left_elbow_joint',
        'L_WRIST_ROLL':      'left_wrist_roll_joint',
        'L_WRIST_PITCH':     'left_wrist_pitch_joint',
        'L_WRIST_YAW':       'left_wrist_yaw_joint',
        # 右臂（7 DOF：肩×3 + 肘×1 + 腕×3）
        'R_SHOULDER_PITCH':  'right_shoulder_pitch_joint',
        'R_SHOULDER_ROLL':   'right_shoulder_roll_joint',
        'R_SHOULDER_YAW':    'right_shoulder_yaw_joint',
        'R_ELBOW':           'right_elbow_joint',
        'R_WRIST_ROLL':      'right_wrist_roll_joint',
        'R_WRIST_PITCH':     'right_wrist_pitch_joint',
        'R_WRIST_YAW':       'right_wrist_yaw_joint',
    }

    # -------------------------------------------------------------------------
    # 29DOF 标准顺序（extract_joints 的输出顺序）
    # 索引说明：
    #   0-5   : 左腿
    #   6-11  : 右腿
    #   12-14 : 腰部（yaw/roll/pitch）
    #   15-18 : 左臂（肩pitch/roll/yaw + 肘）
    #   19-21 : 左腕（roll/pitch/yaw）← 仅 roll[19] 会进入最终观测
    #   22-25 : 右臂（肩pitch/roll/yaw + 肘）
    #   26-28 : 右腕（roll/pitch/yaw）← 仅 roll[26] 会进入最终观测
    # -------------------------------------------------------------------------
    JOINT_ORDER = [
        'left_hip_pitch_joint',       'left_hip_roll_joint',       'left_hip_yaw_joint',
        'left_knee_joint',            'left_ankle_pitch_joint',    'left_ankle_roll_joint',
        'right_hip_pitch_joint',      'right_hip_roll_joint',      'right_hip_yaw_joint',
        'right_knee_joint',           'right_ankle_pitch_joint',   'right_ankle_roll_joint',
        'waist_yaw_joint',            'waist_roll_joint',           'waist_pitch_joint',
        'left_shoulder_pitch_joint',  'left_shoulder_roll_joint',  'left_shoulder_yaw_joint',
        'left_elbow_joint',           'left_wrist_roll_joint',     'left_wrist_pitch_joint',
        'left_wrist_yaw_joint',
        'right_shoulder_pitch_joint', 'right_shoulder_roll_joint', 'right_shoulder_yaw_joint',
        'right_elbow_joint',          'right_wrist_roll_joint',    'right_wrist_pitch_joint',
        'right_wrist_yaw_joint',
    ]

    # 滑动平均窗口大小，与 motion_lib smooth(box_pts=19) 完全对齐，
    # 保证训练时和推理时角速度的平滑程度一致。
    _SMOOTH_WIN = 19

    # -------------------------------------------------------------------------
    def __init__(self,
                 lumo_ip="192.168.1.105",
                 xml_file="assets/g1/g1_sim2sim_with_wrist_roll.xml",
                 redis_host="localhost",
                 redis_port=6379):
        """
        初始化控制器：加载 MuJoCo 模型、连接 Redis、预置默认关节角。

        参数
        ----
        lumo_ip    : str   LuMo 设备 IP 地址
        xml_file   : str   MuJoCo G1 模型 XML 文件路径
        redis_host : str   Redis 服务器主机名
        redis_port : int   Redis 端口号
        """
        self.lumo_ip    = lumo_ip
        self.scale      = 0.001      # LuMo 输出单位为毫米，乘此系数转换为米
        self.control_dt = 0.02       # 控制周期：20ms = 50Hz
        self._fps       = 1.0 / self.control_dt   # 50.0 Hz，用于 exp_map → rad/s
        
        self._prev_joints29 = None   # 上一帧 29DOF，用于帧间 delta 检查
        
        # 各关节组最大帧间变化量（rad/帧，50Hz）
        # 对应上图"帧间变化量"标签页中的数值
        self._DELTA_LIMITS_29 = np.array([
            # 左腿: 髋pitch  髋roll  髋yaw   膝      踝pitch 踝roll
            0.070,  0.052,  0.052,  0.087,  0.052,  0.052,
            # 右腿（同左腿）
            0.070,  0.052,  0.052,  0.087,  0.052,  0.052,
            # 腰部: yaw     roll    pitch
            0.087,  0.087,  0.087,
            # 左臂: 肩pitch  肩roll  肩yaw   肘
            0.140,  0.140,  0.140,  0.140,
            # 左腕: roll    pitch   yaw
            0.175,  0.175,  0.175,
            # 右臂: 肩pitch  肩roll  肩yaw   肘
            0.140,  0.140,  0.140,  0.140,
            # 右腕: roll    pitch   yaw
            0.175,  0.175,  0.175,
        ], dtype=np.float32)

        # 关节角软限位（安全区间，rad）—— 超出时先裁剪再送给 policy
        self._SOFT_LOWER_29 = np.array([
            -1.2, -0.35,-0.30, 0.10,-0.60,-0.25,   # 左腿
            -1.2, -0.35,-0.30, 0.10,-0.60,-0.25,   # 右腿
            -0.60,-0.30,-0.30,                      # 腰
            -1.5, -1.0,-0.80, 0.05,               # 左臂
            -1.20,-1.57,-1.57,                      # 左腕
            -1.5, -1.0,-0.80, 0.05,               # 右臂
            -1.20,-1.57,-1.57,                      # 右腕
        ], dtype=np.float32)

        self._SOFT_UPPER_29 = np.array([
            0.30,  0.35, 0.30, 2.00, 0.50, 0.25,  # 左腿
            0.30,  0.35, 0.30, 2.00, 0.50, 0.25,  # 右腿
            0.60,  0.30, 0.60,                     # 腰
            1.5,   1.0,  0.80, 2.00,               # 左臂
            1.20,  1.57, 1.57,                     # 左腕
            1.5,   1.0,  0.80, 2.00,               # 右臂
            1.20,  1.57, 1.57,                     # 右腕
        ], dtype=np.float32)
        
        self._filtered_dof25 = None          # 25DOF 关节角 IIR 滤波状态
        self._dof_alpha       = np.full(25, 0.4, dtype=np.float32)  # 基础平滑系数
        # 腕关节（槽位 19/24）动捕噪声更大，用更强的平滑
        self._dof_alpha[19]  = 0.2
        self._dof_alpha[24]  = 0.2
        # ── 地面零点初始化标志 ──
        # 首次收到骨骼帧时，用双脚最低点确定"地面高度"，
        # 之后所有根节点 Z 坐标均相对该基准计算偏移。
        self.is_initialized      = False   # 是否已完成首帧地面标定
        self.ground_level        = None    # 地面高度（米，动捕坐标系 Z 轴）
        self.hips_to_ground_init = None    # 首帧髋骨离地距离（米），用于后续差值

        # G1 机器人站立时髋部期望高度（米），与 URDF 和训练环境匹配。
        # 当动捕演员做下蹲/跳跃时，root_z 会在此基础上加减 height_change。
        self.initial_root_z = 0.793

        # 内部帧计数，用于周期性打印调试信息（与 frame_count 独立，后者用于 Redis 日志）
        self._frame_count = 0

        # ── 线速度 IIR 低通滤波 ──
        # 动捕位置差分会引入高频噪声，用一阶 IIR 平滑。
        self._prev_root_pos = None              # 上一帧根节点位置（米，ROS 系）
        self._filtered_vel  = np.zeros(3, dtype=np.float32)  # 当前滤波后速度（机体系）
        # IIR 系数 α：filtered = α * raw + (1-α) * prev_filtered
        # α=0.4 → 截止频率约 10Hz（50Hz 采样下），足以滤除动捕抖动
        self._vel_alpha = 0.4

        # ── 角速度滑动平均 ──
        self._prev_rot_xyzw  = None                           # 上一帧根节点四元数 [x,y,z,w]
        # 存放过去 19 帧的世界系角速度（exp_map * fps），
        # 取均值后再转换到机体系，与 motion_lib smooth 行为对齐。
        self._ang_vel_window = deque(maxlen=self._SMOOTH_WIN)

        # ── G1 默认站立关节角（23DOF，弧度）──
        # 与 RL 训练时 default_dof_pos 完全一致，当某关节没有动捕数据时使用此默认值。
        # 顺序：左腿(6) 右腿(6) 腰(3) 左臂(4) 右臂(4)
        self.default_dof_pos = np.array([
            -0.2, 0.0, 0.0, 0.4, -0.2, 0.0,   # 左腿：微屈膝站立姿
            -0.2, 0.0, 0.0, 0.4, -0.2, 0.0,   # 右腿
             0.0, 0.0, 0.0,                    # 腰部：竖直
             0.0, 0.4, 0.0, 1.2,               # 左臂：自然下垂（肘微屈）
             0.0,-0.4, 0.0, 1.2,               # 右臂
        ], dtype=np.float32)

        # ── 加载 MuJoCo 模型 ──
        print(f"[MuJoCo] 加载模型: {xml_file}")
        self.mj_model = mujoco.MjModel.from_xml_path(xml_file)
        self.mj_data  = mujoco.MjData(self.mj_model)
        # launch_passive：启动被动观察窗口（不驱动仿真步进，由我们手动写 qpos）
        self.viewer = mujoco.viewer.launch_passive(
            self.mj_model, self.mj_data,
            show_left_ui=False, show_right_ui=False
        )
        self.viewer.cam.distance  = 3.0   # 摄像机距离（米）
        self.viewer.cam.azimuth   = 90    # 方位角（度）：从正侧面观看
        self.viewer.cam.elevation = -15   # 仰角（度）：略俯视
        print("[MuJoCo] ? 仿真器窗口已启动")

        # ── 连接 Redis ──
        self.r = redis.Redis(
            host=redis_host, port=redis_port,
            db=0, decode_responses=True, socket_timeout=2.0
        )
        try:
            self.r.ping()
            print("[Redis] ? 连接成功")
        except redis.ConnectionError as e:
            raise RuntimeError(f"[Redis] 连接失败: {e}")

        # 初始化 Redis 键：写入默认直立姿态，防止 RL policy 读到未初始化的值
        d = np.zeros(33, dtype=np.float32)
        d[0] = 0.78  # root_z：G1 站立时髋部高度
        self.r.set(REDIS_KEY_MIMIC, json.dumps(d.tolist()))
        self.r.set(REDIS_KEY_HAND,  json.dumps([0.] * 6))

        # Redis 写入帧计数（仅用于日志，每 150 帧打印一次）
        self.frame_count = 0

    # -------------------------------------------------------------------------
    def connect_lumo(self):
        """初始化并连接 LuMo SDK。必须在 run() 开始前调用。"""
        LuMoSDKClient.Init()
        LuMoSDKClient.Connnect(self.lumo_ip)  # 注意：SDK 函数名拼写有误但保持原样
        print(f"[LuMo] ? 已连接到 {self.lumo_ip}")

    # -------------------------------------------------------------------------
    def find_bone(self, skeleton, name_contains):
        """
        在骨骼列表中按名称关键字查找骨骼节点。

        参数
        ----
        skeleton      : LuMo 骨骼对象，含 .skeletonBones 列表
        name_contains : str 或 list[str]
            若为列表，则按顺序尝试，返回第一个匹配项（用于同一骨骼有多种命名的情况）

        返回
        ----
        骨骼对象（含 .Name, .X, .Y, .Z, .qw/.qx/.qy/.qz 等属性）或 None
        """
        if isinstance(name_contains, list):
            # 多候选名称：逐一尝试，优先返回第一个找到的
            for pattern in name_contains:
                for bone in skeleton.skeletonBones:
                    if pattern.lower() in bone.Name.lower():
                        return bone
            return None
        # 单一关键字
        for bone in skeleton.skeletonBones:
            if name_contains.lower() in bone.Name.lower():
                return bone
        return None

    # -------------------------------------------------------------------------
    def convert_position_to_ros(self, pos):
        """
        将 LuMo 坐标系位置转换为 ROS 坐标系。

        LuMo: [X=右,  Y=上,  Z=前]
        ROS:  [X=前,  Y=左,  Z=上]

        转换规则（纯轴置换，无缩放）：
            X_ros = Z_lumo   (前 ← 前)
            Y_ros = X_lumo   (左 ← 右，符号由 LuMo 右手系保证)
            Z_ros = Y_lumo   (上 ← 上)

        参数
        ----
        pos : array-like, shape (3,)  LuMo 系位置（米，已乘 scale）

        返回
        ----
        ndarray, shape (3,)  float64  ROS 系位置
        """
        return np.array([pos[2], pos[0], pos[1]], dtype=np.float64)

    # -------------------------------------------------------------------------
    def convert_rotation_to_ros(self, qw, qx, qy, qz):
        """
        将 LuMo 四元数旋转转换为 ROS 坐标系下的四元数。

        算法：
            1. 由 LuMo 四元数构造旋转矩阵 R_lumo
            2. 定义轴置换矩阵 T（与 convert_position_to_ros 一致）：
                   | 0 0 1 |
               T = | 1 0 0 |
                   | 0 1 0 |
            3. R_ros = T @ R_lumo @ T^T
            4. 从 R_ros 提取四元数

        参数
        ----
        qw, qx, qy, qz : float  LuMo 四元数分量（w 优先格式）

        返回
        ----
        ndarray, shape (4,)  float64  ROS 系四元数，格式 [w, x, y, z]（MuJoCo 惯例）
        """
        # 归一化防止数值漂移
        q = np.array([qw, qx, qy, qz], dtype=np.float64)
        q /= np.linalg.norm(q)

        # scipy 使用 [x,y,z,w] 格式
        r_obj   = R.from_quat([qx, qy, qz, qw])
        rot_mat = r_obj.as_matrix()

        # 轴置换矩阵 T（坐标轴重排）
        T = np.array([[0, 0, 1],
                      [1, 0, 0],
                      [0, 1, 0]], dtype=np.float64)

        new_rot_mat = T @ rot_mat @ T.T
        new_r = R.from_matrix(new_rot_mat)
        new_q = new_r.as_quat()  # scipy 输出 [x,y,z,w]

        # 转换为 MuJoCo 期望的 [w,x,y,z] 格式
        return np.array([new_q[3], new_q[0], new_q[1], new_q[2]], dtype=np.float64)

    # -------------------------------------------------------------------------
    def get_foot_positions(self, skeleton):
        """
        获取左右脚在 ROS 坐标系下的位置（米）。

        使用多候选名称匹配，兼容不同版本 LuMo SDK 的骨骼命名差异。
        仅首帧调用，用于确定地面零点。

        返回
        ----
        left_pos, right_pos : ndarray(3,) 或 None
            若对应脚骨骼不存在则返回 None
        """
        # 按优先级尝试多个候选骨骼名称
        left_foot = (
            self.find_bone(skeleton, "left_foot")  or
            self.find_bone(skeleton, "l_foot")     or
            self.find_bone(skeleton, "left_ankle") or
            self.find_bone(skeleton, "l_ankle")
        )
        right_foot = (
            self.find_bone(skeleton, "right_foot")  or
            self.find_bone(skeleton, "r_foot")      or
            self.find_bone(skeleton, "right_ankle") or
            self.find_bone(skeleton, "r_ankle")
        )

        left_pos = right_pos = None

        if left_foot:
            raw = np.array([left_foot.X, left_foot.Y, left_foot.Z]) * self.scale
            left_pos = self.convert_position_to_ros(raw)

        if right_foot:
            raw = np.array([right_foot.X, right_foot.Y, right_foot.Z]) * self.scale
            right_pos = self.convert_position_to_ros(raw)

        return left_pos, right_pos

    # -------------------------------------------------------------------------
    def extract_root(self, skeleton):
        """
        从骨骼帧中提取机器人根节点（髋部）的位置和姿态。

        流程：
            1. 找到 hips 骨骼，读取 mm 坐标 → 转 ROS 坐标系（米）
            2. 首帧：用双脚最低点确定地面零点（ground_level），
               记录首帧髋骨离地距离（hips_to_ground_init）
            3. 后续帧：根据髋骨高度变化量，叠加到 G1 初始站立高度（0.793m）上，
               得到机器人的 root_pos[z]，并 clamp 到 0.4m 防止穿地
            4. 将 LuMo 四元数转换为 ROS 系，输出两种格式：
               - root_rot_xyzw：供 scipy / RL 计算（[x,y,z,w]）
               - root_rot_wxyz：供 MuJoCo qpos 写入（[w,x,y,z]）

        参数
        ----
        skeleton : LuMo 骨骼对象

        返回
        ----
        root_pos      : ndarray (3,) float32  机器人根节点位置（米，ROS 系）
        root_rot_xyzw : ndarray (4,) float64  四元数 [x,y,z,w]
        root_rot_wxyz : ndarray (4,) float64  四元数 [w,x,y,z]
        """
        # 查找髋部骨骼（优先 "hips"，找不到则取索引 1）
        hips = self.find_bone(skeleton, "hips")
        if hips is None:
            hips = skeleton.skeletonBones[1]

        # LuMo mm → ROS 坐标系（米）
        hips_raw = np.array([hips.X, hips.Y, hips.Z], dtype=np.float64) * self.scale
        hips_pos = self.convert_position_to_ros(hips_raw)

        # 获取双脚位置，仅首帧使用
        left_foot_pos, right_foot_pos = self.get_foot_positions(skeleton)

        if not self.is_initialized:
            # ── 首帧地面标定 ──
            # 取双脚中更低的那个作为地面高度（防止单脚抬起时误判）
            foot_heights = []
            if left_foot_pos  is not None: foot_heights.append(left_foot_pos[2])
            if right_foot_pos is not None: foot_heights.append(right_foot_pos[2])

            # 若双脚均不可用，则估算地面（髋高 - 0.85m，粗略人体比例）
            self.ground_level        = min(foot_heights) if foot_heights else hips_pos[2] - 0.85
            self.hips_to_ground_init = hips_pos[2] - self.ground_level

            print(f"[Init] Ground={self.ground_level:.3f}m  "
                  f"Hips={hips_pos[2]:.3f}m  "
                  f"Offset={self.hips_to_ground_init:.3f}m")
            self.is_initialized = True

        # ── 根节点高度计算 ──
        # height_change：动捕演员当前相对于初始状态的高度变化量（米）
        # 正值 = 跳跃/抬高，负值 = 下蹲
        height_change = (hips_pos[2] - self.ground_level) - self.hips_to_ground_init

        root_pos = np.array([
            hips_pos[0],
            hips_pos[1],
            max(self.initial_root_z + height_change, 0.4),  # 0.4m 下限防穿地
        ], dtype=np.float32)

        # 每 60 帧打印一次高度，方便调试
        self._frame_count += 1
        if self._frame_count % 60 == 0:
            print(f"[Frame {self._frame_count}] root_z={root_pos[2]:.3f}")

        # ── 旋转转换 ──
        # LuMo 骨骼旋转 → ROS 系四元数（MuJoCo 格式 [w,x,y,z]）
        root_rot_wxyz = self.convert_rotation_to_ros(hips.qw, hips.qx, hips.qy, hips.qz)
        # 转换为 scipy/RL 格式 [x,y,z,w]
        root_rot_xyzw = np.array([
            root_rot_wxyz[1], root_rot_wxyz[2],
            root_rot_wxyz[3], root_rot_wxyz[0],
        ])

        return root_pos, root_rot_xyzw, root_rot_wxyz

    # -------------------------------------------------------------------------
    def extract_joints(self, motor_angles):
        """
        将 LuMo SDK 返回的字典形式关节角映射为标准 29DOF 数组。

        步骤：
            1. 用 JOINT_MAP 将 LuMo 键名（如 'L_ELBOW'）
               替换为 URDF 标准名（如 'left_elbow_joint'）
            2. 按 JOINT_ORDER 顺序组装成长度 29 的 numpy 数组
               （JOINT_ORDER 中未出现的关节填 0.0）

        参数
        ----
        motor_angles : dict  { LuMo键名: 关节角(弧度) }

        返回
        ----
        ndarray (29,) float64  标准顺序的关节角数组
        """
        # 第一步：键名映射（未在 JOINT_MAP 中的键原样保留）
        mapped = {}
        for lumo_key, value in motor_angles.items():
            mapped[self.JOINT_MAP.get(lumo_key, lumo_key)] = value

        # 第二步：按标准顺序填充数组
        joints = np.zeros(29, dtype=np.float64)
        for i, name in enumerate(self.JOINT_ORDER):
            joints[i] = mapped.get(name, 0.0)  # 缺失关节填 0

        return joints

    # -------------------------------------------------------------------------
    def map_29_to_23(self, joints_29):
        """
        将 29DOF 关节数组压缩为 RL policy 期望的 23DOF 格式。

        G1 的 RL policy 使用 23DOF（不含腕的 pitch/yaw）：
            双腿(12) + 腰(3) + 左臂肩肘(4) + 右臂肩肘(4) = 23

        左/右腕的 roll（joints_29[19] 和 joints_29[26]）
        将在 build_mimic_obs_33 中单独插入 dof_pos_25 的特定槽位，
        不包含在本函数返回的 23 个值中。

        参数
        ----
        joints_29 : ndarray (29,) float64

        返回
        ----
        ndarray (23,) float32  RL policy DOF 顺序的关节角
        """
        # 从 default_dof_pos 复制一份作为基础（保留默认值）
        g1 = self.default_dof_pos.copy()

        # 双腿（索引 0-11 完全对应）
        g1[0:6]  = joints_29[0:6]    # 左腿
        g1[6:12] = joints_29[6:12]   # 右腿

        # 腰部（索引 12-14 对应）
        g1[12] = joints_29[12]   # 腰 yaw
        g1[13] = joints_29[13]   # 腰 roll
        g1[14] = joints_29[14]   # 腰 pitch

        # 左臂肩 + 肘（joints_29[15:19] → g1[15:19]，直接对应）
        g1[15:19] = joints_29[15:19]

        # 右臂肩 + 肘（joints_29[22:26] → g1[19:23]，跳过左腕的 3 个关节）
        # joints_29 排列：…左肘[18], 左腕roll[19], 左腕pitch[20], 左腕yaw[21],
        #                  右肩pitch[22], …
        g1[19:23] = joints_29[22:26]

        return g1

    # -------------------------------------------------------------------------
    
    def safe_clip_joints(self, joints_29: np.ndarray) -> np.ndarray:
        """
        双重安全保护：
        1. 软限位裁剪：将关节角限制在安全区间内
        2. 帧间 delta 裁剪：相比上一帧变化量不超过 _DELTA_LIMITS_29
        两道保护均作用于送入 Redis 的指令，不影响 MuJoCo 可视化。
        """
        # 第一道：软限位（绝对位置约束）
        clipped = np.clip(joints_29, self._SOFT_LOWER_29, self._SOFT_UPPER_29)

        # 第二道：帧间变化量约束（防止突变）
        if self._prev_joints29 is not None:
            delta = clipped - self._prev_joints29
            delta_clipped = np.clip(delta, -self._DELTA_LIMITS_29, self._DELTA_LIMITS_29)
            clipped = self._prev_joints29 + delta_clipped

        self._prev_joints29 = clipped.copy()
        return clipped

    def build_mimic_obs_33(self, root_pos, root_rot_xyzw,
                           dof23, left_wrist, right_wrist):
        """
        构建 33 维 mimic 观测向量，与 RL 训练时 motion_lib 生成的格式完全对齐。

        向量布局：
            [0]      root_pos[2]         髋部高度（Z，米）
            [1]      roll                横滚角（弧度）
            [2]      pitch               俯仰角（弧度）
            [3]      yaw                 偏航角（弧度）
            [4]      root_vel_x          机体系前向速度（m/s，IIR 滤波）
            [5]      root_vel_y          机体系侧向速度（m/s，IIR 滤波）
            [6]      root_vel_z          垂直速度（m/s，IIR 滤波）
            [7]      ang_vel_z           机体系 Z 轴角速度（rad/s，滑动平均）
            [8:33]   dof_pos_25          25 个关节角（弧度）

        ── 线速度计算流程 ──
            1. 位置差分（世界系）：v_world = (pos_t - pos_{t-1}) / dt
            2. 绕 Z 轴旋转 yaw 角，投影到机体系：
                   vx_body =  cos(yaw) * vx_w + sin(yaw) * vy_w
                   vy_body = -sin(yaw) * vx_w + cos(yaw) * vy_w
                   vz_body =  vz_w
            3. IIR 一阶低通滤波（α=0.4）：
                   v_filtered = α * v_raw + (1-α) * v_filtered_prev

        ── 角速度计算流程 ──
            1. 差分四元数：dq = quat_diff_np(q_{t-1}, q_t) = q_t * q_{t-1}^{-1}
            2. 指数映射 + 乘帧率得世界系角速度：
                   ω_world = quat_to_exp_map_np(dq) * fps   （rad/s，世界系）
            3. 推入 19 帧滑动窗口，取窗口均值（复刻 motion_lib smooth(box_pts=19)）
            4. 转机体系 Z 分量：
                   ω_body = R_yaw^{-1} @ ω_world_smoothed
                   ang_vel_z = clip(ω_body[2], -5, 5)

        ── dof_pos_25 组装 ──
            dof_pos_25[_OTHER_IDS] = dof23       （23 个普通关节，按 _OTHER_IDS 插入）
            dof_pos_25[19]         = left_wrist  （左腕 roll，独立槽位）
            dof_pos_25[24]         = right_wrist （右腕 roll，独立槽位）

        参数
        ----
        root_pos      : ndarray (3,) float32  根节点位置（ROS 系，米）
        root_rot_xyzw : ndarray (4,) float64  根节点四元数 [x,y,z,w]
        dof23         : ndarray (23,) float32 23DOF 关节角
        left_wrist    : float  左腕 roll 角（弧度）
        right_wrist   : float  右腕 roll 角（弧度）

        返回
        ----
        ndarray (33,) float32  mimic 观测向量
        """
        # ── RPY 提取 ──
        # 使用 'xyz' 内旋（等价于 'sxyz' 外旋），与 RL 训练端一致
        eu = R.from_quat(root_rot_xyzw).as_euler('xyz', degrees=False)
        roll, pitch, yaw = float(eu[0]), float(eu[1]), float(eu[2])

        # ── 线速度（机体系，IIR 滤波）──
        if self._prev_root_pos is not None:
            # 世界系速度（差分 / dt）
            v_world = (root_pos - self._prev_root_pos) / self.control_dt

            # 旋转到机体系（仅绕 Z 轴旋转 yaw）
            cy, sy = np.cos(yaw), np.sin(yaw)
            raw_vel = np.array([
                 cy * v_world[0] + sy * v_world[1],   # 机体 x（前向）
                -sy * v_world[0] + cy * v_world[1],   # 机体 y（侧向）
                 v_world[2],                           # 机体 z（垂直）
            ], dtype=np.float32)

            # IIR 滤波：α * 新值 + (1-α) * 旧值
            self._filtered_vel = (
                self._vel_alpha * raw_vel
                + (1.0 - self._vel_alpha) * self._filtered_vel
            )
            root_vel = self._filtered_vel.copy()
        else:
            # 首帧没有上一帧数据，速度置零
            root_vel = np.zeros(3, dtype=np.float32)

        # 保存当前帧位置供下一帧差分
        self._prev_root_pos = root_pos.copy()

        # ── 角速度（机体系 Z 轴，滑动平均）──
        if self._prev_rot_xyzw is not None:
            # 步骤 1：求差分四元数 dq = q_t * q_{t-1}^{-1}
            dq = quat_diff_np(self._prev_rot_xyzw, root_rot_xyzw)

            # 步骤 2：exp_map 转旋转向量，再乘帧率 → 世界系角速度（rad/s）
            exp_map      = quat_to_exp_map_np(dq)
            ang_vel_world = exp_map * self._fps   # 形状 (3,)

            # 步骤 3：推入滑动窗口，取均值（复刻 motion_lib smooth）
            self._ang_vel_window.append(ang_vel_world)
            ang_vel_smoothed = np.mean(self._ang_vel_window, axis=0)  # (3,)

            # 步骤 4：旋转到机体系，取 Z 分量并 clip
            r_yaw        = R.from_euler('z', yaw)
            ang_vel_body = r_yaw.inv().apply(ang_vel_smoothed.astype(np.float64))
            ang_vel_z    = float(np.clip(ang_vel_body[2], -5.0, 5.0))

        else:
            # 首帧角速度置零
            ang_vel_z = 0.0

        # 保存当前帧四元数供下一帧差分
        self._prev_rot_xyzw = root_rot_xyzw.copy()

        # ── dof_pos_25 组装 ──
        # 25DOF 排列：23 个普通关节 + 左腕 roll（槽位 19）+ 右腕 roll（槽位 24）
        dof_pos_25 = np.zeros(25, dtype=np.float32)
        dof_pos_25[_OTHER_IDS] = dof23       # 23 个普通关节填入非腕槽位
        dof_pos_25[19]         = left_wrist  # 左腕 roll
        dof_pos_25[24]         = right_wrist # 右腕 roll
        
        if self._filtered_dof25 is None:
            self._filtered_dof25 = dof_pos_25.copy()   # 首帧直接初始化
        else:
            # 逐关节 IIR：α越小越平滑
            self._filtered_dof25 = (
                self._dof_alpha * dof_pos_25
                + (1.0 - self._dof_alpha) * self._filtered_dof25
            )
        dof_pos_25 = self._filtered_dof25.copy()

        # ── 拼接最终 33 维向量 ──
        mimic_33 = np.concatenate([
            [root_pos[2]],              # [0]    髋部高度
            [roll, pitch, yaw],         # [1:4]  RPY 欧拉角
            root_vel,                   # [4:7]  机体系线速度
            [ang_vel_z],               # [7]    机体系 Z 角速度
            dof_pos_25,                # [8:33] 25DOF 关节角
        ]).astype(np.float32)

        assert mimic_33.shape == (33,), f"期望 (33,)，实际 {mimic_33.shape}"
        return mimic_33

    # -------------------------------------------------------------------------
    def send_to_redis(self, root_pos, root_rot_xyzw, joints_29):
        """
        将当前帧数据构建为 mimic 观测，通过 Redis pipeline 原子写入。

        步骤：
            1. map_29_to_23：提取 23DOF 关节角
            2. 单独提取左/右腕 roll（joints_29[19], joints_29[26]）
            3. build_mimic_obs_33：构建 33 维观测
            4. pipeline 批量写入（减少 RTT，保证两个键同帧更新）

        使用 pipeline(transaction=False) 以降低延迟
        （不需要原子性保证，吞吐量优先）。

        参数
        ----
        root_pos      : ndarray (3,) float32
        root_rot_xyzw : ndarray (4,) float64
        joints_29     : ndarray (29,) float64
        """
        joints_29 = self.safe_clip_joints(joints_29.astype(np.float32))

        # 提取 23DOF（普通关节）
        dof23 = self.map_29_to_23(joints_29).astype(np.float32)

        # 腕 roll 单独提取（guard 防止数组越界）
        left_wrist  = float(joints_29[19]) if len(joints_29) > 19 else 0.0
        right_wrist = float(joints_29[26]) if len(joints_29) > 26 else 0.0

        # 构建 33 维观测
        mimic_33 = self.build_mimic_obs_33(
            root_pos, root_rot_xyzw, dof23, left_wrist, right_wrist
        )

        # Pipeline 批量写入（两个键在同一个网络往返内完成）
        pipe = self.r.pipeline(transaction=False)
        pipe.set(REDIS_KEY_MIMIC, json.dumps(mimic_33.tolist()))
        pipe.set(REDIS_KEY_HAND,  json.dumps([0.] * 6))  # 手部始终置零
        pipe.execute()

        # 每 150 帧打印一次关键状态，便于实时监控
        self.frame_count += 1
        if self.frame_count % 150 == 0:
            print(f"[Redis] 帧{self.frame_count:5d} | "
                  f"z={mimic_33[0]:.3f} "
                  f"rpy=({mimic_33[1]:.2f},{mimic_33[2]:.2f},{mimic_33[3]:.2f}) "
                  f"vel=({mimic_33[4]:.2f},{mimic_33[5]:.2f},{mimic_33[6]:.2f}) "
                  f"ang_vel_z={mimic_33[7]:.3f}")

    # -------------------------------------------------------------------------
    def update_mocap_viewer(self, root_pos, root_rot_wxyz, joints_29):
        """
        将当前帧数据写入 MuJoCo 仿真状态，驱动可视化窗口实时预览。

        MuJoCo G1 模型的 qpos 布局（32 维）：
            qpos[0:3]   = root_pos           世界坐标位置 (x,y,z)（米）
            qpos[3:7]   = root_rot_wxyz      根节点四元数 [w,x,y,z]
            qpos[7:32]  = 25 个关节角        按模型 DOF 顺序

        29DOF → 25DOF qpos 的映射（跳过腕的 pitch/yaw）：
            qpos_joints[0:6]   ← joints_29[0:6]    左腿 6DOF
            qpos_joints[6:12]  ← joints_29[6:12]   右腿 6DOF
            qpos_joints[12:15] ← joints_29[12:15]  腰 3DOF
            qpos_joints[15:19] ← joints_29[15:19]  左臂肩+肘 4DOF
            qpos_joints[19]    ← joints_29[19]      左腕 roll
            qpos_joints[20:24] ← joints_29[22:26]  右臂肩+肘 4DOF（跳过左腕pitch/yaw）
            qpos_joints[24]    ← joints_29[26]      右腕 roll

        参数
        ----
        root_pos      : ndarray (3,) float32  根节点位置（米）
        root_rot_wxyz : ndarray (4,) float64  四元数 [w,x,y,z]（MuJoCo 格式）
        joints_29     : ndarray (29,) float64  29DOF 关节角
        """
        # 写入根节点位置和姿态
        self.mj_data.qpos[0:3] = root_pos
        self.mj_data.qpos[3:7] = root_rot_wxyz  # MuJoCo 要求 [w,x,y,z]

        # 组装 25DOF qpos（选取 29DOF 中模型支持的关节）
        qpos_joints = np.zeros(25, dtype=np.float64)
        qpos_joints[0:6]   = joints_29[0:6]    # 左腿
        qpos_joints[6:12]  = joints_29[6:12]   # 右腿
        qpos_joints[12:15] = joints_29[12:15]  # 腰部
        qpos_joints[15:19] = joints_29[15:19]  # 左臂肩+肘
        qpos_joints[19]    = joints_29[19]      # 左腕 roll
        qpos_joints[20:24] = joints_29[22:26]  # 右臂肩+肘（跳过左腕pitch[20]/yaw[21]）
        qpos_joints[24]    = joints_29[26]      # 右腕 roll

        self.mj_data.qpos[7:32] = qpos_joints

        # 清零速度（被动模式下不做动力学积分，速度无意义）
        self.mj_data.qvel[:] = 0

        # 执行正向运动学：根据 qpos 更新所有 body 的 xpos / xmat
        mujoco.mj_forward(self.mj_model, self.mj_data)

        # 将摄像机 lookat 对准 pelvis（跟随机器人移动）
        try:
            pelvis_id = self.mj_model.body("pelvis").id
            self.viewer.cam.lookat = self.mj_data.xpos[pelvis_id]
        except Exception:
            pass  # 模型无 pelvis body 时跳过（不影响功能）

        # 将当前渲染帧推送到窗口
        self.viewer.sync()

    # -------------------------------------------------------------------------
    def run(self):
        """
        主控制循环：50Hz 定时运行，直到 MuJoCo 窗口关闭或 Ctrl+C 中断。

        每帧流程：
            1. LuMoSDKClient.ReceiveData(0)  ← 非阻塞获取最新骨骼帧
            2. 跳过空帧和未追踪的骨骼
            3. extract_root()   → 根节点位置、旋转（两种四元数格式）
            4. extract_joints() → 29DOF 关节角
            5. send_to_redis()  → 写 mimic 观测到 Redis
            6. update_mocap_viewer() → 更新 MuJoCo 窗口
            7. sleep(remaining) → 精确对齐 20ms 控制周期

        退出处理：
            正常退出或 Ctrl+C 均会将 Redis 键重置为安全的直立姿态（root_z=0.78），
            防止 RL policy 在重连时读到残留的异常观测值。
        """
        self.connect_lumo()
        print("\n" + "="*55)
        print("  ? LuMo 动捕 → TWIST → MuJoCo/torch_utils 兼容模式")
        print("  按 Ctrl+C 退出")
        print("="*55 + "\n")

        try:
            while self.viewer.is_running():
                t_start = time.time()

                # 拉取最新帧（参数 0 = 非阻塞，立即返回）
                frame = LuMoSDKClient.ReceiveData(0)
                if frame is None or not frame.skeletons:
                    # 无数据帧：保持窗口刷新，短暂休眠等待
                    self.viewer.sync()
                    time.sleep(0.001)
                    continue

                for skeleton in frame.skeletons:
                    # 跳过未被追踪的骨骼（如演员走出追踪区域）
                    if not skeleton.IsTrack:
                        continue

                    # 提取根节点状态
                    r_pos, r_rot_xyzw, r_rot_wxyz = self.extract_root(skeleton)
                    # 提取关节角（29DOF）
                    d_pos = self.extract_joints(skeleton.MotorAngle)

                    # 写入 Redis（33 维 mimic 观测）
                    self.send_to_redis(r_pos, r_rot_xyzw, d_pos)
                    # 更新 MuJoCo 可视化
                    self.update_mocap_viewer(r_pos, r_rot_wxyz, d_pos)

                # ── 精确定时 ──
                # 计算本帧已用时间，sleep 剩余部分以对齐 20ms 周期
                remaining = self.control_dt - (time.time() - t_start)
                if remaining > 0:
                    time.sleep(remaining)

        except KeyboardInterrupt:
            print("\n[Main] Ctrl+C，正在退出...")

        finally:
            # ── 安全退出：重置 Redis 为初始直立姿态 ──
            d = np.zeros(33, dtype=np.float32)
            d[0] = 0.78  # 安全站立高度
            self.r.set(REDIS_KEY_MIMIC, json.dumps(d.tolist()))
            self.r.set(REDIS_KEY_HAND,  json.dumps([0.] * 6))

            self.viewer.close()
            LuMoSDKClient.Close()
            print("[LuMo] 已断开连接")


# =============================================================================
# 入口
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="LuMo 动捕 → G1 MuJoCo/Redis mimic 控制器",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--lumo-ip',    default='192.168.1.105',
                        help='LuMo 设备 IP 地址')
    parser.add_argument('--xml-file',   default='assets/g1/g1_sim2sim_with_wrist_roll.xml',
                        help='MuJoCo G1 模型 XML 文件路径')
    parser.add_argument('--redis-host', default='localhost',
                        help='Redis 服务器主机名')
    parser.add_argument('--redis-port', type=int, default=6379,
                        help='Redis 端口号')
    args = parser.parse_args()

    LuMoTwistSimController(
        lumo_ip    = args.lumo_ip,
        xml_file   = args.xml_file,
        redis_host = args.redis_host,
        redis_port = args.redis_port,
    ).run()


if __name__ == "__main__":
    main()