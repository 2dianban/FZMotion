# FZMotion

把人体动捕数据实时映射到 **Unitree G1 人形机器人** 上：先在 MuJoCo 里看到数字人在动，按一下键就切到真机跟着动。支持两路动捕源（LuMo 光学、ReboCap 惯性）、可叠加 RL 运动跟踪策略，并带录制回放。

```
动捕源                    重定向                   策略层                 执行体
─────────            ───────────────          ──────────────        ─────────────
LuMo 光学动捕   ──┐                         ┌─ MuJoCo 仿真窗口
(ZeroMQ 6868)     │   ┌────────────────┐    │   (实时预览)
                  ├──▶│ 关节映射 / 根位姿 │──▶ │
ReboCap 惯性    ──┘   │ 四元数重定向      │    └─ Redis ─▶ TWIST RL 策略 ─▶ 真机 G1
(WebSocket/ngrok)     │ 33 维 mimic obs  │                        (DDS / unitree_sdk2py)
                      └────────────────┘
```

## 核心特性

- **双动捕源接入**：LuMo 走 ZeroMQ + Protobuf；ReboCap 走 WebSocket，也支持通过 ngrok 隧道跨网络回传
- **仿真先行**：所有链路都能先在 MuJoCo 里验证动作，确认无误再上真机
- **仿真↔真机按键切换**：`web_*` 系列脚本内按 `r` 键从仿真切到真机遥操作，无需重启进程
- **RL 策略叠加**：内置 TWIST 通用运动跟踪器（`assets/twist_general_motion_tracker.pt`）与 IsaacGym 训练的站立策略（`policies/`），策略通过 Redis 拿目标、输出关节指令
- **真机部署**：`deploy_real/` 下基于 `unitree_sdk2py` 的 DDS 低层控制服务，覆盖 G1 23 自由度（12 腿 + 11 腰臂）
- **录制与回放**：HDF5 记录动捕帧，`test_play.py` 离线复现
- **模型齐全**：G1 的 12 DoF / 29 DoF 的 MJCF 与 URDF、带手/带腕滚转的多套碰撞体、STL 网格

## 目录结构

```
FZMotion/
├── LUMO.py                        # LuMo 光学动捕 → 29DoF 关节 → Redis + MuJoCo 预览
├── lumo_twist_teleop.py          
├── lumo1.py / lumojiexi.py        # 同链路的其他迭代版本 
├── LuMoSDKClient.py               # LuMo SDK 极简封装（Init/Connect/ReceiveData/Close）
├── LusterFrameStruct_pb2.py       # LuMo 帧结构 Protobuf 定义
│
├── realtime_mujoco_viewer.py      # ReboCap 直连 SDK → MuJoCo（全局旋转模式）
├── main.py                        # 同上，配置抽离到 config.py
├── main_local_joints.py           # 局部关节模式（use_global_rotation=False）
├── config.py                      # 传感器→G1 关节映射、根高度偏移、模型路径
│
├── webreceiver.py                 # ReboCap WebSocket 接收 + ngrok 回退
├── webreceiver_twist.py           
├── web_wifi.py                    # 局域网 WiFi 直连版
├── web_ngotk.py                   # 单进程版：内置隧道 + 仿真/真机切换
├── web_to_robot.py                # 智能连接版：局域网扫描优先，失败回落 ngrok
├── webserver.py                   # ngrok 服务端（给动捕端跑）
├── RL_legs_webreceiver.py         # 接收端 + 腿部 RL 策略
│
├── deploy_real/
│   ├── server_low_level_g1_sim.py     # MuJoCo 里的低层策略服务（torch 推理）
│   ├── server_low_level_g1_real.py    # 真机低层策略服务（unitree_sdk2py DDS）
│   ├── server_high_level_motion_lib.py# MotionLib（.pkl）驱动的参考实现
│   └── server_motion_optitrack_v2 (legacy).py  # OptiTrack 光学动捕旧链路
│
├── robot_control/
│   ├── g1_wrapper.py              # G1 真机收发封装（LowCmd/LowState + CRC）
│   └── configs/g1.yaml            # 刚度/阻尼/默认角/关节索引
├── data_utils/                    # 四元数工具与观测维度常量
├── unitree_sdk2py/                # 官方 SDK 内嵌副本
├── rebocap_ws_sdk/                # ReboCap SDK（py36~py312 各一份 .pyd）
│
├── assets/
│   ├── g1/                        # 12/29 DoF MJCF、URDF、碰撞体、网格
│   ├── unitree_g1/                # 官方 G1 模型（含原始 LICENSE）
│   └── twist_general_motion_tracker.pt
├── xml/                           # g1_29dof.xml + scene.xml（web_* 默认模型）
├── policies/                      # 12dof_stand_1/2.pt、29dof_stand.pt
├── recordings/                    # 录制样本 HDF5
├── test_record.py / test_play.py  # 录制与回放
└── requirements.txt
```

## 环境准备

```bash
git clone https://github.com/2dianban/FZMotion.git
cd FZMotion
pip install -r requirements.txt
```

`requirements.txt` 只列了 MuJoCo / SciPy / numpy / pyngrok / websocket-client，实际跑不同链路还需要：

| 链路 | 额外依赖 |
|---|---|
| LuMo 光学动捕 | `redis` `pyzmq` `protobuf` |
| TWIST / IsaacGym 策略 | `torch`（CUDA 版）、`tqdm` `rich` |
| 真机部署 | `unitree_sdk2py`（已内嵌）、`cyclonedds` |
| 录制回放 | `h5py` |
| ReboCap 动捕 | `rebocap_ws_sdk`（已内嵌，按 Python 版本选 `.pyd`） |

Python 3.6–3.12 均可使用 ReboCap SDK；LuMo 链路需要注意 protobuf 版本，脚本开头已强制 `PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python` 避开 C 扩展冲突。

## 快速开始

### 1. ReboCap 惯性动捕 → MuJoCo 预览

```bash
python realtime_mujoco_viewer.py --model_path xml/scene.xml --calibrate
```

`--calibrate` 会让你先摆 T-pose 做标定。ReboCap 只用了 12 个传感器：

```
Chest / Waist / 左右上臂 / 左右小臂 / 左右手 / 左右大腿 / 左右小腿
```

想要更细的配置（根高度、旋转方向、关节映射）就改 `config.py`，或改用 `main.py`：

```bash
python main.py --model_path xml/scene.xml --calibrate
```

`main.py` 额外开放髋部自由度并做了脚部贴地约束。

### 2. 远程 / 无线场景

动捕主机和仿真机不在同一网段时，用 ngrok 打通：

```bash
# 动捕端
pip install pyngrok
python webserver.py            # 打印 wss:// 地址

# 仿真端
python webreceiver.py --calibrate --url wss://xxxx.ngrok-free.dev
```

局域网内更省事，用 `web_to_robot.py`，它会自动扫描常见网段，扫不到才回落隧道：

```bash
python web_to_robot.py --calibrate --g1-net enp2s0
```

这三种接收脚本都支持**仿真里按 `r` 键切真机**，`--switch-delay` 控制切换后延迟多久开始跟随。

### 3. LuMo 光学动捕 → G1 关节

```bash
python LUMO.py --lumo-ip 192.168.1.105 \
               --xml-file assets/g1/g1_sim2sim_with_wrist_roll.xml
```

数据流：LuMo 帧 → 提取根位姿与 29 关节 → 构造 33 维 mimic 观测 → 写入 Redis（`action_mimic_g1` / `action_hand_g1`）→ 同时驱动 MuJoCo 预览。

### 4. 叠加 TWIST RL 策略（仿真）

按顺序开两个终端：

```bash
# 终端 1：确保 Redis 在跑
redis-server --daemonize yes

# 终端 2：低层策略服务（仿真）
python deploy_real/server_low_level_g1_sim.py \
       --policy_path assets/twist_general_motion_tracker.pt

# 终端 3：动捕采集端
python LUMO.py --lumo-ip 192.168.1.105
```

`server_low_level_g1_sim.py` 还支持 `--record_video` 录制成视频。

### 5. 上真机

```bash
python deploy_real/server_low_level_g1_real.py \
       --policy_path assets/twist_general_motion_tracker.pt \
       --config_path robot_control/configs/g1.yaml \
       --net eno1
```

`--net` 必须填**连着 G1 的那张网卡名**（Linux 下 `eno1` / `enp2s0`，按实际改），`--device cuda` 为默认推理设备。安全提示：`g1.yaml` 里的刚度阻尼、默认角决定了上电姿态，改之前先在仿真里验证过。

### 6. 录制与回放

```bash
python test_record.py --output recordings/demo.hdf5 --calibrate
python test_play.py    --file recordings/demo.hdf5
```

## 关键约定

- **坐标与四元数**：LuMo SDK 是 X=右/Y=上/Z=前、单位毫米；ROS 系是 X=前/Y=左/Z=上、单位米；MuJoCo 用 `[w,x,y,z]`，SciPy 与 RL 侧用 `[x,y,z,w]`。跨层转换集中在 `data_utils/rot_utils.py` 与各脚本的 `quat_*` 工具函数里。
- **维度**：mimic 观测取 33 维，其中腕部索引为 `[27, 32]`，其余 31 维进策略；策略输出 23 个动作（12 腿 + 11 腰臂）。
- **Redis 解耦**：采集端只管写 Redis，策略端只管读，两边可以分别起停、分别部署在两台机器上。
- **模型选择**：`xml/scene.xml`（29DoF 基础）给旧脚本用；`assets/g1/g1_sim2sim_with_wrist_roll.xml` 带腕滚转，是 LuMo/TWIST 链路的默认模型；`assets/g1/g1_12dof.xml` 配合 12DoF 站立策略。

## 已知限制

- 根目录原有的 `Readme.md` 沿用了上游 `rebocap_g1_realtime` 项目的文档，里面提到的 `main_2.py` 在本仓库并不存在、`scene.xml` 实际位于 `xml/` 下，那份文档与现状有出入，以本 README 为准。
- `deploy_real/server_high_level_motion_lib.py` 依赖 `isaacgym` 和 `pose.utils.motion_lib_pkl`，仓库内未包含这两个依赖，只能作为参考实现阅读，无法直接运行。
- `lumojiexi.py` 的中文注释为 GBK 编码，在 UTF-8 环境下打开会是乱码，需要转码后阅读。
- `mjmodel.mjb`（约 84 MB）、`MJMODEL.TXT`（约 31 MB）属大文件，超出 GitHub 单文件建议上限，后续建议迁移到 Git LFS 管理。
- 真机链路仅在 Linux 下验证（脚本里有 `termios`/`tty` 依赖），Windows 上跑仿真链路没问题，切真机部分会把键盘监听降级。

## 相关链接

- ReboCap SDK 文档：https://doc.rebocap.com/en_US/SDK/
- Unitree G1 开发者支持：https://support.unitree.com/home/en/G1_developer
- Unitree MuJoCo 模型：https://github.com/unitreerobotics/unitree_mujoco
- TWIST 运动跟踪参考：https://github.com/YanjieZe/awesome-humanoid-robot-learning
- IsaacGym 训练侧：https://github.com/Koh-WH/g1_isaacgym
- rebocap方法参考：https://github.com/Koh-WH/Rebocap_mujoco
