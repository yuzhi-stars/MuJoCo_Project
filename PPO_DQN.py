# 从零开始读强化学习
# 环境负责模拟机器人，策略网络负责根据观测选动作，奖励用来评价动作效果。
# 一回合就是 reset 开始、不断 step、直到结束标志为 True 的整段过程。
# self 是当前环境对象自己。self.goal 让 reset、step 和奖励函数访问同一个目标。
#
# 本文件的数据流
# reset -> 回到 home 姿态 -> 生成目标 -> 输出十维 obs（七个关节角 + 三个目标坐标）。
# PPO.predict(obs) -> 输出七维 action，每维在 -1 到 1 之间。
# step(action) -> 映射为目标关节角 -> 写 ctrl -> mj_step -> 读取实际末端位置。
# _calc_reward -> 得到 reward -> 组装新 obs 和结束标记 -> 继续下一轮。
# 训练时 PPO 从多回合数据更新网络；测试时加载已有权重并使用 predict。
#
# 两种 model 名称要分清
# self.model 是 MuJoCo 物理模型，描述机器人结构。
# train_ppo/test_ppo 内的 model 是 PPO 学习算法与策略网络，用于 learn/predict/save。
# 文件名虽然包含 DQN，这份文件只实现了 PPO 调用。
#
# 默认入口 TRAIN_MODE=False，因此直接运行会先尝试加载 MODEL_PATH 中的权重。
# 这里还需要 gymnasium、stable_baselines3 和 torch；语法检查不会检查这些包是否齐全。
# 阅读原实现时请留意标注的问题：旧权重路径、四元数顺序、姿态奖励和跨回合状态。
#
# 强化学习学习导读
# 推荐先学 MuJoCo_project.py 的基础控制，再读此文件。
# 阅读路线：末尾入口 -> test_ppo/train_ppo -> PandaObstacleEnv.reset/step -> 奖励函数。
# 模型、学习算法与显示窗口是三个部分：MuJoCo 推进物理，PPO 选择动作，Viewer 显示画面。
# 下文标记的原代码问题需要单独验证，本次注释编辑保留了原可执行语句。

import numpy as np  # 导入 数组和向量运算工具，在代码里简称 np
import mujoco  # 导入 物理仿真库
# Gymnasium 定义强化学习环境接口：reset 开始一轮，step 执行动作并返回反馈。
import gymnasium as gym  # 导入 强化学习环境接口，在代码里简称 gym
from gymnasium import spaces  # 从 gymnasium 导入 spaces，后续可以直接用这些名称
# 本文件实际使用 PPO（近端策略优化），文件名中的 DQN 没有在这里实现。
from stable_baselines3 import PPO  # 从 stable_baselines3 导入 PPO，后续可以直接用这些名称
from stable_baselines3.common.env_util import make_vec_env  # 从 stable_baselines3.common.env_util 导入 make_vec_env，后续可以直接用这些名称
from stable_baselines3.common.vec_env import SubprocVecEnv  # 从 stable_baselines3.common.vec_env 导入 SubprocVecEnv，后续可以直接用这些名称
import torch.nn as nn  # 导入 神经网络层和激活函数，在代码里简称 nn
import warnings  # 导入 警告消息管理工具
import torch  # 导入 PyTorch 神经网络计算库
import mujoco.viewer  # 导入 MuJoCo 三维交互窗口
import time  # 导入 计时和等待工具
from typing import Optional  # 从 typing 导入 Optional，后续可以直接用这些名称
from scipy.spatial.transform import Rotation as R  # 从 scipy.spatial.transform 导入 Rotation（简称 R），后续可以直接用这些名称

# 忽略stable-baselines3的冗余UserWarning
warnings.filterwarnings("ignore", category=UserWarning, module="stable_baselines3.common.on_policy_algorithm")  # 按类别和模块筛选警告消息，改变它们是否显示

import os  # 导入 文件路径、文件操作和环境变量工具

# 在 /tmp 写标记，尝试限制只有一个进程显示窗口；检查和创建并非原子操作。
def write_flag_file(flag_filename="rl_visu_flag"):  # 定义 write_flag_file 函数，输入参数为 flag_filename；定义时先保存步骤，调用时才执行函数体
    flag_path = os.path.join("/tmp", flag_filename)  # 用于协调显示窗口的 /tmp 标记文件路径；右侧先把路径片段拼成文件路径
    try:  # 尝试执行缩进代码；出现匹配异常时跳到 except 处理
        with open(flag_path, "w") as f:  # 进入资源管理块，打开指定文件；w 模式会创建或覆盖这个文件，并取名 f；退出缩进块时自动清理
            f.write("This is a flag file")  # 把指定字符串写入已打开的文件
        return True  # 结束本次函数调用，将 True 返回给调用者
    except Exception as e:  # 捕获 Exception 异常，执行这个分支，避免该异常继续向外传播
        return False  # 结束本次函数调用，将 False 返回给调用者

# 判断显示标记是否存在；异常退出可能留下旧标记。
def check_flag_file(flag_filename="rl_visu_flag"):  # 定义 check_flag_file 函数，输入参数为 flag_filename；定义时先保存步骤，调用时才执行函数体
    flag_path = os.path.join("/tmp", flag_filename)  # 用于协调显示窗口的 /tmp 标记文件路径；右侧先把路径片段拼成文件路径
    return os.path.exists(flag_path)  # 结束本次函数调用，将 os.path.exists(flag_path) 返回给调用者

# 清除上次运行的显示标记，入口在开始前调用它。
def delete_flag_file(flag_filename="rl_visu_flag"):  # 定义 delete_flag_file 函数，输入参数为 flag_filename；定义时先保存步骤，调用时才执行函数体
    flag_path = os.path.join("/tmp", flag_filename)  # 用于协调显示窗口的 /tmp 标记文件路径；右侧先把路径片段拼成文件路径
    if not os.path.exists(flag_path):  # 当 not os.path.exists(flag_path) 为真时执行下一层缩进代码，否则跳过或进入 else
        return True  # 结束本次函数调用，将 True 返回给调用者
    try:  # 尝试执行缩进代码；出现匹配异常时跳到 except 处理
        os.remove(flag_path)  # 删除指定文件
        return True  # 结束本次函数调用，将 True 返回给调用者
    except Exception as e:  # 捕获 Exception 异常，执行这个分支，避免该异常继续向外传播
        return False  # 结束本次函数调用，将 False 返回给调用者

# 自定义机械臂到达目标环境：智能体观察关节角和目标位置，输出七个关节动作。
class PandaObstacleEnv(gym.Env):  # 定义 PandaObstacleEnv 类，把相关数据和操作放在同一种对象里；缩进部分是这个类的方法
    def __init__(self, visualize: bool = False):  # 定义 __init__ 函数，输入参数为 self, visualize；定义时先保存步骤，调用时才执行函数体；__init__ 在创建对象时自动执行，self 是新创建的对象自己
        super(PandaObstacleEnv, self).__init__()  # 调用 super(PandaObstacleEnv, self).__init__，将括号中的参数交给它执行并取得结果；先调用父类初始化，以建立 Gymnasium 基础接口
        if not check_flag_file():  # 当 not check_flag_file() 为真时执行下一层缩进代码，否则跳过或进入 else
            write_flag_file()  # 调用 write_flag_file，将括号中的参数交给它执行并取得结果
            self.visualize = visualize  # 保存是否开启三维显示的开关；右侧先读取 visualize 当前保存的值
        else:  # 前面的 if 条件不满足时执行这个分支
            self.visualize = False  # 保存是否开启三维显示的开关；右侧先使用常量 False
        self.handle = None  # 保存三维窗口句柄；None 表示尚未创建或已经关闭；右侧先使用常量 None

        self.model = mujoco.MjModel.from_xml_path('./model/franka_emika_panda/scene.xml')  # 将结果保存到 self.model，供后续代码使用；右侧先读取 XML 并编译模型，包含它引用的机械臂网格与其他文件；self.model 在这里特指物理模型，供同一环境的多个方法共用
        self.data = mujoco.MjData(self.model)  # 将结果保存到 self.data，供后续代码使用；右侧先为模型新建一份可变化的仿真状态；self.data 是当前环境的物理状态，多个并行环境各有自己的数据

        if self.visualize:  # 当 self.visualize 为真时执行下一层缩进代码，否则跳过或进入 else
            self.handle = mujoco.viewer.launch_passive(self.model, self.data)  # 保存三维窗口句柄；None 表示尚未创建或已经关闭；右侧先打开由本脚本负责推进物理的交互窗口
            self.handle.cam.distance = 3.0  # 将结果保存到 self.handle.cam.distance，供后续代码使用；右侧先使用常量 3.0
            self.handle.cam.azimuth = 0.0  # 将结果保存到 self.handle.cam.azimuth，供后续代码使用；右侧先使用常量 0.0
            self.handle.cam.elevation = -30.0  # 将结果保存到 self.handle.cam.elevation，供后续代码使用；右侧先计算表达式 -30.0
            self.handle.cam.lookat = np.array([0.2, 0.0, 0.4])  # 将结果保存到 self.handle.cam.lookat，供后续代码使用；右侧先把列表或已有数据转换成 NumPy 数组，便于进行向量计算

        # 按刚体名称寻找末端；名称必须存在于当前场景，否则返回的编号不能直接当有效末端使用。
        self.end_effector_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'ee_center_body')  # 将结果保存到 self.end_effector_id，供后续代码使用；右侧先用名称查询模型中指定种类对象的整数编号
        # 保存起点快照，用于采样目标和计算偏离参考直线的距离。
        self.initial_ee_pos = np.zeros(3, dtype=np.float32)  # 将结果保存到 self.initial_ee_pos，供后续代码使用；右侧先创建所有元素都为 0 的数组
        self.home_joint_pos = np.array([  # home位姿；学习提示：将结果保存到 self.home_joint_pos，供后续代码使用；右侧先把列表或已有数据转换成 NumPy 数组，便于进行向量计算；七个数分别对应 Panda 的七个关节，np.pi 表示圆周率
            0.0, -np.pi/4, 0.0, -3*np.pi/4,  # 继续填写上一行列表中的关节角，各项顺序需要对应模型关节顺序
            0.0, np.pi/2, np.pi/4  # 继续填写上一行列表中的关节角，各项顺序需要对应模型关节顺序
        ], dtype=np.float32)  # 结束上方跨行书写的参数、列表或字典，继续执行这一语句

        self.goal_size = 0.03  # 将结果保存到 self.goal_size，供后续代码使用；右侧先使用常量 0.03

        # 约束工作空间
        self.workspace = {  # 将结果保存到 self.workspace，供后续代码使用；右侧先建立字典，用键名保存和查找对应的值
            'x': [-0.5, 0.8],  # 字典的一项，冒号左边是键名，右边是这个键对应的值
            'y': [-0.5, 0.5],  # 字典的一项，冒号左边是键名，右边是这个键对应的值
            'z': [0.05, 0.3]  # 字典的一项，冒号左边是键名，右边是这个键对应的值
        }  # 结束上方跨行书写的参数、列表或字典，继续执行这一语句

        # 动作空间与观测空间
        # 七维连续动作，每维范围 [-1, 1]；后续映射到各关节的位置范围。
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(7,), dtype=np.float32)  # 声明智能体输出的七维连续动作格式；右侧先声明连续数值空间，包括范围、形状和数据类型
        # 7轴关节角度、目标位置
        # 观测共十维：七个关节角和目标点三个坐标。这里没有加入速度信息。
        self.obs_size = 7 + 3  # 将结果保存到 self.obs_size，供后续代码使用；右侧先7 与 3相加；NumPy 数组通常逐元素运算，@ 表示矩阵乘法
        # 描述观测数组的形状和数据类型，供训练框架检查。
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.obs_size,), dtype=np.float32)  # 声明智能体输入的十维观测格式；右侧先声明连续数值空间，包括范围、形状和数据类型

        self.goal = np.zeros(3, dtype=np.float32)  # 保存本回合目标位置，供观测、显示和奖励共用；右侧先创建所有元素都为 0 的数组
        self.np_random = np.random.default_rng(None)  # 将结果保存到 self.np_random，供后续代码使用；右侧先建立随机数生成器；同一种子可用于复现实验
        self.prev_action = np.zeros(7, dtype=np.float32)  # 保存上一次动作，用于下一步计算动作变化；右侧先创建所有元素都为 0 的数组
        # 成功距离阈值 0.005 米，即末端距离目标小于 5 毫米。
        self.goal_threshold = 0.005  # 将结果保存到 self.goal_threshold，供后续代码使用；右侧先使用常量 0.005

    # 拒绝采样：反复随机生成位置，直到满足距离及坐标约束；约束无解时循环不会退出。
    def _get_valid_goal(self) -> np.ndarray:  # 定义 _get_valid_goal 函数，输入参数为 self；定义时先保存步骤，调用时才执行函数体
        """生成有效目标点"""
        while True:  # 只要 True 为真就重复执行下方缩进代码；每轮重新检查条件
            goal = self.np_random.uniform(  # 这一回合随机选择的末端目标点；右侧先在给出的各维上下界内均匀随机取样
                low=[self.workspace['x'][0], self.workspace['y'][0], self.workspace['z'][0]],  # 每个维度允许的下限
                high=[self.workspace['x'][1], self.workspace['y'][1], self.workspace['z'][1]]  # 每个维度允许的上限
            )  # 结束上方跨行书写的参数、列表或字典，继续执行这一语句
            if 0.4 < np.linalg.norm(goal - self.initial_ee_pos) < 0.5 and goal[0] > 0.2 and goal[2] > 0.2:  # 当 0.4 < np.linalg.norm(goal - self.initial_ee_pos) < 0.5 and goal[0] > 0.2 and (goal[2] > 0.2) 为真时执行下一层缩进代码，否则跳过或进入 else
                return goal.astype(np.float32)  # 结束本次函数调用，将 goal.astype(np.float32) 返回给调用者

    def _render_scene(self) -> None:  # 定义 _render_scene 函数，输入参数为 self；定义时先保存步骤，调用时才执行函数体
        """渲染目标点"""
        if not self.visualize or self.handle is None:  # 当 not self.visualize or self.handle is None 为真时执行下一层缩进代码，否则跳过或进入 else
            return  # 结束本次函数调用，将 None 返回给调用者
        self.handle.user_scn.ngeom = 0  # 将结果保存到 self.handle.user_scn.ngeom，供后续代码使用；右侧先使用常量 0
        total_geoms = 1  # 将结果保存到 total_geoms，供后续代码使用；右侧先使用常量 1
        self.handle.user_scn.ngeom = total_geoms  # 将结果保存到 self.handle.user_scn.ngeom，供后续代码使用；右侧先读取 total_geoms 当前保存的值

        # 渲染目标点（蓝色）
        goal_rgba = np.array([0.1, 0.1, 0.9, 0.9], dtype=np.float32)  # 将结果保存到 goal_rgba，供后续代码使用；右侧先把列表或已有数据转换成 NumPy 数组，便于进行向量计算
        mujoco.mjv_initGeom(  # 设置一个仅供显示的几何体，例如红色轨迹小球
            self.handle.user_scn.geoms[0],  # 接上方语句：设置一个仅供显示的几何体，例如红色轨迹小球
            mujoco.mjtGeom.mjGEOM_SPHERE,  # 接上方语句：设置一个仅供显示的几何体，例如红色轨迹小球
            size=[self.goal_size, 0.0, 0.0],  # 几何尺寸，单位米；球体只使用第一项作为半径
            pos=self.goal,  # 显示物体的三维位置；转换为 float64 以匹配接口要求
            mat=np.eye(3).flatten(),  # 几何体朝向，3×3 单位矩阵展平成九个数；球的外观不受朝向影响
            rgba=goal_rgba  # 颜色与透明度，依次为红、绿、蓝、透明度，每项通常在 0 到 1 之间
        )  # 结束上方跨行书写的参数、列表或字典，继续执行这一语句

    # Gymnasium 的一轮初始化入口，返回 (观测, 附加信息)。
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None) -> tuple[np.ndarray, dict]:  # 定义 reset 函数，输入参数为 self, seed, options；定义时先保存步骤，调用时才执行函数体
        super().reset(seed=seed)  # 开始新回合，重置物理状态并生成新目标；先调用父类初始化，以建立 Gymnasium 基础接口
        if seed is not None:  # 当 seed is not None 为真时执行下一层缩进代码，否则跳过或进入 else
            self.np_random = np.random.default_rng(seed)  # 将结果保存到 self.np_random，供后续代码使用；右侧先建立随机数生成器；同一种子可用于复现实验

        # 重置关节到home位姿
        # 清除上一轮物理状态，恢复模型默认值，再由下方代码设置 home 关节角。
        mujoco.mj_resetData(self.model, self.data)  # 把仿真数据恢复到模型的默认初始状态
        self.data.qpos[:7] = self.home_joint_pos  # 将结果保存到 self.data.qpos[:7]，供后续代码使用；右侧先读取对象属性 self.home_joint_pos
        mujoco.mj_forward(self.model, self.data)  # 重新计算当前位置对应的派生量，仿真时间不前进
        # 保存起点快照，用于采样目标和计算偏离参考直线的距离。
        self.initial_ee_pos = self.data.body(self.end_effector_id).xpos.copy()  # 将结果保存到 self.initial_ee_pos，供后续代码使用；右侧先复制一份独立数据，避免后续底层数组更新影响旧记录
        self.start_ee_pos = self.initial_ee_pos.copy()  # 将结果保存到 self.start_ee_pos，供后续代码使用；右侧先复制一份独立数据，避免后续底层数组更新影响旧记录

        # 生成目标
        self.goal = self._get_valid_goal()  # 保存本回合目标位置，供观测、显示和奖励共用；右侧先反复采样直到找到满足本例约束的目标点
        if self.visualize:  # 当 self.visualize 为真时执行下一层缩进代码，否则跳过或进入 else
            self._render_scene()  # 在额外显示场景中画出目标小球

        obs = self._get_observation()  # 交给智能体的观测数组，由关节角与目标位置组成；右侧先读取关节角并拼接目标位置，形成十维观测
        self.start_t = time.time()  # 记录本回合开始的现实时间，用于超时判断；右侧先读取现实世界的当前时间戳，单位秒
        return obs, {}  # 结束本次函数调用，将 (obs, {}) 返回给调用者

    # 组装智能体看到的十维数组，统一成 float32。
    def _get_observation(self) -> np.ndarray:  # 定义 _get_observation 函数，输入参数为 self；定义时先保存步骤，调用时才执行函数体
        joint_pos = self.data.qpos[:7].copy().astype(np.float32)  # 当前七个 Panda 关节的角度快照；右侧先转换数组或标量的数值类型
        # ee_pos = self.data.body(self.end_effector_id).xpos.copy().astype(np.float32)
        # ee_quat = self.data.body(self.end_effector_id).xquat.copy().astype(np.float32)
        return np.concatenate([joint_pos, self.goal])  # 结束本次函数调用，将 np.concatenate([joint_pos, self.goal]) 返回给调用者


    # 奖励函数衡量动作效果；当前实际返回总奖励、距离和角度误差三个值，原返回类型注解未对应。
    def _calc_reward(self, ee_pos: np.ndarray, ee_orient: np.ndarray, joint_angles: np.ndarray, action: np.ndarray) -> tuple[np.ndarray, float]:  # 定义 _calc_reward 函数，输入参数为 self, ee_pos, ee_orient, joint_angles, action；定义时先保存步骤，调用时才执行函数体
        dist_to_goal = np.linalg.norm(ee_pos - self.goal)  # 末端到目标的距离，单位米；右侧先计算向量长度；对位置差使用时就是两点间距离

        # 非线性距离奖励（保持不变）
        if dist_to_goal < self.goal_threshold:  # 当 dist_to_goal < self.goal_threshold 为真时执行下一层缩进代码，否则跳过或进入 else
            distance_reward = 100.0  # 根据距离目标的远近给出的奖励；右侧先使用常量 100.0
        elif dist_to_goal < 2*self.goal_threshold:  # 当 dist_to_goal < 2 * self.goal_threshold 为真时执行下一层缩进代码，否则跳过或进入 else
            distance_reward = 50.0  # 根据距离目标的远近给出的奖励；右侧先使用常量 50.0
        elif dist_to_goal < 3*self.goal_threshold:  # 当 dist_to_goal < 3 * self.goal_threshold 为真时执行下一层缩进代码，否则跳过或进入 else
            distance_reward = 10.0  # 根据距离目标的远近给出的奖励；右侧先使用常量 10.0
        else:  # 前面的 if 条件不满足时执行这个分支
            distance_reward = 1.0 / (1.0 + dist_to_goal)  # 根据距离目标的远近给出的奖励；右侧先1.0 与 1.0 + dist_to_goal相除；NumPy 数组通常逐元素运算，@ 表示矩阵乘法

        # 计算起点到目标的向量及相关参数
        start_to_goal = self.goal - self.start_ee_pos  # 从起点指向目标的三维位移向量；右侧先self.goal 与 self.start_ee_pos相减；NumPy 数组通常逐元素运算，@ 表示矩阵乘法
        start_to_goal_norm = np.linalg.norm(start_to_goal)  # 起点到目标的直线距离；右侧先计算向量长度；对位置差使用时就是两点间距离
        linearity_reward = 0.0  # 末端靠近参考直线的奖励；右侧先使用常量 0.0
        deviation_penalty = 0.0  # 末端比历史最小偏离量更远时的惩罚；右侧先使用常量 0.0

        if start_to_goal_norm >= 1e-6:  # 起点和目标不重合时才计算直线相关奖励/惩罚；学习提示：当 start_to_goal_norm >= 1e-06 为真时执行下一层缩进代码，否则跳过或进入 else
            # 计算当前位置到起点的向量
            start_to_current = ee_pos - self.start_ee_pos  # 从起点指向当前末端位置的向量；右侧先ee_pos 与 self.start_ee_pos相减；NumPy 数组通常逐元素运算，@ 表示矩阵乘法
            # 计算当前位置在“起点→目标”直线上的投影比例（限制在0~1，避免超出目标后惩罚）
            # 投影比例用于确定末端在起点到终点线段上的最近点。
            projection_ratio = np.dot(start_to_current, start_to_goal) / (start_to_goal_norm **2)  # 沿起点到目标线段的归一化投影比例；右侧先np.dot(start_to_current, start_to_goal) 与 start_to_goal_norm ** 2相除；NumPy 数组通常逐元素运算，@ 表示矩阵乘法
            # 投影比例用于确定末端在起点到终点线段上的最近点。
            projection_ratio = np.clip(projection_ratio, 0.0, 1.0)  # 沿起点到目标线段的归一化投影比例；右侧先把数值限制在给定上下界之间
            # 计算直线上的投影点，得到当前位置偏离直线的垂直距离
            projected_point = self.start_ee_pos + projection_ratio * start_to_goal  # 当前末端在参考线段上的最近点；右侧先self.start_ee_pos 与 projection_ratio * start_to_goal相加；NumPy 数组通常逐元素运算，@ 表示矩阵乘法
            linearity_error = np.linalg.norm(ee_pos - projected_point)  # 偏离直线的距离；学习提示：当前末端到参考线段的距离，单位米；右侧先计算向量长度；对位置差使用时就是两点间距离

            # 1. 直线接近奖励：离直线越近，奖励越高（非线性递增）
            linearity_reward = 3.0 / (1.0 + linearity_error)  # 系数8.0可根据重要性调整；学习提示：末端靠近参考直线的奖励；右侧先3.0 与 1.0 + linearity_error相除；NumPy 数组通常逐元素运算，@ 表示矩阵乘法

            # 2. 远离趋势惩罚：检测“先靠近后远离”的行为
            # 初始化或更新历史最小偏离距离（跟踪最近点）
            # 原实现只在首次创建时初始化；reset 没有重置它，数值会跨回合保留。
            if not hasattr(self, 'min_linearity_error'):  # 当 not hasattr(self, 'min_linearity_error') 为真时执行下一层缩进代码，否则跳过或进入 else
                self.min_linearity_error = np.inf  # 首次运行初始化；学习提示：保存历史最小路径偏离量；原 reset 未清零，跨回合仍保留；右侧先读取对象属性 np.inf
            if linearity_error < self.min_linearity_error:  # 当 linearity_error < self.min_linearity_error 为真时执行下一层缩进代码，否则跳过或进入 else
                self.min_linearity_error = linearity_error  # 更近时更新最小值，无惩罚；学习提示：保存历史最小路径偏离量；原 reset 未清零，跨回合仍保留；右侧先读取 linearity_error 当前保存的值
            else:  # 前面的 if 条件不满足时执行这个分支
                # 比最近点更远时，惩罚远离的程度（距离差越大，惩罚越重）
                deviation_penalty = 1.0 * (linearity_error - self.min_linearity_error)  # 系数3.0可调整；学习提示：末端比历史最小偏离量更远时的惩罚；右侧先1.0 与 linearity_error - self.min_linearity_error相乘；NumPy 数组通常逐元素运算，@ 表示矩阵乘法

        # 姿态约束：保持末端朝下（保持不变）
        target_orient = np.array([0, 0, -1])  # 期望的向下方向向量 [0,0,-1]；右侧先把列表或已有数据转换成 NumPy 数组，便于进行向量计算
        # 原代码把欧拉角当方向向量做单位化，这不能正确表达工具朝向；零向量还会产生无效值。
        ee_orient_norm = ee_orient / np.linalg.norm(ee_orient)  # 原代码对传入欧拉角做单位化得到的数组，此用法不能正确表示工具朝向；右侧先ee_orient 与 np.linalg.norm(ee_orient)相除；NumPy 数组通常逐元素运算，@ 表示矩阵乘法
        dot_product = np.dot(ee_orient_norm, target_orient)  # 两个数组的点积；只有正确的单位方向向量才能用它推导夹角；右侧先计算点积，本例用来计算投影或夹角相关量
        angle_error = np.arccos(np.clip(dot_product, -1.0, 1.0))  # 原姿态奖励公式计算的角度误差，单位弧度，需结合上方问题理解；右侧先计算反余弦，得到以弧度表示的角度
        orientation_penalty = 0.3 * angle_error  # 按角度误差大小扣除的奖励；右侧先0.3 与 angle_error相乘；NumPy 数组通常逐元素运算，@ 表示矩阵乘法

        # 动作相关惩罚（保持不变）
        # 与上一动作差得越大，平滑惩罚越大；prev_action 在 reset 中也没有清零。
        action_diff = action - self.prev_action  # 本次动作与上次动作的差；右侧先action 与 self.prev_action相减；NumPy 数组通常逐元素运算，@ 表示矩阵乘法
        smooth_penalty = 0.1 * np.linalg.norm(action_diff)  # 动作变化过快时的惩罚；右侧先0.1 与 np.linalg.norm(action_diff)相乘；NumPy 数组通常逐元素运算，@ 表示矩阵乘法
        # 此项虽然被计算，但下面 total_reward 没有使用它。
        action_magnitude_penalty = 0.05 * np.linalg.norm(action)  # 动作幅度惩罚，当前原实现没有计入总奖励；右侧先0.05 与 np.linalg.norm(action)相乘；NumPy 数组通常逐元素运算，@ 表示矩阵乘法

        # 碰撞惩罚（保持不变）
        # ncon 是接触点数量；下面扣除此项，相当于惩罚全部接触，未区分具体碰撞对象。
        contact_reward = 1.0 * self.data.ncon  # 按全部接触点数量计算的扣分值；右侧先1.0 与 self.data.ncon相乘；NumPy 数组通常逐元素运算，@ 表示矩阵乘法

        # 关节角度限制惩罚（保持不变）
        joint_penalty = 0.0  # 关节角超出模型范围时累计的惩罚；右侧先使用常量 0.0
        for i in range(7):  # 依次从 range(7) 取值交给 i，每取一次执行一遍缩进代码
            min_angle, max_angle = self.model.jnt_range[:7][i]  # 将结果保存到 (min_angle, max_angle)，供后续代码使用；右侧先取 self.model.jnt_range[:7] 中下标为 i 的元素；Python 下标从 0 开始
            if joint_angles[i] < min_angle:  # 当 joint_angles[i] < min_angle 为真时执行下一层缩进代码，否则跳过或进入 else
                joint_penalty += 0.5 * (min_angle - joint_angles[i])  # 把 joint_penalty 原来的值增加 0.5 * (min_angle - joint_angles[i]) 并写回；关节角超出模型范围时累计的惩罚
            elif joint_angles[i] > max_angle:  # 当 joint_angles[i] > max_angle 为真时执行下一层缩进代码，否则跳过或进入 else
                joint_penalty += 0.5 * (joint_angles[i] - max_angle)  # 把 joint_penalty 原来的值增加 0.5 * (joint_angles[i] - max_angle) 并写回；关节角超出模型范围时累计的惩罚

        # 时间惩罚（保持不变）
        # 此项虽然被计算，但下面 total_reward 没有使用它。
        time_penalty = 0.01  # 计算了但没有计入总奖励的常数时间惩罚；右侧先使用常量 0.01

        # 总奖励：整合新的直线奖励和远离惩罚
        total_reward = (distance_reward  # 多个奖励和惩罚相加后的单步总奖励；右侧先distance_reward + linearity_reward - contact_reward - smooth_penalty - orientation_penalty - joint_penalty 与 deviation_penalty相减；NumPy 数组通常逐元素运算，@ 表示矩阵乘法
                    + linearity_reward  # 新增：靠近直线的奖励；学习提示：继续组合总奖励，正号加入奖励，负号扣除惩罚
                    - contact_reward  # 继续组合总奖励，正号加入奖励，负号扣除惩罚
                    - smooth_penalty  # 继续组合总奖励，正号加入奖励，负号扣除惩罚
                    - orientation_penalty  # 继续组合总奖励，正号加入奖励，负号扣除惩罚
                    - joint_penalty  # 继续组合总奖励，正号加入奖励，负号扣除惩罚
                    - deviation_penalty)  # 新增：先近后远的惩罚；学习提示：继续组合总奖励，正号加入奖励，负号扣除惩罚

        # 更新上一步动作
        self.prev_action = action.copy()  # 保存上一次动作，用于下一步计算动作变化；右侧先复制一份独立数据，避免后续底层数组更新影响旧记录

        return total_reward, dist_to_goal, angle_error  # 结束本次函数调用，将 (total_reward, dist_to_goal, angle_error) 返回给调用者

    # 每步返回 (观测, 奖励, terminated, truncated, info)，由训练框架重复调用。
    def step(self, action: np.ndarray) -> tuple[np.ndarray, np.float32, bool, bool, dict]:  # 定义 step 函数，输入参数为 self, action；定义时先保存步骤，调用时才执行函数体
        # 动作缩放
        joint_ranges = self.model.jnt_range[:7]  # 模型中前七个关节的下限和上限；右侧先取 self.model.jnt_range 的切片 [:7]；起始下标包含、结束下标不包含，省略端点表示一直取到边界
        scaled_action = np.zeros(7, dtype=np.float32)  # 把 [-1,1] 的网络动作映射成关节目标角后的数组；右侧先创建所有元素都为 0 的数组
        for i in range(7):  # 依次从 range(7) 取值交给 i，每取一次执行一遍缩进代码
            # 线性映射：-1 对应关节下限，+1 对应上限，0 对应范围中点。
            scaled_action[i] = joint_ranges[i][0] + (action[i] + 1) * 0.5 * (joint_ranges[i][1] - joint_ranges[i][0])  # 将结果保存到 scaled_action[i]，供后续代码使用；右侧先joint_ranges[i][0] 与 (action[i] + 1) * 0.5 * (joint_ranges[i][1] - joint_ranges[i][0])相加；NumPy 数组通常逐元素运算，@ 表示矩阵乘法

        # 执行动作
        # 这里将七个动作作为执行器位置目标，含义需要与 Panda XML 中的执行器定义核对。
        self.data.ctrl[:7] = scaled_action  # 写入 Panda 前七个执行器的目标关节位置；右侧先读取 scaled_action 当前保存的值
        # 每次智能体动作只推进一个物理时间步，仿真步长来自 XML。
        mujoco.mj_step(self.model, self.data)  # 根据当前控制输入计算受力并推进一个物理时间步

        # 计算奖励与状态
        ee_pos = self.data.body(self.end_effector_id).xpos.copy()  # 末端位置 [x, y, z]，单位米；右侧先复制一份独立数据，避免后续底层数组更新影响旧记录
        ee_quat = self.data.body(self.end_effector_id).xquat.copy()  # MuJoCo 的末端四元数，排列是 [w,x,y,z]；右侧先复制一份独立数据，避免后续底层数组更新影响旧记录
        # 原代码问题：MuJoCo 四元数是 wxyz，SciPy 此调用默认 xyzw，直接传入会解读错误。
        rot = R.from_quat(ee_quat)  # 旋转表示；椭圆生成函数中是旋转矩阵，强化学习 step 中是 SciPy Rotation 对象；右侧先将四元数转换为旋转对象；此调用默认 xyzw，原代码与 MuJoCo wxyz 排列不一致
        # 得到的是三个欧拉角；后面的奖励函数却将其视为朝向向量。
        ee_quat_euler_rad = rot.as_euler('xyz')  # 由旋转对象转换出的三个欧拉角，单位弧度；右侧先把旋转转换成指定轴顺序的欧拉角，默认单位弧度
        reward, dist_to_goal,_ = self._calc_reward(ee_pos, ee_quat_euler_rad, self.data.qpos[:7], action)  # 将结果保存到 (reward, dist_to_goal, _)，供后续代码使用；右侧先按距离、轨迹、姿态和动作变化计算奖励，返回奖励及误差
        terminated = False  # 这一回合是否由当前任务逻辑判定结束；右侧先使用常量 False
        # 当前变量之后没有根据接触更新，因此 info 中 collision 始终为 False。
        collision = False  # 原实现固定为 False 的碰撞标志，并未依据接触更新；右侧先使用常量 False

        # 目标达成
        if dist_to_goal < self.goal_threshold:  # 当 dist_to_goal < self.goal_threshold 为真时执行下一层缩进代码，否则跳过或进入 else
            terminated = True  # 这一回合是否由当前任务逻辑判定结束；右侧先使用常量 True
        # print(f"[奖励] 距离目标: {dist_to_goal:.3f}, 奖励: {reward:.3f}")

        if not terminated:  # 当 not terminated 为真时执行下一层缩进代码，否则跳过或进入 else
            # 按墙上实际时间判超时，训练速度和是否显示窗口都会影响每回合步数。
            if time.time() - self.start_t > 20.0:  # 当 time.time() - self.start_t > 20.0 为真时执行下一层缩进代码，否则跳过或进入 else
                reward -= 10.0  # 把 reward 原来的值减去 10.0 并写回；将结果保存到 reward，供后续代码使用
                print(f"[超时] 时间过长，奖励减半")  # 把信息输出到终端，用于观察程序执行情况
                terminated = True  # 这一回合是否由当前任务逻辑判定结束；右侧先使用常量 True

        if self.visualize and self.handle is not None:  # 当 self.visualize and self.handle is not None 为真时执行下一层缩进代码，否则跳过或进入 else
            self.handle.sync()  # 同步仿真状态、窗口画面和交互操作，本调用本身不代替物理步进
            time.sleep(0.01)  # 让当前线程等待指定秒数，降低循环占用；不会主动推进仿真时间

        obs = self._get_observation()  # 交给智能体的观测数组，由关节角与目标位置组成；右侧先读取关节角并拼接目标位置，形成十维观测
        info = {  # 额外统计字典，包含成功状态、距离和碰撞标志；右侧先建立字典，用键名保存和查找对应的值
            'is_success': terminated and (dist_to_goal < self.goal_threshold),  # 字典的一项，冒号左边是键名，右边是这个键对应的值
            'distance_to_goal': dist_to_goal,  # 字典的一项，冒号左边是键名，右边是这个键对应的值
            'collision': collision  # 字典的一项，冒号左边是键名，右边是这个键对应的值
        }  # 结束上方跨行书写的参数、列表或字典，继续执行这一语句

        # 第四项固定 False，超时也通过 terminated 结束，未单独使用 truncated 表达时间限制。
        return obs, reward.astype(np.float32), terminated, False, info  # 结束本次函数调用，将 (obs, reward.astype(np.float32), terminated, False, info) 返回给调用者

    def seed(self, seed: Optional[int] = None) -> list[Optional[int]]:  # 定义 seed 函数，输入参数为 self, seed；定义时先保存步骤，调用时才执行函数体
        self.np_random = np.random.default_rng(seed)  # 将结果保存到 self.np_random，供后续代码使用；右侧先建立随机数生成器；同一种子可用于复现实验
        return [seed]  # 结束本次函数调用，将 [seed] 返回给调用者

    def close(self) -> None:  # 定义 close 函数，输入参数为 self；定义时先保存步骤，调用时才执行函数体
        if self.visualize and self.handle is not None:  # 当 self.visualize and self.handle is not None 为真时执行下一层缩进代码，否则跳过或进入 else
            self.handle.close()  # 关闭窗口或环境并释放它管理的资源
            self.handle = None  # 保存三维窗口句柄；None 表示尚未创建或已经关闭；右侧先使用常量 None
        print("环境已关闭，资源释放完成")  # 把信息输出到终端，用于观察程序执行情况

# 返回一个环境工厂，供子进程各自创建独立环境。
def make_env(visualize: bool):  # 定义 make_env 函数，输入参数为 visualize；定义时先保存步骤，调用时才执行函数体
    def _init():  # 定义 _init 函数，没有必填输入参数；定义时先保存步骤，调用时才执行函数体
        return PandaObstacleEnv(visualize=visualize)  # 结束本次函数调用，将 PandaObstacleEnv(visualize=visualize) 返回给调用者
    return _init  # 结束本次函数调用，将 _init 返回给调用者
# 训练入口：并行采样、更新策略网络并保存权重，执行时间由步数和机器性能决定。
def train_ppo(  # 定义 train_ppo 函数，输入参数为 n_envs, total_timesteps, model_save_path, visualize, resume_from；定义时先保存步骤，调用时才执行函数体
    n_envs= 24,  # 同时创建的环境数量；会影响采样速度和 CPU/内存需求
    total_timesteps = 40_000_000,  # 本次训练的新增步数；学习提示：要求采集的总环境步数，向量采样时实际总量可能略超出
    model_save_path = "panda_ppo_reach_target",  # 训练完成后保存权重的位置
    visualize= False,  # 是否创建三维窗口
    resume_from: Optional[str] = None  # Optional[str] 表示字符串或 None；默认 None 表示从头训练
) -> None:  # 结束上方跨行书写的参数、列表或字典，继续执行这一语句
    # 尝试限制每个进程的计算线程数，避免多个环境抢占过多 CPU 线程。
    os.environ["OMP_NUM_THREADS"] = "1"  # 将结果保存到 os.environ['OMP_NUM_THREADS']，供后续代码使用；右侧先使用常量 '1'
    os.environ["MKL_NUM_THREADS"] = "1"  # 将结果保存到 os.environ['MKL_NUM_THREADS']，供后续代码使用；右侧先使用常量 '1'

    # SubprocVecEnv 将多个环境放到独立进程，训练算法汇总它们的采样结果。
    env = make_vec_env(  # 强化学习环境对象，训练时也可能是多个环境的包装器；右侧先批量创建环境，再包装成算法可以使用的并行环境接口
        env_id=make_env(visualize),  # 创建单个环境的函数
        n_envs=n_envs,  # 同时创建的环境数量；会影响采样速度和 CPU/内存需求
        seed=42,  # 随机种子，帮助控制随机过程以便复现实验
        vec_env_cls=SubprocVecEnv  # 选择多进程环境包装器
    )  # 结束上方跨行书写的参数、列表或字典，继续执行这一语句

    if resume_from is not None:  # 当 resume_from is not None 为真时执行下一层缩进代码，否则跳过或进入 else
        model = PPO.load(resume_from, env=env)  # 加载时需传入当前环境；学习提示：PPO 算法与策略对象，负责选动作、训练更新和读写权重；右侧先从权重文件加载已经训练好的策略
    else:  # 前面的 if 条件不满足时执行这个分支
        # pi 是动作策略网络，vf 是价值网络，隐藏层大小为 128、64。
        POLICY_KWARGS = dict(  # 传给策略网络的结构配置字典；右侧先建立键值配置字典
            activation_fn=nn.ReLU,  # 神经网络采用的非线性激活函数
            net_arch=[dict(pi=[128, 64], vf=[128, 64])]  # 策略网络 pi 与价值网络 vf 的隐藏层结构
        )  # 结束上方跨行书写的参数、列表或字典，继续执行这一语句
        model = PPO(  # PPO 算法与策略对象，负责选动作、训练更新和读写权重；右侧先创建 PPO 算法对象并设置训练超参数
            policy="MlpPolicy",  # 使用多层全连接网络策略
            env=env,  # 将当前强化学习环境交给算法
            policy_kwargs=POLICY_KWARGS,  # 传入网络结构配置
            verbose=1,  # 日志详细程度，1 表示显示常用训练信息
            # 每轮更新前，每个环境采集 2048 步；总采样量还要乘环境数。
            n_steps=2048,  # 每次更新前每个环境采样的步数
            # 每次小批量梯度更新使用的样本数量。
            batch_size=2048,  # 每个梯度更新批次的样本数
            # 每轮采集的数据重复训练十遍。
            n_epochs=10,  # 同一批采样数据重复用于优化的遍数
            # 折扣因子控制未来奖励对当前价值的影响。
            gamma=0.99,  # 未来奖励折扣系数，越接近 1 越重视长期反馈
            learning_rate=2e-4,  # 梯度更新的学习率，2e-4 等于 0.0002
            # 有可用 CUDA 时选择 GPU，否则用 CPU；物理仿真仍由这里的常规 MuJoCo 运行。
            device="cuda" if torch.cuda.is_available() else "cpu",  # 有可用 CUDA 时用 GPU 计算网络，否则用 CPU
            tensorboard_log="./tensorboard/panda_reach_target/"  # 训练日志保存目录，供 TensorBoard 查看
        )  # 结束上方跨行书写的参数、列表或字典，继续执行这一语句

    print(f"并行环境数: {n_envs}, 本次训练新增步数: {total_timesteps}")  # 把信息输出到终端，用于观察程序执行情况
    # 开始采样与优化；progress_bar 和 TensorBoard 功能可能还要求额外依赖。
    model.learn(  # 开始采集环境样本并更新 PPO 网络参数
        total_timesteps=total_timesteps,  # 要求采集的总环境步数，向量采样时实际总量可能略超出
        progress_bar=True  # 是否显示训练进度条，启用时可能需要相关可选依赖
    )  # 结束上方跨行书写的参数、列表或字典，继续执行这一语句

    # 保存策略和算法参数，供 PPO.load 恢复或测试。
    model.save(model_save_path)  # 把训练算法及策略参数写入文件
    env.close()  # 关闭窗口或环境并释放它管理的资源
    print(f"模型已保存至: {model_save_path}")  # 把信息输出到终端，用于观察程序执行情况


# 加载已有策略做评估，统计到达目标的回合比例，不执行训练更新。
def test_ppo(  # 定义 test_ppo 函数，输入参数为 model_path, total_episodes；定义时先保存步骤，调用时才执行函数体
    model_path: str = "panda_ppo_reach_target",
    total_episodes: int = 5,  # 测试回合数默认是 5，int 表示预期传入整数；末尾入口实际传入 15
) -> None:  # 结束上方跨行书写的参数、列表或字典，继续执行这一语句
    env = PandaObstacleEnv(visualize=True)  # 强化学习环境对象，训练时也可能是多个环境的包装器；右侧先调用 PandaObstacleEnv，将括号中的参数交给它执行并取得结果
    model = PPO.load(model_path, env=env)  # PPO 算法与策略对象，负责选动作、训练更新和读写权重；右侧先从权重文件加载已经训练好的策略

    record_gif = False  # 是否准备记录动图的开关，原代码没有实现完整录制流程；右侧先使用常量 False
    frames = [] if record_gif else None  # 预留的图像帧列表；右侧先按 if 后面的条件选择两个值中的一个
    render_scene = None  # 预留的渲染场景变量，当前测试流程没有使用；右侧先使用常量 None
    render_context = None  # 预留的渲染上下文变量，当前测试流程没有使用；右侧先使用常量 None
    pixel_buffer = None  # 预留的像素缓冲区变量，当前测试流程没有使用；右侧先使用常量 None
    viewport = None  # 预留的视口变量，当前测试流程没有使用；右侧先使用常量 None

    success_count = 0  # 到目前为止成功到达目标的回合数；右侧先使用常量 0
    print(f"测试轮数: {total_episodes}")  # 把信息输出到终端，用于观察程序执行情况

    for ep in range(total_episodes):  # 依次从 range(total_episodes) 取值交给 ep，每取一次执行一遍缩进代码
        obs, _ = env.reset()  # 将结果保存到 (obs, _)，供后续代码使用；右侧先开始新回合，重置物理状态并生成新目标
        done = False  # 当前回合是否结束；右侧先使用常量 False
        episode_reward = 0.0  # 当前回合所有单步奖励的累计值；右侧先使用常量 0.0

        while not done:  # 只要 not done 为真就重复执行下方缩进代码；每轮重新检查条件
            # deterministic=True 使用策略的确定性动作，便于测试。
            action, _states = model.predict(obs, deterministic=True)  # 将结果保存到 (action, _states)，供后续代码使用；右侧先让策略根据观测计算动作，deterministic=True 使用确定性动作
            obs, reward, terminated, truncated, info = env.step(action)  # 将结果保存到 (obs, reward, terminated, truncated, info)，供后续代码使用；右侧先在环境中执行动作，返回观测、奖励、结束标记和统计字典
            episode_reward += reward  # 把 episode_reward 原来的值增加 reward 并写回；当前回合所有单步奖励的累计值
            # 任意结束标记为 True 时结束本轮，再由外层循环 reset 开始下一轮。
            done = terminated or truncated  # 当前回合是否结束；右侧先计算表达式 terminated or truncated

        if info['is_success']:  # 当 info['is_success'] 为真时执行下一层缩进代码，否则跳过或进入 else
            success_count += 1  # 把 success_count 原来的值增加 1 并写回；到目前为止成功到达目标的回合数
        print(f"轮次 {ep+1:2d} | 总奖励: {episode_reward:6.2f} | 结果: {'成功' if info['is_success'] else '碰撞/失败'}")  # 把信息输出到终端，用于观察程序执行情况

    success_rate = (success_count / total_episodes) * 100  # 成功回合数除以总回合数得到的百分比；右侧先success_count / total_episodes 与 100相乘；NumPy 数组通常逐元素运算，@ 表示矩阵乘法
    print(f"总成功率: {success_rate:.1f}%")  # 把信息输出到终端，用于观察程序执行情况

    env.close()  # 关闭窗口或环境并释放它管理的资源


if __name__ == "__main__":  # 只有直接运行这个文件时才执行下面入口；import 本文件时跳过入口
    delete_flag_file()  # 调用 delete_flag_file，将括号中的参数交给它执行并取得结果
    # 默认走测试分支；改成 True 才会启动训练。
    TRAIN_MODE = False  # 设为True开启训练模式；学习提示：是否进入训练分支；False 表示加载模型做测试；右侧先使用常量 False
    # 原路径包含 mujoco-learning-main 前缀；需与当前仓库实际权重位置核对，否则加载失败。
    MODEL_PATH = "./mujoco-learning-main/assets/model/rl_reach_target_checkpoint/panda_ppo_reach_target_v2"  # 模型权重读取或写入的基础路径，需核对其中旧目录前缀；右侧先使用常量 './mujoco-learning-main/assets/model/rl_reach_target_checkpoint/panda_ppo_reach_target_v2'
    # 此变量当前没有传给训练函数，下面 resume_from=None 表示没有启用继续训练。
    RESUME_MODEL_PATH = "./mujoco-learning-main/assets/model/rl_reach_target_checkpoint/panda_ppo_reach_target_v3"  # 预留的继续训练权重路径，当前入口没有实际使用它；右侧先使用常量 './mujoco-learning-main/assets/model/rl_reach_target_checkpoint/panda_ppo_reach_target_v3'
    if TRAIN_MODE:  # 当 TRAIN_MODE 为真时执行下一层缩进代码，否则跳过或进入 else
        train_ppo(  # 调用 train_ppo，将括号中的参数交给它执行并取得结果
            n_envs=16,  # 同时创建的环境数量；会影响采样速度和 CPU/内存需求
            total_timesteps=50_000_000,  # 要求采集的总环境步数，向量采样时实际总量可能略超出
            model_save_path=MODEL_PATH,  # 训练完成后保存权重的位置
            visualize=False,  # 是否创建三维窗口
            resume_from=None  # 从哪个权重继续训练，None 表示重新训练
        )  # 结束上方跨行书写的参数、列表或字典，继续执行这一语句
    else:  # 前面的 if 条件不满足时执行这个分支
        test_ppo(  # 调用 test_ppo，将括号中的参数交给它执行并取得结果
            model_path=MODEL_PATH,  # 测试时加载的权重文件路径
            total_episodes=15,  # 测试总回合数
        )  # 结束上方跨行书写的参数、列表或字典，继续执行这一语句