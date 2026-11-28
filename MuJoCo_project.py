# 从零开始读这份代码
# 1. Python 通常从上往下执行。import 先载入工具，def/class 先登记函数和类。
# 2. 遇到文件末尾入口才调用 ur5e()，跳进函数体，完成后再返回调用处。
# 3. 变量名相当于给数据贴名字。a = b 是先算右边，再把结果存进左边。
# 4. 小括号 () 通常是调用函数或传参数，方括号 [] 用来建列表或取数据。
# 5. 点号表示从对象取属性或方法，例如 data.qpos 是 data 中的位置数组。
# 6. Python 用缩进表达归属。while 下面多缩进的行会重复，退回原缩进就离开循环。
# 7. 三维位置是 [x,y,z]；姿态描述朝向，常用欧拉角、旋转矩阵、四元数表达。
# 8. 机械臂关节角通常用弧度。角度 = 弧度 × 180 / π，π rad 等于 180 度。
#
# 当前 ur5e() 的完整数据流
# XML -> model（结构）-> data（状态）-> qpos（实际初始角度）。
# ctrl（目标角度）-> mj_step（根据执行器与物理模型计算运动）-> 新的 qpos。
# viewer.sync（把新状态显示出来）-> 等待 -> 下一轮；关闭窗口后循环结束。
# 本例初始第一关节是 0，目标第一关节是 -1.57，因此启动后会看到它向目标旋转。
#
# 再学逆运动学 point()
# 用户给末端目标位置和朝向 -> IKPy 用 URDF 求关节角 -> ctrl 接收目标 -> MuJoCo 模拟运动。
# 求出一组角度并不保证目标可达、避碰或误差足够小，实际效果要通过仿真状态检查。
#
# 再学轨迹控制
# JointSpaceTrajectory 在关节角之间插值；末端轨迹可能是曲线。
# CartesianTrajectory 先在末端坐标里插值，再对每个末端目标求逆解。
# generate_ellipse_points 用三角函数生成椭圆点，MoveEllipse 逐点跟踪。
# 计划轨迹是希望走的路线，site_xpos 记录的实际轨迹才是仿真真正走出的路线。
#
# 中文学习导读
# 从本仓库根目录运行 python MuJoCo_project.py，相对路径 model/... 才能找到模型。
# 推荐阅读顺序：文件末尾入口 -> ur5e -> ur5e_vision -> point -> 轨迹类与控制函数。
# 本文件末尾只启用了 ur5e()；学习其他演示时，可以选择一个调用取消注释。
# MjModel 保存模型结构和参数，MjData 保存当前状态及计算结果。
# qpos 是广义位置，本 UR5e 模型前六项为六个关节的角度，单位为弧度。
# ctrl 是执行器输入，具体物理意义由 XML 决定；本 UR5e 示例用它表达目标关节位置。
# site 是附着于刚体的参考坐标系，可用来记录工具端位置和姿态。
# mj_step 推进一个物理时间步；viewer.sync 同步窗口与仿真数据。
# 修改注释后可用 git diff 查看学习笔记相对于原始代码的变化。

# mujoco 负责物理仿真，mujoco.viewer 提供交互式三维窗口。
import mujoco  # 导入 物理仿真库
# mujoco 负责物理仿真，mujoco.viewer 提供交互式三维窗口。
import mujoco.viewer  # 导入 MuJoCo 三维交互窗口
import time  # 导入 计时和等待工具
# IKPy 从 URDF 建立运动链，用逆运动学求解目标位姿对应的关节角。
import ikpy.chain  # 导入 逆运动学运动链工具
# transforms3d 将欧拉角转换为旋转矩阵；默认欧拉角轴约定需与模型保持一致。
import transforms3d as tf  # 导入 欧拉角等三维变换工具，在代码里简称 tf
# Matplotlib 用于单独绘制三维轨迹图。
import matplotlib.pyplot as plt  # 导入 绘图工具，在代码里简称 plt
# NumPy 提供向量、数组切片、插值、叉乘和距离计算。
import numpy as np  # 导入 数组和向量运算工具，在代码里简称 np
# Rotation 表达三维姿态，Slerp 在两个旋转之间做球面线性插值。
from scipy.spatial.transform import Rotation as R, Slerp  # 从 scipy.spatial.transform 导入 Rotation（简称 R）, Slerp，后续可以直接用这些名称

# 小车
# 小车示例。加载车模型并自行推进物理循环；控制通道含义需要对照 car.xml 的 actuator。
def car():  # 定义 car 函数，没有必填输入参数；定义时先保存步骤，调用时才执行函数体
    # 编译 XML 模型及其引用的资源；路径相对于启动程序时的工作目录。
    model = mujoco.MjModel.from_xml_path('./model/car.xml')  # MuJoCo 模型对象，保存当前场景的结构、质量、关节和执行器参数；右侧先读取 XML 并编译模型，包含它引用的机械臂网格与其他文件
    # 分配状态数据。新建时采用模型默认状态，之后再写入本例的初始关节角。
    data = mujoco.MjData(model)  # 仿真状态对象，保存当前关节位置、速度、控制输入和计算结果；右侧先为模型新建一份可变化的仿真状态

    # data.ctrl[0] = 0.0
    # data.ctrl[1] = 0.001
    # passive 模式由本脚本负责推进仿真；with 在离开时自动清理窗口资源。
    with mujoco.viewer.launch_passive(model,data) as viewer:  # 进入资源管理块，打开由本脚本负责推进物理的交互窗口，并取名 viewer；退出缩进块时自动清理
        # 主仿真循环
        # 只要窗口还开着就循环；关闭窗口会使循环条件变为 False。
        while viewer.is_running():  # 只要 viewer.is_running() 为真就重复执行下方缩进代码；每轮重新检查条件
            mujoco.mj_step(model, data)  # 根据当前控制输入计算受力并推进一个物理时间步
            viewer.sync()  # 同步仿真状态、窗口画面和交互操作，本调用本身不代替物理步进

#机械臂测试
# 最基础的机械臂示例。设置初始角度和固定目标角度，观察执行器驱动关节运动。
def ur5e():  # 定义 ur5e 函数，没有必填输入参数；定义时先保存步骤，调用时才执行函数体
    # 编译 XML 模型及其引用的资源；路径相对于启动程序时的工作目录。
    model = mujoco.MjModel.from_xml_path('model/universal_robots_ur5e/scene.xml')  # MuJoCo 模型对象，保存当前场景的结构、质量、关节和执行器参数；右侧先读取 XML 并编译模型，包含它引用的机械臂网格与其他文件
    # 分配状态数据。新建时采用模型默认状态，之后再写入本例的初始关节角。
    data = mujoco.MjData(model)  # 仿真状态对象，保存当前关节位置、速度、控制输入和计算结果；右侧先为模型新建一份可变化的仿真状态

    # 列表顺序必须与 XML 中的关节顺序一致；约 1.57 rad 等于 90 度。
    start_joints = np.array([0, 0, 2.65, -1.3, 1.55, 0])  # 起始关节角数组；UR5e 的六个活动关节角用弧度表示，IK 完整链还包含固定项；右侧先把列表或已有数据转换成 NumPy 数组，便于进行向量计算；负数表示沿模型规定的关节正方向反向旋转
    # [:6] 选取索引 0 到 5。这里直接设置实际初始状态，不需要等待电机运动。
    data.qpos[:6] = start_joints  # 直接写入前六个关节的实际角度，用来摆放初始姿态；右侧先读取 start_joints 当前保存的值
    # 写入六个执行器的控制目标；后续 mj_step 才会计算受力和实际运动。
    data.ctrl[:6] = [-1.57, -1.34, 2.65, -1.3, 1.55, 0]  # 写入前六个执行器的目标角度，电机会在物理步进时跟踪；右侧先用方括号建立列表，按书写顺序保存 6 个元素

    # passive 模式由本脚本负责推进仿真；with 在离开时自动清理窗口资源。
    with mujoco.viewer.launch_passive(model, data) as viewer:  # 进入资源管理块，打开由本脚本负责推进物理的交互窗口，并取名 viewer；退出缩进块时自动清理
        # 只要窗口还开着就循环；关闭窗口会使循环条件变为 False。
        while viewer.is_running():  # 只要 viewer.is_running() 为真就重复执行下方缩进代码；每轮重新检查条件
            mujoco.mj_step(model, data)  # 根据当前控制输入计算受力并推进一个物理时间步
            viewer.sync()  # 同步仿真状态、窗口画面和交互操作，本调用本身不代替物理步进
            # 等待约 2 毫秒以限制循环速度；真实循环耗时还包括计算和渲染。
            time.sleep(0.002)  # 让当前线程等待指定秒数，降低循环占用；不会主动推进仿真时间

# 在基础运动上记录实际末端轨迹，同时用窗口红点和 Matplotlib 曲线显示。
def ur5e_vision():  # 定义 ur5e_vision 函数，没有必填输入参数；定义时先保存步骤，调用时才执行函数体
    # 编译 XML 模型及其引用的资源；路径相对于启动程序时的工作目录。
    model = mujoco.MjModel.from_xml_path('model/universal_robots_ur5e/scene.xml')  # MuJoCo 模型对象，保存当前场景的结构、质量、关节和执行器参数；右侧先读取 XML 并编译模型，包含它引用的机械臂网格与其他文件
    # 分配状态数据。新建时采用模型默认状态，之后再写入本例的初始关节角。
    data = mujoco.MjData(model)  # 仿真状态对象，保存当前关节位置、速度、控制输入和计算结果；右侧先为模型新建一份可变化的仿真状态

    # 列表顺序必须与 XML 中的关节顺序一致；约 1.57 rad 等于 90 度。
    start_joints = np.array([0, 0, 2.65, -1.3, 1.55, 0])  # 起始关节角数组；UR5e 的六个活动关节角用弧度表示，IK 完整链还包含固定项；右侧先把列表或已有数据转换成 NumPy 数组，便于进行向量计算；负数表示沿模型规定的关节正方向反向旋转
    # [:6] 选取索引 0 到 5。这里直接设置实际初始状态，不需要等待电机运动。
    data.qpos[:6] = start_joints  # 直接写入前六个关节的实际角度，用来摆放初始姿态；右侧先读取 start_joints 当前保存的值
    # 写入六个执行器的控制目标；后续 mj_step 才会计算受力和实际运动。
    data.ctrl[:6] = [-1.57, -1.34, 2.65, -1.3, 1.55, 0]  # 写入前六个执行器的目标角度，电机会在物理步进时跟踪；右侧先用方括号建立列表，按书写顺序保存 6 个元素

    # ---------- 末端轨迹记录 ----------
    # 通过名称找到末端参考点编号；site_xpos 中同一编号的行存储其世界坐标。
    site_id = model.site("attachment_site").id  # 获取末端 site 的 ID；学习提示：末端参考点 attachment_site 在 MuJoCo 模型中的整数编号；右侧先读取对象属性 model.site('attachment_site').id
    history_positions = []  # 存储历史位置；学习提示：按时间顺序存储末端实际位置的 Python 列表；右侧先用方括号建立列表，按书写顺序保存 0 个元素

    # ---------- matplotlib 实时绘图准备 ----------
    plt.ion()  # 交互模式；学习提示：启用交互绘图，允许程序运行时更新图窗
    fig = plt.figure()  # Matplotlib 绘图窗口对象；右侧先新建一个绘图窗口
    ax = fig.add_subplot(111, projection='3d')  # 图中的三维坐标轴对象；右侧先建立坐标轴，111 表示一行一列的第一个图，projection='3d' 表示三维
    ax.set_xlabel('X (m)')  # 设置 X 轴显示的文字标签
    ax.set_ylabel('Y (m)')  # 设置 Y 轴显示的文字标签
    ax.set_zlabel('Z (m)')  # 设置 Z 轴显示的文字标签
    ax.set_title('UR5e End‑Effector Trajectory (real‑time)')  # 设置图表标题
    line, = ax.plot([], [], [], 'b-', linewidth=1)  # 空曲线，后续更新；学习提示：将结果保存到 (line,)，供后续代码使用；右侧先按照给出的坐标绘制曲线，返回曲线对象列表；左边的逗号把单元素列表解包，只取其中一条曲线对象
    plt.show(block=False)  # 显示图窗，block=False 表示调用后继续执行程序

    # passive 模式由本脚本负责推进仿真；with 在离开时自动清理窗口资源。
    with mujoco.viewer.launch_passive(model, data) as viewer:  # 进入资源管理块，打开由本脚本负责推进物理的交互窗口，并取名 viewer；退出缩进块时自动清理
        # 初始化用户几何体计数器（清空原有内容）
        # user_scn 是额外绘图场景；ngeom 表示当前启用的显示几何体数量。
        viewer.user_scn.ngeom = 0  # 设置当前显示用几何体数量；它管理的是额外绘图内容；右侧先使用常量 0
        step_count = 0  # 物理循环计数器，用来控制隔多少步画一个轨迹点；右侧先使用常量 0
        max_spheres = 5000  # 球体数量上限，防止无限增长；学习提示：代码自设的轨迹小球数量上限，还应与场景实际容量比较；右侧先使用常量 5000

        # 只要窗口还开着就循环；关闭窗口会使循环条件变为 False。
        while viewer.is_running():  # 只要 viewer.is_running() 为真就重复执行下方缩进代码；每轮重新检查条件
            # 执行仿真步
            mujoco.mj_step(model, data)  # 根据当前控制输入计算受力并推进一个物理时间步
            viewer.sync()  # 同步仿真状态、窗口画面和交互操作，本调用本身不代替物理步进
            # 等待约 2 毫秒以限制循环速度；真实循环耗时还包括计算和渲染。
            time.sleep(0.002)  # 让当前线程等待指定秒数，降低循环占用；不会主动推进仿真时间

            # 获取当前末端位置
            # copy() 保存独立快照，避免后续仿真更新底层数据时影响已记录的点。
            current_pos = data.site_xpos[site_id].copy()  # 当前末端在世界坐标系中的三维位置快照；右侧先复制一份独立数据，避免后续底层数组更新影响旧记录
            # 追加一个实际末端位置。这个列表会随运行时间增长，长时间运行要关注内存。
            history_positions.append(current_pos)  # 把一个新元素追加到列表末尾

            # ---------- 向 MuJoCo viewer 中添加轨迹球（每 10 步添加一个）----------
            step_count += 1  # 把 step_count 原来的值增加 1 并写回；物理循环计数器，用来控制隔多少步画一个轨迹点
            # 定期采样并检查自设上限；该上限还应小于 viewer.user_scn.maxgeom 的实际容量。
            if step_count % 10 == 0 and viewer.user_scn.ngeom < max_spheres:  # 当 step_count % 10 == 0 and viewer.user_scn.ngeom < max_spheres 为真时执行下一层缩进代码，否则跳过或进入 else
                # 添加显示用几何体，不会参与碰撞或对机械臂施力。
                mujoco.mjv_initGeom(  # 设置一个仅供显示的几何体，例如红色轨迹小球
                    viewer.user_scn.geoms[viewer.user_scn.ngeom],  # 接上方语句：设置一个仅供显示的几何体，例如红色轨迹小球
                    type=mujoco.mjtGeom.mjGEOM_SPHERE,  # 设置显示几何体的形状，这里通常是球体
                    size=[0.003, 0, 0],  # 小球半径 3 mm；学习提示：几何尺寸，单位米；球体只使用第一项作为半径
                    pos=np.array(current_pos, dtype=np.float64),  # 显示物体的三维位置；转换为 float64 以匹配接口要求
                    mat=np.eye(3).flatten(),  # 几何体朝向，3×3 单位矩阵展平成九个数；球的外观不受朝向影响
                    rgba=np.array([1.0, 0.0, 0.0, 1.0])  # 红色；学习提示：颜色与透明度，依次为红、绿、蓝、透明度，每项通常在 0 到 1 之间
                )  # 结束上方跨行书写的参数、列表或字典，继续执行这一语句
                viewer.user_scn.ngeom += 1  # 把 viewer.user_scn.ngeom 原来的值增加 1 并写回；设置当前显示用几何体数量；它管理的是额外绘图内容

            # ---------- 更新 matplotlib 3D 图 ----------
            if len(history_positions) > 1:  # 当 len(history_positions) > 1 为真时执行下一层缩进代码，否则跳过或进入 else
                arr = np.array(history_positions)  # 把历史位置组成的二维数组，每行一个时刻、三列分别是 X/Y/Z；右侧先把列表或已有数据转换成 NumPy 数组，便于进行向量计算
                line.set_data(arr[:, 0], arr[:, 1])  # X, Y；学习提示：更新已有曲线的 X 和 Y 坐标
                line.set_3d_properties(arr[:, 2])  # Z；学习提示：更新已有三维曲线的 Z 坐标
                # 动态调整坐标轴范围（可选）
                ax.relim()  # 重新计算绘图数据范围，具体三维显示范围需要结合实际图形检查
                ax.autoscale_view()  # 根据数据范围尝试调整视图范围
                fig.canvas.draw_idle()  # 请求下一次界面事件处理中重新绘制图像
                plt.pause(0.001)  # 允许 GUI 更新；学习提示：短暂处理绘图界面事件，使图窗有机会刷新

        # 退出后关闭 matplotlib 图窗
        plt.close(fig)  # 关闭指定的 Matplotlib 图窗
# 单个目标位姿的逆运动学示例。先求一组关节角，再交给 MuJoCo 的执行器跟踪。
def point():  # 定义 point 函数，没有必填输入参数；定义时先保存步骤，调用时才执行函数体
    # 编译 XML 模型及其引用的资源；路径相对于启动程序时的工作目录。
    model = mujoco.MjModel.from_xml_path('model/universal_robots_ur5e/scene.xml')  # MuJoCo 模型对象，保存当前场景的结构、质量、关节和执行器参数；右侧先读取 XML 并编译模型，包含它引用的机械臂网格与其他文件
    # 分配状态数据。新建时采用模型默认状态，之后再写入本例的初始关节角。
    data = mujoco.MjData(model)  # 仿真状态对象，保存当前关节位置、速度、控制输入和计算结果；右侧先为模型新建一份可变化的仿真状态

    # URDF 供 IKPy 求运动学，MJCF 供 MuJoCo 仿真；两份描述的坐标系和关节顺序应一致。
    my_chain = ikpy.chain.Chain.from_urdf_file("model/ur5e.urdf",  # 由 URDF 建立的 IKPy 运动链，用来计算关节角与末端位姿的关系；右侧先读取 URDF，建立逆运动学用的运动链
                                               # False 标记不参与求解的固定链节，六个 True 对应六个活动关节。
                                               active_links_mask=[False] + [True] * 6 + [False])  # 运动链中参与逆解的链节掩码，True 是可动关节，False 是固定项

    # 列表顺序必须与 XML 中的关节顺序一致；约 1.57 rad 等于 90 度。
    start_joints = np.array([-1.57, -1.34, 2.65, -1.3, 1.55, 0])  # 对应机械臂初始位姿[-0.14, 0.3, 0.1, 3.14, 0, 1.57]；学习提示：起始关节角数组；UR5e 的六个活动关节角用弧度表示，IK 完整链还包含固定项；右侧先把列表或已有数据转换成 NumPy 数组，便于进行向量计算；负数表示沿模型规定的关节正方向反向旋转
    # [:6] 选取索引 0 到 5。这里直接设置实际初始状态，不需要等待电机运动。
    data.qpos[:6] = start_joints  # 确保渲染一开始机械臂便处于起始位置，而非MJCF中的默认位置；学习提示：直接写入前六个关节的实际角度，用来摆放初始姿态；右侧先读取 start_joints 当前保存的值

    # 设置目标点
    # 目标末端位置 [x, y, z]，单位为米，参考坐标系由 URDF 运动链定义。
    ee_pos = [-0.13, 0.6, 0.1]  # 末端位置 [x, y, z]，单位米；右侧先用方括号建立列表，按书写顺序保存 3 个元素；这些坐标相对于 URDF 链的基坐标系，不是屏幕像素
    # 目标末端欧拉角，单位为弧度；位置与姿态一起称为位姿。
    ee_euler = [3.14, 0, 1.57]  # 末端三个欧拉角，单位弧度；右侧先用方括号建立列表，按书写顺序保存 3 个元素
    # IK 的初始猜测包含固定链节占位；它会影响数值求解结果。
    ref_pos = [0, 0, -1.57, -1.34, 2.65, -1.3, 1.55, 0]  # 完整运动链的关节初始猜测；在 MoveCurve 中这个名字接收求解结果却未被下一次 IK 使用；右侧先用方括号建立列表，按书写顺序保存 8 个元素
    # * 将三个欧拉角展开为函数参数，得到 3×3 目标旋转矩阵。
    ee_orientation = tf.euler.euler2mat(*ee_euler)  # 目标末端姿态的 3×3 旋转矩阵；右侧先把三个欧拉角转为 3×3 旋转矩阵

    # 由目标位姿求解关节角
    joint_angles = my_chain.inverse_kinematics(ee_pos, ee_orientation, "all", initial_position=ref_pos)  # IKPy 求得的整条运动链参数，包含首尾固定链节的占位；右侧先根据目标位置及姿态数值求解关节角，initial_position 是求解初值；解的可达性和误差仍需检查

    # 切掉链首尾固定项，取六个活动关节角；这个切片依赖当前 URDF 的结构。
    end_joints = joint_angles[1:-1]  # 求出的六个活动关节目标角；右侧先取 joint_angles 的切片 [1:-1]；起始下标包含、结束下标不包含，省略端点表示一直取到边界

    # 写入六个执行器的控制目标；后续 mj_step 才会计算受力和实际运动。
    data.ctrl[:6] = end_joints  # 写入前六个执行器的目标角度，电机会在物理步进时跟踪；右侧先读取 end_joints 当前保存的值

    # passive 模式由本脚本负责推进仿真；with 在离开时自动清理窗口资源。
    with mujoco.viewer.launch_passive(model, data) as viewer:  # 进入资源管理块，打开由本脚本负责推进物理的交互窗口，并取名 viewer；退出缩进块时自动清理
        # 只要窗口还开着就循环；关闭窗口会使循环条件变为 False。
        while viewer.is_running():  # 只要 viewer.is_running() 为真就重复执行下方缩进代码；每轮重新检查条件
            mujoco.mj_step(model, data)  # 根据当前控制输入计算受力并推进一个物理时间步
            viewer.sync()  # 同步仿真状态、窗口画面和交互操作，本调用本身不代替物理步进
            # 等待约 2 毫秒以限制循环速度；真实循环耗时还包括计算和渲染。
            time.sleep(0.002)  # 让当前线程等待指定秒数，降低循环占用；不会主动推进仿真时间
# 统一设置观察相机。改变相机只会改变观察画面，不会改变机械臂物理状态。
def viewer_init(viewer):  # 定义 viewer_init 函数，输入参数为 viewer；定义时先保存步骤，调用时才执行函数体
    """渲染器的摄像头视角初始化"""
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE  # 相机类型，FREE 表示可以自由旋转移动的观察相机；右侧先读取对象属性 mujoco.mjtCamera.mjCAMERA_FREE
    # 相机观察中心的世界坐标，单位为米。
    viewer.cam.lookat[:] = [0, 0.5, 0.5]  # 相机观察中心坐标，[:] 表示原地修改整个数组；右侧先用方括号建立列表，按书写顺序保存 3 个元素
    # 相机到观察中心的距离。
    viewer.cam.distance = 2.5  # 相机到观察中心的距离，单位米；右侧先使用常量 2.5
    # 相机方位角，单位为度；相机角度与关节弧度的单位要区分。
    viewer.cam.azimuth = 180  # 相机水平方位角，单位度；右侧先使用常量 180
    # 相机俯仰角，单位为度，负值表示向下观察。
    viewer.cam.elevation = -30  # 相机俯仰角，单位度；右侧先计算表达式 -30

#关节空间控制(MoveJ)
# 关节空间插值：关节角线性变化，末端在空间中的轨迹通常是曲线。
class JointSpaceTrajectory:  # 定义 JointSpaceTrajectory 类，把相关数据和操作放在同一种对象里；缩进部分是这个类的方法

    def __init__(self, start_joints, end_joints, steps):  # 定义 __init__ 函数，输入参数为 self, start_joints, end_joints, steps；定义时先保存步骤，调用时才执行函数体；__init__ 在创建对象时自动执行，self 是新创建的对象自己
        self.start_joints = np.array(start_joints)  # 保存起始关节数组，self 表示当前轨迹对象自己；右侧先把列表或已有数据转换成 NumPy 数组，便于进行向量计算
        self.end_joints = np.array(end_joints)  # 保存终点关节数组，供这个对象的其他方法使用；右侧先把列表或已有数据转换成 NumPy 数组，便于进行向量计算
        self.steps = steps  # 将结果保存到 self.steps，供后续代码使用；右侧先读取 steps 当前保存的值
        # 每个插值段的关节角增量；steps 必须大于零。
        self.step = (self.end_joints - self.start_joints) / self.steps  # 每个插值段的关节角增量；右侧先self.end_joints - self.start_joints 与 self.steps相除；NumPy 数组通常逐元素运算，@ 表示矩阵乘法；例如从 0 到 1 弧度分 100 段，每段增加 0.01 弧度
        # 保存生成器；next() 每次取一个路点，避免预先生成全部关节数组。
        self.trajectory = self._generate_trajectory()  # 将结果保存到 self.trajectory，供后续代码使用；右侧先取得一个生成器，之后按需用 next 逐个取出关节路点
        self.waypoint = self.start_joints  # 保存当前正在跟踪的关节路点；右侧先读取对象属性 self.start_joints

    def _generate_trajectory(self):  # 定义 _generate_trajectory 函数，输入参数为 self；定义时先保存步骤，调用时才执行函数体
        for i in range(self.steps + 1):  # 依次从 range(self.steps + 1) 取值交给 i，每取一次执行一遍缩进代码
            # yield 暂停生成器并返回当前路点，下次 next() 从这里继续。
            yield self.start_joints + self.step * i  # 向调用者返回一个路点并暂停，下一次 next() 从暂停位置继续
        # 确保最后精确到达目标关节值
        # 上面的循环已经包含终点，这里会再返回一次相同终点。
        yield self.end_joints  # 向调用者返回一个路点并暂停，下一次 next() 从暂停位置继续

    def get_next_waypoint(self, qpos):  # 定义 get_next_waypoint 函数，输入参数为 self, qpos；定义时先保存步骤，调用时才执行函数体
        # 检查当前的关节值是否已经接近目标路径点。若是，则更新下一个目标路径点；若否，则保持当前目标路径点不变。
        # 检查所有关节误差。atol=0.02 rad 约为 1.15 度，默认还叠加少量相对容差。
        if np.allclose(qpos, self.waypoint, atol=0.02):  # 当 np.allclose(qpos, self.waypoint, atol=0.02) 为真时执行下一层缩进代码，否则跳过或进入 else
            try:  # 尝试执行缩进代码；出现匹配异常时跳到 except 处理
                self.waypoint = next(self.trajectory)  # 保存当前正在跟踪的关节路点；右侧先让生成器运行到下一个 yield，并取出一个路点；结束时抛出 StopIteration
                return self.waypoint  # 结束本次函数调用，将 self.waypoint 返回给调用者
            # 路点取完后生成器抛出此异常；随后保留最后目标，机械臂继续跟踪终点。
            except StopIteration:  # 捕获 StopIteration 异常，执行这个分支，避免该异常继续向外传播
                pass  # 占位语句，不执行额外操作，随后继续下面的代码
        return self.waypoint  # 结束本次函数调用，将 self.waypoint 返回给调用者

# 先通过逆运动学求终点关节角，再在关节角空间生成中间目标。
def JointSpaceControl():  # 定义 JointSpaceControl 函数，没有必填输入参数；定义时先保存步骤，调用时才执行函数体
    # 编译 XML 模型及其引用的资源；路径相对于启动程序时的工作目录。
    model = mujoco.MjModel.from_xml_path('model/universal_robots_ur5e/scene.xml')  # MuJoCo 模型对象，保存当前场景的结构、质量、关节和执行器参数；右侧先读取 XML 并编译模型，包含它引用的机械臂网格与其他文件
    # 分配状态数据。新建时采用模型默认状态，之后再写入本例的初始关节角。
    data = mujoco.MjData(model)  # 仿真状态对象，保存当前关节位置、速度、控制输入和计算结果；右侧先为模型新建一份可变化的仿真状态

    # URDF 供 IKPy 求运动学，MJCF 供 MuJoCo 仿真；两份描述的坐标系和关节顺序应一致。
    my_chain = ikpy.chain.Chain.from_urdf_file(  # 由 URDF 建立的 IKPy 运动链，用来计算关节角与末端位姿的关系；右侧先读取 URDF，建立逆运动学用的运动链
        "model/ur5e.urdf",  # 接上方语句：由 URDF 建立的 IKPy 运动链，用来计算关节角与末端位姿的关系；右侧先读取 URDF，建立逆运动学用的运动链
        # False 标记不参与求解的固定链节，六个 True 对应六个活动关节。
        active_links_mask=[False] + [True] * 6 + [False]  # 运动链中参与逆解的链节掩码，True 是可动关节，False 是固定项
    )  # 结束上方跨行书写的参数、列表或字典，继续执行这一语句

    # 列表顺序必须与 XML 中的关节顺序一致；约 1.57 rad 等于 90 度。
    start_joints = np.array([-1.57, -1.34, 2.65, -1.3, 1.55, 0])  # 起始关节角数组；UR5e 的六个活动关节角用弧度表示，IK 完整链还包含固定项；右侧先把列表或已有数据转换成 NumPy 数组，便于进行向量计算；负数表示沿模型规定的关节正方向反向旋转
    # [:6] 选取索引 0 到 5。这里直接设置实际初始状态，不需要等待电机运动。
    data.qpos[:6] = start_joints  # 直接写入前六个关节的实际角度，用来摆放初始姿态；右侧先读取 start_joints 当前保存的值

    # 目标位姿
    # 目标末端位置 [x, y, z]，单位为米，参考坐标系由 URDF 运动链定义。
    ee_pos = [-0.13, 0.6, 0.1]  # 末端位置 [x, y, z]，单位米；右侧先用方括号建立列表，按书写顺序保存 3 个元素；这些坐标相对于 URDF 链的基坐标系，不是屏幕像素
    # 目标末端欧拉角，单位为弧度；位置与姿态一起称为位姿。
    ee_euler = [3.14, 0, 1.57]  # 末端三个欧拉角，单位弧度；右侧先用方括号建立列表，按书写顺序保存 3 个元素
    # IK 的初始猜测包含固定链节占位；它会影响数值求解结果。
    ref_pos = [0, -1.57, -1.34, 2.65, -1.3, 1.55, 0, 0]   # 长度 8，与链匹配；学习提示：完整运动链的关节初始猜测；在 MoveCurve 中这个名字接收求解结果却未被下一次 IK 使用；右侧先用方括号建立列表，按书写顺序保存 8 个元素
    # * 将三个欧拉角展开为函数参数，得到 3×3 目标旋转矩阵。
    ee_orientation = tf.euler.euler2mat(*ee_euler)  # 目标末端姿态的 3×3 旋转矩阵；右侧先把三个欧拉角转为 3×3 旋转矩阵

    joint_angles = my_chain.inverse_kinematics(ee_pos, ee_orientation, "all", initial_position=ref_pos)  # IKPy 求得的整条运动链参数，包含首尾固定链节的占位；右侧先根据目标位置及姿态数值求解关节角，initial_position 是求解初值；解的可达性和误差仍需检查
    # 切掉链首尾固定项，取六个活动关节角；这个切片依赖当前 URDF 的结构。
    end_joints = joint_angles[1:-1]   # 提取活动关节角；学习提示：求出的六个活动关节目标角；右侧先取 joint_angles 的切片 [1:-1]；起始下标包含、结束下标不包含，省略端点表示一直取到边界

    joint_trajectory = JointSpaceTrajectory(start_joints, end_joints, steps=100)  # 保存关节空间插值进度的对象；右侧先调用 JointSpaceTrajectory，将括号中的参数交给它执行并取得结果

    # ---------- 末端轨迹记录与可视化准备 ----------
    # 通过名称找到末端参考点编号；site_xpos 中同一编号的行存储其世界坐标。
    site_id = model.site("attachment_site").id  # 末端参考点 attachment_site 在 MuJoCo 模型中的整数编号；右侧先读取对象属性 model.site('attachment_site').id
    history_positions = []               # 存储末端位置；学习提示：按时间顺序存储末端实际位置的 Python 列表；右侧先用方括号建立列表，按书写顺序保存 0 个元素

    # Matplotlib 实时图初始化
    plt.ion()  # 启用交互绘图，允许程序运行时更新图窗
    fig = plt.figure()  # Matplotlib 绘图窗口对象；右侧先新建一个绘图窗口
    ax = fig.add_subplot(111, projection='3d')  # 图中的三维坐标轴对象；右侧先建立坐标轴，111 表示一行一列的第一个图，projection='3d' 表示三维
    ax.set_xlabel('X (m)')  # 设置 X 轴显示的文字标签
    ax.set_ylabel('Y (m)')  # 设置 Y 轴显示的文字标签
    ax.set_zlabel('Z (m)')  # 设置 Z 轴显示的文字标签
    ax.set_title('UR5e End‑Effector Trajectory (Joint Space)')  # 设置图表标题
    line, = ax.plot([], [], [], 'b-', linewidth=1.5)  # 将结果保存到 (line,)，供后续代码使用；右侧先按照给出的坐标绘制曲线，返回曲线对象列表；左边的逗号把单元素列表解包，只取其中一条曲线对象
    plt.show(block=False)  # 显示图窗，block=False 表示调用后继续执行程序

    # MuJoCo viewer
    # passive 模式由本脚本负责推进仿真；with 在离开时自动清理窗口资源。
    with mujoco.viewer.launch_passive(model, data) as viewer:  # 进入资源管理块，打开由本脚本负责推进物理的交互窗口，并取名 viewer；退出缩进块时自动清理
        viewer_init(viewer)  # 调用 viewer_init，将括号中的参数交给它执行并取得结果
        # user_scn 是额外绘图场景；ngeom 表示当前启用的显示几何体数量。
        viewer.user_scn.ngeom = 0          # 清空用户几何体；学习提示：设置当前显示用几何体数量；它管理的是额外绘图内容；右侧先使用常量 0
        step_count = 0  # 物理循环计数器，用来控制隔多少步画一个轨迹点；右侧先使用常量 0
        max_spheres = 2000                 # 球体上限；学习提示：代码自设的轨迹小球数量上限，还应与场景实际容量比较；右侧先使用常量 2000

        # 只要窗口还开着就循环；关闭窗口会使循环条件变为 False。
        while viewer.is_running():  # 只要 viewer.is_running() 为真就重复执行下方缩进代码；每轮重新检查条件
            # 获取关节空间路径点并控制
            waypoint = joint_trajectory.get_next_waypoint(data.qpos[:6])  # 当前需要跟踪的一组关节目标角；右侧先根据当前关节角是否接近路点，返回当前或下一个关节目标
            # 写入六个执行器的控制目标；后续 mj_step 才会计算受力和实际运动。
            data.ctrl[:6] = waypoint  # 写入前六个执行器的目标角度，电机会在物理步进时跟踪；右侧先读取 waypoint 当前保存的值

            mujoco.mj_step(model, data)  # 根据当前控制输入计算受力并推进一个物理时间步
            viewer.sync()  # 同步仿真状态、窗口画面和交互操作，本调用本身不代替物理步进

            # 获取末端位置
            # copy() 保存独立快照，避免后续仿真更新底层数据时影响已记录的点。
            current_pos = data.site_xpos[site_id].copy()  # 当前末端在世界坐标系中的三维位置快照；右侧先复制一份独立数据，避免后续底层数组更新影响旧记录
            # 追加一个实际末端位置。这个列表会随运行时间增长，长时间运行要关注内存。
            history_positions.append(current_pos)  # 把一个新元素追加到列表末尾

            # --- 在 MuJoCo viewer 中添加轨迹球（每 5 步加一个）---
            step_count += 1  # 把 step_count 原来的值增加 1 并写回；物理循环计数器，用来控制隔多少步画一个轨迹点
            # 定期采样并检查自设上限；该上限还应小于 viewer.user_scn.maxgeom 的实际容量。
            if step_count % 5 == 0 and viewer.user_scn.ngeom < max_spheres:  # 当 step_count % 5 == 0 and viewer.user_scn.ngeom < max_spheres 为真时执行下一层缩进代码，否则跳过或进入 else
                # 添加显示用几何体，不会参与碰撞或对机械臂施力。
                mujoco.mjv_initGeom(  # 设置一个仅供显示的几何体，例如红色轨迹小球
                    viewer.user_scn.geoms[viewer.user_scn.ngeom],  # 接上方语句：设置一个仅供显示的几何体，例如红色轨迹小球
                    type=mujoco.mjtGeom.mjGEOM_SPHERE,  # 设置显示几何体的形状，这里通常是球体
                    size=[0.003, 0, 0],  # 几何尺寸，单位米；球体只使用第一项作为半径
                    pos=np.array(current_pos, dtype=np.float64),  # 显示物体的三维位置；转换为 float64 以匹配接口要求
                    mat=np.eye(3).flatten(),  # 几何体朝向，3×3 单位矩阵展平成九个数；球的外观不受朝向影响
                    rgba=np.array([1.0, 0.0, 0.0, 1.0])  # 颜色与透明度，依次为红、绿、蓝、透明度，每项通常在 0 到 1 之间
                )  # 结束上方跨行书写的参数、列表或字典，继续执行这一语句
                viewer.user_scn.ngeom += 1  # 把 viewer.user_scn.ngeom 原来的值增加 1 并写回；设置当前显示用几何体数量；它管理的是额外绘图内容

            # --- 更新 matplotlib 3D 曲线 ---
            if len(history_positions) > 1:  # 当 len(history_positions) > 1 为真时执行下一层缩进代码，否则跳过或进入 else
                arr = np.array(history_positions)  # 把历史位置组成的二维数组，每行一个时刻、三列分别是 X/Y/Z；右侧先把列表或已有数据转换成 NumPy 数组，便于进行向量计算
                line.set_data(arr[:, 0], arr[:, 1])  # 更新已有曲线的 X 和 Y 坐标
                line.set_3d_properties(arr[:, 2])  # 更新已有三维曲线的 Z 坐标
                ax.relim()  # 重新计算绘图数据范围，具体三维显示范围需要结合实际图形检查
                ax.autoscale_view()  # 根据数据范围尝试调整视图范围
                fig.canvas.draw_idle()  # 请求下一次界面事件处理中重新绘制图像
                plt.pause(0.001)  # 短暂处理绘图界面事件，使图窗有机会刷新

        plt.close(fig)  # 关闭指定的 Matplotlib 图窗

#笛卡尔空间控制(MoveL)
#位置线性插值，姿态slerp插值
# 笛卡尔空间插值：先规定末端位姿路径，再通过 IK 换算为关节目标。
class CartesianTrajectory:  # 定义 CartesianTrajectory 类，把相关数据和操作放在同一种对象里；缩进部分是这个类的方法
    def __init__(self, p_start, euler_start, p_end, euler_end, num_points=100):  # 定义 __init__ 函数，输入参数为 self, p_start, euler_start, p_end, euler_end, num_points；定义时先保存步骤，调用时才执行函数体；__init__ 在创建对象时自动执行，self 是新创建的对象自己
        self.num_points = num_points  # 将结果保存到 self.num_points，供后续代码使用；右侧先读取 num_points 当前保存的值
        #位置插值
        # 起点到终点均匀取样，包含两端；位置路径是一条直线。
        self.positions = np.linspace(p_start, p_end, num_points)  # 保存全部末端计划位置点；右侧先在起点与终点之间均匀取指定数量的样本，默认包含两端
        #姿态插值，Slerp插值
        rot_start = R.from_euler('xyz', euler_start)  # 将结果保存到 rot_start，供后续代码使用；右侧先将指定轴顺序的欧拉角转换为 SciPy 旋转对象，默认角度单位是弧度
        rot_end = R.from_euler('xyz', euler_end)  # 将结果保存到 rot_end，供后续代码使用；右侧先将指定轴顺序的欧拉角转换为 SciPy 旋转对象，默认角度单位是弧度
        # [0, 1] 是归一化插值参数，不代表这里已经制定了真实运动时间。
        self.rotations = Slerp([0, 1], R.concatenate([rot_start, rot_end]))(  # 保存与位置点对应的全部计划姿态；右侧先调用 Slerp([0, 1], R.concatenate([rot_start, rot_end]))，将括号中的参数交给它执行并取得结果
            np.linspace(0, 1, num_points)  # 接上方语句：保存与位置点对应的全部计划姿态；右侧先调用 Slerp([0, 1], R.concatenate([rot_start, rot_end]))，将括号中的参数交给它执行并取得结果
        )  # 结束上方跨行书写的参数、列表或字典，继续执行这一语句
        self.index = 0  # 保存下一个要取的轨迹下标；右侧先使用常量 0

    def get_next_pose(self):  # 定义 get_next_pose 函数，输入参数为 self；定义时先保存步骤，调用时才执行函数体
        if self.index < self.num_points:  # 当 self.index < self.num_points 为真时执行下一层缩进代码，否则跳过或进入 else
            pos = self.positions[self.index]  # 一个三维位置点；右侧先取 self.positions 中下标为 self.index 的元素；Python 下标从 0 开始
            rot_mat = self.rotations[self.index].as_matrix()  # 一个 3×3 旋转矩阵，三列分别表示局部三根坐标轴的方向；右侧先把旋转对象转换成 3×3 旋转矩阵
            # 每调用一次前进一个目标。是否调用由外部到达判据决定，因此运动速度不恒定。
            self.index += 1  # 把 self.index 原来的值增加 1 并写回；保存下一个要取的轨迹下标
            return pos, rot_mat  # 结束本次函数调用，将 (pos, rot_mat) 返回给调用者
        else:  # 前面的 if 条件不满足时执行这个分支
            return self.positions[-1], self.rotations[-1].as_matrix()  # 结束本次函数调用，将 (self.positions[-1], self.rotations[-1].as_matrix()) 返回给调用者

# 生成末端直线位置路径并插值姿态，再逐点求逆运动学。本函数原始实现有下文标记的问题。
def MoveCurve():  # 定义 MoveCurve 函数，没有必填输入参数；定义时先保存步骤，调用时才执行函数体
    # 编译 XML 模型及其引用的资源；路径相对于启动程序时的工作目录。
    model = mujoco.MjModel.from_xml_path('model/universal_robots_ur5e/scene.xml')  # MuJoCo 模型对象，保存当前场景的结构、质量、关节和执行器参数；右侧先读取 XML 并编译模型，包含它引用的机械臂网格与其他文件
    # 分配状态数据。新建时采用模型默认状态，之后再写入本例的初始关节角。
    data = mujoco.MjData(model)  # 仿真状态对象，保存当前关节位置、速度、控制输入和计算结果；右侧先为模型新建一份可变化的仿真状态
    # URDF 供 IKPy 求运动学，MJCF 供 MuJoCo 仿真；两份描述的坐标系和关节顺序应一致。
    my_chain = ikpy.chain.Chain.from_urdf_file("model/ur5e.urdf",  # 由 URDF 建立的 IKPy 运动链，用来计算关节角与末端位姿的关系；右侧先读取 URDF，建立逆运动学用的运动链
                                               # False 标记不参与求解的固定链节，六个 True 对应六个活动关节。
                                               active_links_mask=[False] + [True] * 6 + [False])  # 运动链中参与逆解的链节掩码，True 是可动关节，False 是固定项

    # 起始位姿
    p_start = [0.4, -0.15, 0.45]  # 末端路径起点坐标，单位米；右侧先用方括号建立列表，按书写顺序保存 3 个元素
    euler_start = [3.14, 0.0, 0.0]  # 起点末端欧拉角，单位弧度；右侧先用方括号建立列表，按书写顺序保存 3 个元素
    # 目标位姿
    p_end     = [0.1, -0.15, 0.45]  # 末端路径终点坐标，单位米；右侧先用方括号建立列表，按书写顺序保存 3 个元素
    euler_end   = [3.14, 0.0, 0.0]  # 终点末端欧拉角，单位弧度；右侧先用方括号建立列表，按书写顺序保存 3 个元素

    #计算起始位姿
    initial_guess = [0.0] * 8  # 逆运动学数值求解的起始猜测，长度应与完整运动链一致；右侧先[0.0] 与 8相乘；NumPy 数组通常逐元素运算，@ 表示矩阵乘法
    start_rot = R.from_euler('xyz', euler_start).as_matrix()  # 起始末端姿态的旋转矩阵；右侧先把旋转对象转换成 3×3 旋转矩阵
    start_joints = my_chain.inverse_kinematics(  # 起始关节角数组；UR5e 的六个活动关节角用弧度表示，IK 完整链还包含固定项；右侧先根据目标位置及姿态数值求解关节角，initial_position 是求解初值；解的可达性和误差仍需检查；这里的 start_joints 包含完整运动链，需再切片提取六轴
        p_start, start_rot, "all", initial_position=initial_guess  # 依次提供目标位置、目标旋转矩阵和姿态约束模式，all 表示约束完整朝向
    )  # 结束上方跨行书写的参数、列表或字典，继续执行这一语句

    #设置初始位姿
    q_start = start_joints[1:-1]  # 6个关节角；学习提示：从完整 IK 结果里提取的六个活动关节角；右侧先取 start_joints 的切片 [1:-1]；起始下标包含、结束下标不包含，省略端点表示一直取到边界
    # [:6] 选取索引 0 到 5。这里直接设置实际初始状态，不需要等待电机运动。
    data.qpos[:6] = q_start  # 直接写入前六个关节的实际角度，用来摆放初始姿态；右侧先读取 q_start 当前保存的值
    # 根据手动写入的 qpos 更新运动学等派生量，仿真时间不会前进。
    mujoco.mj_forward(model, data)  # 重新计算当前位置对应的派生量，仿真时间不前进

    #得到轨迹
    traj = CartesianTrajectory(p_start, euler_start, p_end, euler_end, num_points=100)  # 末端位置和姿态的插值轨迹对象；右侧先调用 CartesianTrajectory，将括号中的参数交给它执行并取得结果


    # ---------- 可视化准备：预先收集所有轨迹点（末端位置）----------
    # 为保持一致性，直接利用 CartesianTrajectory 内部数据
    # 这里画的是计划路径，区别于从 site_xpos 记录的实际跟踪轨迹。
    all_positions = traj.positions  # (100, 3)；学习提示：预先生成的全部计划位置点，每行是一个三维坐标；右侧先读取对象属性 traj.positions
    all_rotations = traj.rotations  # 100 个 scipy Rotation 对象；学习提示：与计划位置点逐一对应的旋转对象序列；右侧先读取对象属性 traj.rotations

    # 用于 matplotlib 的姿态坐标轴绘制
    fig = plt.figure()  # Matplotlib 绘图窗口对象；右侧先新建一个绘图窗口
    ax = fig.add_subplot(111, projection='3d')  # 图中的三维坐标轴对象；右侧先建立坐标轴，111 表示一行一列的第一个图，projection='3d' 表示三维
    ax.set_xlabel('X');  # 设置 X 轴显示的文字标签
    ax.set_ylabel('Y');  # 设置 Y 轴显示的文字标签
    ax.set_zlabel('Z')  # 设置 Z 轴显示的文字标签
    # 绘制位置连线
    ax.plot(all_positions[:, 0], all_positions[:, 1], all_positions[:, 2], marker='o', markersize=2)  # 按照给出的坐标绘制曲线，返回曲线对象列表
    # 每隔一定间隔绘制姿态坐标轴
    step = max(1, all_positions.shape[0] // 20)  # 约20组轴；学习提示：绘制姿态坐标轴时的采样间隔；右侧先取几个数中最大的数
    for i in range(0, all_positions.shape[0], step):  # 依次从 range(0, all_positions.shape[0], step) 取值交给 i，每取一次执行一遍缩进代码
        pos = all_positions[i]  # 一个三维位置点；右侧先取 all_positions 中下标为 i 的元素；Python 下标从 0 开始
        rot_mat = all_rotations[i].as_matrix()  # 一个 3×3 旋转矩阵，三列分别表示局部三根坐标轴的方向；右侧先把旋转对象转换成 3×3 旋转矩阵
        for axis, color in zip([0, 1, 2], ['r', 'g', 'b']):  # 依次从 zip([0, 1, 2], ['r', 'g', 'b']) 取值交给 (axis, color)，每取一次执行一遍缩进代码
            # 画末端局部坐标轴；旋转矩阵三列分别表示局部 X、Y、Z 轴的方向。
            ax.quiver(pos[0], pos[1], pos[2],  # 在指定位置画方向箭头，用于显示末端坐标轴
                      rot_mat[0, axis], rot_mat[1, axis], rot_mat[2, axis],  # 取旋转矩阵某一列的三个分量，作为局部坐标轴在世界中的方向
                      color=color, length=0.02, normalize=True)  # 设置箭头颜色、长度和是否归一化方向向量
    plt.ion()  # 交互模式，不阻塞；学习提示：启用交互绘图，允许程序运行时更新图窗
    plt.show(block=False)  # 显示图窗，block=False 表示调用后继续执行程序
    # ---------- 可视化准备：预先收集所有轨迹点（末端位置）----------


    #参数设置
    # 将上一次求解作为下次初值通常有助于保持解的连续性，但仍可能遇到不可达目标。
    ik_guess = list(start_joints)  # 本轮逆运动学的初始猜测；右侧先把数据转换为 Python 列表
    pos_tolerance = 0.01  # 允许的位置误差，0.01 米等于 1 厘米；右侧先使用常量 0.01
    # 通过名称找到末端参考点编号；site_xpos 中同一编号的行存储其世界坐标。
    site_id = model.site("attachment_site").id  # 末端参考点 attachment_site 在 MuJoCo 模型中的整数编号；右侧先读取对象属性 model.site('attachment_site').id

    #初始化第一个目标点
    target_pos, target_rot = traj.get_next_pose()  # 将结果保存到 (target_pos, target_rot)，供后续代码使用；右侧先取下一个位置与姿态对，并更新轨迹内部下标

    # passive 模式由本脚本负责推进仿真；with 在离开时自动清理窗口资源。
    with mujoco.viewer.launch_passive(model, data) as viewer:  # 进入资源管理块，打开由本脚本负责推进物理的交互窗口，并取名 viewer；退出缩进块时自动清理
        viewer_init(viewer)  # 调用 viewer_init，将括号中的参数交给它执行并取得结果

        # ---------- 向 viewer.user_scn 添加末端轨迹球 ----------
        # 清空原有用户几何体（如果有）
        # user_scn 是额外绘图场景；ngeom 表示当前启用的显示几何体数量。
        viewer.user_scn.ngeom = 0  # 设置当前显示用几何体数量；它管理的是额外绘图内容；右侧先使用常量 0
        # 每隔一个点添加一个红色小球（与参考代码类似）
        for i, pos in enumerate(all_positions):  # 依次从 enumerate(all_positions) 取值交给 (i, pos)，每取一次执行一遍缩进代码
            # 奇数索引跳过，实际保留偶数索引点。
            if i % 2 != 0:  # 跳过奇数索引点，避免过密；学习提示：当 i % 2 != 0 为真时执行下一层缩进代码，否则跳过或进入 else；% 是取余，偶数除以 2 余 0，奇数余 1
                continue  # 跳过当前这一轮剩余代码，直接开始下一轮循环
            # 初始化一个几何体（球体）
            # 添加显示用几何体，不会参与碰撞或对机械臂施力。
            mujoco.mjv_initGeom(  # 设置一个仅供显示的几何体，例如红色轨迹小球
                viewer.user_scn.geoms[viewer.user_scn.ngeom],  # 接上方语句：设置一个仅供显示的几何体，例如红色轨迹小球
                type=mujoco.mjtGeom.mjGEOM_SPHERE,  # 设置显示几何体的形状，这里通常是球体
                size=[0.005, 0, 0],  # 半径 0.005 m；学习提示：几何尺寸，单位米；球体只使用第一项作为半径
                pos=np.array(pos, dtype=np.float64),  # 显示物体的三维位置；转换为 float64 以匹配接口要求
                mat=np.eye(3).flatten(),  # 几何体朝向，3×3 单位矩阵展平成九个数；球的外观不受朝向影响
                rgba=np.array([1.0, 0.0, 0.0, 1.0])  # 红色；学习提示：颜色与透明度，依次为红、绿、蓝、透明度，每项通常在 0 到 1 之间
            )  # 结束上方跨行书写的参数、列表或字典，继续执行这一语句
            viewer.user_scn.ngeom += 1  # 把 viewer.user_scn.ngeom 原来的值增加 1 并写回；设置当前显示用几何体数量；它管理的是额外绘图内容
        print(f"Added {viewer.user_scn.ngeom} trajectory spheres to MuJoCo viewer.")  # 把信息输出到终端，用于观察程序执行情况
        # --------------------------------------------------------

        # 只要窗口还开着就循环；关闭窗口会使循环条件变为 False。
        while viewer.is_running():  # 只要 viewer.is_running() 为真就重复执行下方缩进代码；每轮重新检查条件
            # 获取当前末端位姿
            # copy() 保存独立快照，避免后续仿真更新底层数据时影响已记录的点。
            current_pos = data.site_xpos[site_id].copy()  # 当前末端在世界坐标系中的三维位置快照；右侧先复制一份独立数据，避免后续底层数组更新影响旧记录

            # 判断是否足够接近当前目标点，若到达，则更新目标点
            # 欧氏距离 sqrt(dx²+dy²+dz²)，此处只判断位置误差，没有判断姿态误差。
            distance = np.linalg.norm(current_pos - target_pos)  # 实际位置与目标位置之间的欧氏距离，单位米；右侧先计算向量长度；对位置差使用时就是两点间距离
            if distance < pos_tolerance:  # 当 distance < pos_tolerance 为真时执行下一层缩进代码，否则跳过或进入 else
                # 切换到下一个路点
                new_pos, new_rot = traj.get_next_pose()  # 将结果保存到 (new_pos, new_rot)，供后续代码使用；右侧先取下一个位置与姿态对，并更新轨迹内部下标
                target_pos, target_rot = new_pos, new_rot  # 将结果保存到 (target_pos, target_rot)，供后续代码使用；右侧先用逗号组成元组，按顺序组合 2 个值

            joint_angles = my_chain.inverse_kinematics(  # IKPy 求得的整条运动链参数，包含首尾固定链节的占位；右侧先根据目标位置及姿态数值求解关节角，initial_position 是求解初值；解的可达性和误差仍需检查
                # 原代码问题：第二项应表达目标旋转矩阵 target_rot，这里却重复传了三维位置。
                target_pos, target_pos, "all",  # 原代码问题：第二个参数应是旋转矩阵 target_rot，这里重复传了位置向量
                initial_position=ik_guess)  # 给逆运动学求解器的初始关节猜测，帮助数值迭代寻找一个解

            # 写入六个执行器的控制目标；后续 mj_step 才会计算受力和实际运动。
            data.ctrl[:6] = joint_angles[1:-1]  # 写入前六个执行器的目标角度，电机会在物理步进时跟踪；右侧先取 joint_angles 的切片 [1:-1]；起始下标包含、结束下标不包含，省略端点表示一直取到边界
            # IK 的初始猜测包含固定链节占位；它会影响数值求解结果。
            ref_pos = list(joint_angles)  # 完整运动链的关节初始猜测；在 MoveCurve 中这个名字接收求解结果却未被下一次 IK 使用；右侧先把数据转换为 Python 列表

            mujoco.mj_step(model, data)  # 根据当前控制输入计算受力并推进一个物理时间步
            viewer.sync()  # 同步仿真状态、窗口画面和交互操作，本调用本身不代替物理步进

    plt.close(fig)  # 关闭指定的 Matplotlib 图窗

#椭圆轨迹
# 在指定平面生成椭圆位置点，输出形状为 (num_points, 3)，单位为米。
def generate_ellipse_points(center, a, b, num_points=200,  # 定义 generate_ellipse_points 函数，输入参数为 center, a, b, num_points, plane_normal, start_angle, end_angle；定义时先保存步骤，调用时才执行函数体
                            plane_normal=(0, 0, 1), start_angle=0, end_angle=2*np.pi):  # 椭圆平面法向量

    t = np.linspace(start_angle, end_angle, num_points)  # 椭圆参数角的等间隔采样数组，单位弧度；右侧先在起点与终点之间均匀取指定数量的样本，默认包含两端
    # 二维椭圆坐标（u-v 平面）
    uv = np.zeros((num_points, 3))  # 尚未旋转和平移的局部椭圆坐标数组；右侧先创建所有元素都为 0 的数组
    uv[:, 0] = a * np.cos(t)   # u 轴分量；学习提示：写入所有椭圆点的局部 u 坐标，冒号选中全部行，0 选择第一列；右侧先a 与 np.cos(t)相乘；NumPy 数组通常逐元素运算，@ 表示矩阵乘法
    uv[:, 1] = b * np.sin(t)   # v 轴分量；学习提示：写入所有椭圆点的局部 v 坐标，1 选择第二列；右侧先b 与 np.sin(t)相乘；NumPy 数组通常逐元素运算，@ 表示矩阵乘法

    # 构造局部坐标系 u, v, n
    n = np.array(plane_normal, dtype=float)  # 椭圆所在平面的法向量；右侧先把列表或已有数据转换成 NumPy 数组，便于进行向量计算
    # 法向量单位化；plane_normal 不能是零向量。
    n /= np.linalg.norm(n)  # 把 n 原来的值除以 np.linalg.norm(n) 并写回；椭圆所在平面的法向量；除以自身长度，把法向量变为长度 1 的单位向量
    # 选一个不与 n 共线的参考向量
    if np.abs(n[0]) < 0.9:  # 当 np.abs(n[0]) < 0.9 为真时执行下一层缩进代码，否则跳过或进入 else
        ref = np.array([1, 0, 0])  # 用来构造平面坐标轴的辅助参考向量；右侧先把列表或已有数据转换成 NumPy 数组，便于进行向量计算
    else:  # 前面的 if 条件不满足时执行这个分支
        ref = np.array([0, 1, 0])  # 用来构造平面坐标轴的辅助参考向量；右侧先把列表或已有数据转换成 NumPy 数组，便于进行向量计算
    # 用叉乘得到平面内的第一条轴，再将其单位化。
    u = np.cross(n, ref)  # 椭圆平面内第一根单位坐标轴；右侧先计算三维叉乘，得到同时垂直于输入两向量的向量
    u /= np.linalg.norm(u)  # 把 u 原来的值除以 np.linalg.norm(u) 并写回；椭圆平面内第一根单位坐标轴；将叉乘结果单位化，避免半轴长度被向量长度额外缩放
    # 第二条平面轴与 u 和 n 垂直，三者构成右手正交坐标系。
    v = np.cross(n, u)   # 右手系；学习提示：椭圆平面内第二根单位坐标轴；右侧先计算三维叉乘，得到同时垂直于输入两向量的向量

    # 旋转并平移到中心
    rot = np.column_stack((u, v, n))  # 3x3 旋转矩阵；学习提示：旋转表示；椭圆生成函数中是旋转矩阵，强化学习 step 中是 SciPy Rotation 对象；右侧先把几个向量按列组合成矩阵
    # @ 是矩阵乘法；将椭圆局部坐标变换到目标平面，再平移到中心。
    points = center + uv @ rot.T  # 变换到目标平面并平移后的全部椭圆位置点；右侧先center 与 uv @ rot.T相加；NumPy 数组通常逐元素运算，@ 表示矩阵乘法
    return points  # 结束本次函数调用，将 points 返回给调用者
# 生成椭圆参考路径，保持末端目标姿态固定，通过逆运动学逐点驱动机械臂。
def MoveEllipse():  # 定义 MoveEllipse 函数，没有必填输入参数；定义时先保存步骤，调用时才执行函数体
    # 编译 XML 模型及其引用的资源；路径相对于启动程序时的工作目录。
    model = mujoco.MjModel.from_xml_path('model/universal_robots_ur5e/scene.xml')  # MuJoCo 模型对象，保存当前场景的结构、质量、关节和执行器参数；右侧先读取 XML 并编译模型，包含它引用的机械臂网格与其他文件
    # 分配状态数据。新建时采用模型默认状态，之后再写入本例的初始关节角。
    data = mujoco.MjData(model)  # 仿真状态对象，保存当前关节位置、速度、控制输入和计算结果；右侧先为模型新建一份可变化的仿真状态
    # URDF 供 IKPy 求运动学，MJCF 供 MuJoCo 仿真；两份描述的坐标系和关节顺序应一致。
    my_chain = ikpy.chain.Chain.from_urdf_file(  # 由 URDF 建立的 IKPy 运动链，用来计算关节角与末端位姿的关系；右侧先读取 URDF，建立逆运动学用的运动链
        "model/ur5e.urdf",  # 接上方语句：由 URDF 建立的 IKPy 运动链，用来计算关节角与末端位姿的关系；右侧先读取 URDF，建立逆运动学用的运动链
        # False 标记不参与求解的固定链节，六个 True 对应六个活动关节。
        active_links_mask=[False] + [True] * 6 + [False]  # 运动链中参与逆解的链节掩码，True 是可动关节，False 是固定项
    )  # 结束上方跨行书写的参数、列表或字典，继续执行这一语句

    # 定义椭圆参数
    center = [0.0, -0.2, 0.5]  # 椭圆中心；学习提示：椭圆中心的三维位置，单位米；右侧先用方括号建立列表，按书写顺序保存 3 个元素
    a, b = 0.3, 0.15  # 半长轴、半短轴（米）；学习提示：将结果保存到 (a, b)，供后续代码使用；右侧先用逗号组成元组，按顺序组合 2 个值
    plane_normal = (0, 0, 1)  # 椭圆平面为水平面（XY 平面）；学习提示：椭圆平面法向量；(0,0,1) 对应水平 XY 平面；右侧先用逗号组成元组，按顺序组合 3 个值
    num_points = 200  # 轨迹点数；学习提示：路径采样点数，点越多路径离散得越细，但求解次数也增加；右侧先使用常量 200

    # 生成椭圆轨迹点
    ellipse_points = generate_ellipse_points(center, a, b, num_points=num_points,  # 生成好的椭圆计划路径数组；右侧先调用 generate_ellipse_points，将括号中的参数交给它执行并取得结果
                                             plane_normal=plane_normal)  # 椭圆平面法向量

    # 设定固定的末端姿态（例如工具轴垂直向下）
    euler_fixed = [3.14, 0.0, 0.0]  # roll=π, pitch=0, yaw=0；学习提示：整个椭圆运动中要求保持的末端欧拉角；右侧先用方括号建立列表，按书写顺序保存 3 个元素
    fixed_rot = R.from_euler('xyz', euler_fixed).as_matrix()  # 固定末端姿态的 3×3 旋转矩阵；右侧先把旋转对象转换成 3×3 旋转矩阵

    # --- 1. 计算椭圆起点对应的关节角，初始化机械臂 ---
    p_start = ellipse_points[0]  # 第一个点；学习提示：末端路径起点坐标，单位米；右侧先取 ellipse_points 中下标为 0 的元素；Python 下标从 0 开始
    initial_guess = [0.0] * 8  # 逆运动学数值求解的起始猜测，长度应与完整运动链一致；右侧先[0.0] 与 8相乘；NumPy 数组通常逐元素运算，@ 表示矩阵乘法
    start_joints = my_chain.inverse_kinematics(  # 起始关节角数组；UR5e 的六个活动关节角用弧度表示，IK 完整链还包含固定项；右侧先根据目标位置及姿态数值求解关节角，initial_position 是求解初值；解的可达性和误差仍需检查；这里的 start_joints 包含完整运动链，需再切片提取六轴
        p_start, fixed_rot, "all", initial_position=initial_guess  # 依次提供目标位置、目标旋转矩阵和姿态约束模式，all 表示约束完整朝向
    )  # 结束上方跨行书写的参数、列表或字典，继续执行这一语句
    q_start = start_joints[1:-1]  # 提取活动关节角；学习提示：从完整 IK 结果里提取的六个活动关节角；右侧先取 start_joints 的切片 [1:-1]；起始下标包含、结束下标不包含，省略端点表示一直取到边界
    # [:6] 选取索引 0 到 5。这里直接设置实际初始状态，不需要等待电机运动。
    data.qpos[:6] = q_start  # 直接写入前六个关节的实际角度，用来摆放初始姿态；右侧先读取 q_start 当前保存的值
    # 根据手动写入的 qpos 更新运动学等派生量，仿真时间不会前进。
    mujoco.mj_forward(model, data)  # 立即更新仿真状态；学习提示：重新计算当前位置对应的派生量，仿真时间不前进


    # ---------- matplotlib 可视化：提前绘制椭圆轨迹 ----------
    plt.ion()  # 开启交互模式，不阻塞主循环；学习提示：启用交互绘图，允许程序运行时更新图窗
    fig = plt.figure()  # Matplotlib 绘图窗口对象；右侧先新建一个绘图窗口
    ax = fig.add_subplot(111, projection='3d')  # 图中的三维坐标轴对象；右侧先建立坐标轴，111 表示一行一列的第一个图，projection='3d' 表示三维
    ax.set_xlabel('X (m)')  # 设置 X 轴显示的文字标签
    ax.set_ylabel('Y (m)')  # 设置 Y 轴显示的文字标签
    ax.set_zlabel('Z (m)')  # 设置 Z 轴显示的文字标签
    ax.set_title('Ellipse Trajectory Preview')  # 设置图表标题
    # 绘制椭圆曲线
    ax.plot(ellipse_points[:, 0], ellipse_points[:, 1], ellipse_points[:, 2],  # 按照给出的坐标绘制曲线，返回曲线对象列表
            color='blue', linewidth=2, label='Desired path')  # 设置箭头颜色、长度和是否归一化方向向量
    # 标记起点（绿色）和终点（红色）——椭圆是闭合的，这里终点就是起点，但仍可标注
    ax.scatter(*ellipse_points[0], color='green', s=50, label='Start')  # 绘制散点，用不同颜色标出起点或终点
    ax.scatter(*ellipse_points[-1], color='red', s=50, label='End')  # 绘制散点，用不同颜色标出起点或终点
    ax.legend()  # 显示由 label 参数生成的图例
    plt.show(block=False)  # 显示图窗，block=False 表示调用后继续执行程序
    # ---------- matplotlib 可视化：提前绘制椭圆轨迹 ----------


    # --- 2. 准备主循环 ---
    # 将上一次求解作为下次初值通常有助于保持解的连续性，但仍可能遇到不可达目标。
    ik_guess = list(start_joints)  # 动态初始猜测；学习提示：本轮逆运动学的初始猜测；右侧先把数据转换为 Python 列表
    pos_tolerance = 0.01  # 切换阈值（1 厘米）；学习提示：允许的位置误差，0.01 米等于 1 厘米；右侧先使用常量 0.01
    # 通过名称找到末端参考点编号；site_xpos 中同一编号的行存储其世界坐标。
    site_id = model.site("attachment_site").id  # 末端参考点 attachment_site 在 MuJoCo 模型中的整数编号；右侧先读取对象属性 model.site('attachment_site').id

    # 轨迹索引
    traj_idx = 0  # 当前椭圆目标点的下标，从 0 开始；右侧先使用常量 0
    target_pos = ellipse_points[traj_idx]  # 当前要到达的三维目标位置；右侧先取 ellipse_points 中下标为 traj_idx 的元素；Python 下标从 0 开始

    # passive 模式由本脚本负责推进仿真；with 在离开时自动清理窗口资源。
    with mujoco.viewer.launch_passive(model, data) as viewer:  # 进入资源管理块，打开由本脚本负责推进物理的交互窗口，并取名 viewer；退出缩进块时自动清理
        viewer_init(viewer)  # 调用 viewer_init，将括号中的参数交给它执行并取得结果

        # ---------- 在 MuJoCo viewer 中添加轨迹球 ----------
        # user_scn 是额外绘图场景；ngeom 表示当前启用的显示几何体数量。
        viewer.user_scn.ngeom = 0  # 设置当前显示用几何体数量；它管理的是额外绘图内容；右侧先使用常量 0
        # 每隔一个点添加一个红色小球，避免过于密集
        for i, pt in enumerate(ellipse_points):  # 依次从 enumerate(ellipse_points) 取值交给 (i, pt)，每取一次执行一遍缩进代码
            # 奇数索引跳过，实际保留偶数索引点。
            if i % 2 == 1:  # 跳过奇数索引点，可根据需要调整；学习提示：当 i % 2 == 1 为真时执行下一层缩进代码，否则跳过或进入 else；% 是取余，偶数除以 2 余 0，奇数余 1
                continue  # 跳过当前这一轮剩余代码，直接开始下一轮循环
            # 添加显示用几何体，不会参与碰撞或对机械臂施力。
            mujoco.mjv_initGeom(  # 设置一个仅供显示的几何体，例如红色轨迹小球
                viewer.user_scn.geoms[viewer.user_scn.ngeom],  # 接上方语句：设置一个仅供显示的几何体，例如红色轨迹小球
                type=mujoco.mjtGeom.mjGEOM_SPHERE,  # 设置显示几何体的形状，这里通常是球体
                size=[0.005, 0, 0],  # 几何尺寸，单位米；球体只使用第一项作为半径
                pos=np.array(pt, dtype=np.float64),  # 显示物体的三维位置；转换为 float64 以匹配接口要求
                mat=np.eye(3).flatten(),  # 几何体朝向，3×3 单位矩阵展平成九个数；球的外观不受朝向影响
                rgba=np.array([1.0, 0.0, 0.0, 1.0])  # 颜色与透明度，依次为红、绿、蓝、透明度，每项通常在 0 到 1 之间
            )  # 结束上方跨行书写的参数、列表或字典，继续执行这一语句
            viewer.user_scn.ngeom += 1  # 把 viewer.user_scn.ngeom 原来的值增加 1 并写回；设置当前显示用几何体数量；它管理的是额外绘图内容
        print(f"Added {viewer.user_scn.ngeom} trajectory spheres to MuJoCo viewer.")  # 把信息输出到终端，用于观察程序执行情况

        # 只要窗口还开着就循环；关闭窗口会使循环条件变为 False。
        while viewer.is_running():  # 只要 viewer.is_running() 为真就重复执行下方缩进代码；每轮重新检查条件
            # 获取当前末端位置
            # copy() 保存独立快照，避免后续仿真更新底层数据时影响已记录的点。
            current_pos = data.site_xpos[site_id].copy()  # 当前末端在世界坐标系中的三维位置快照；右侧先复制一份独立数据，避免后续底层数组更新影响旧记录

            # 判断是否接近当前目标点，是则切换到下一个点
            # 欧氏距离 sqrt(dx²+dy²+dz²)，此处只判断位置误差，没有判断姿态误差。
            distance = np.linalg.norm(current_pos - target_pos)  # 实际位置与目标位置之间的欧氏距离，单位米；右侧先计算向量长度；对位置差使用时就是两点间距离
            if distance < pos_tolerance and traj_idx < num_points - 1:  # 当 distance < pos_tolerance and traj_idx < num_points - 1 为真时执行下一层缩进代码，否则跳过或进入 else
                # 到达当前目标后只前进一个点；到最后一点后保持，程序没有让椭圆无限循环。
                traj_idx += 1  # 把 traj_idx 原来的值增加 1 并写回；当前椭圆目标点的下标，从 0 开始
                target_pos = ellipse_points[traj_idx]  # 当前要到达的三维目标位置；右侧先取 ellipse_points 中下标为 traj_idx 的元素；Python 下标从 0 开始

            # 逆运动学求解（姿态保持固定）
            joint_angles = my_chain.inverse_kinematics(  # IKPy 求得的整条运动链参数，包含首尾固定链节的占位；右侧先根据目标位置及姿态数值求解关节角，initial_position 是求解初值；解的可达性和误差仍需检查
                target_pos, fixed_rot, "all", initial_position=ik_guess  # 依次提供目标位置、目标旋转矩阵和姿态约束模式，all 表示约束完整朝向
            )  # 结束上方跨行书写的参数、列表或字典，继续执行这一语句
            # 写入六个执行器的控制目标；后续 mj_step 才会计算受力和实际运动。
            data.ctrl[:6] = joint_angles[1:-1]  # 写入前六个执行器的目标角度，电机会在物理步进时跟踪；右侧先取 joint_angles 的切片 [1:-1]；起始下标包含、结束下标不包含，省略端点表示一直取到边界
            # 把本次完整运动链解保存为下一次逆运动学求解的初始猜测。
            ik_guess = list(joint_angles)  # 更新猜测，加速下一次 IK；学习提示：本轮逆运动学的初始猜测；右侧先把数据转换为 Python 列表

            mujoco.mj_step(model, data)  # 根据当前控制输入计算受力并推进一个物理时间步
            viewer.sync()  # 同步仿真状态、窗口画面和交互操作，本调用本身不代替物理步进
        plt.close(fig)  # 关闭指定的 Matplotlib 图窗

# 直接运行本文件时执行以下入口；作为模块 import 时不会自动启动这些演示。
if __name__ == "__main__":  # 只有直接运行这个文件时才执行下面入口；import 本文件时跳过入口
    # car()
    ur5e()  # 调用 ur5e，将括号中的参数交给它执行并取得结果
    # ur5e_vision()
    #point()
    # JointSpaceControl()
    # MoveCurve()
    # MoveEllipse()