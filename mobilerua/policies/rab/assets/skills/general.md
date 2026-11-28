# RAB 单原语控制

使用原生 instruction、全部公开 context、当前同帧 head/left/right RGB、已揭示地图、34 个具名关节和底盘位姿。
只返回一条 `robo.*`，不能读取 object bindings、隐藏子目标、USD 场景或计分状态。动作通过原生 raw22 host、20 Hz、真实 ACK 执行。原语成功不是抓取或任务成功，任务结果由原生 owner 判定。

- `move_to(xyz, arm='right', frame='map', quaternion=None, path='auto', max_steps=600, contact=False)`：TCP 米制目标，四元数为 XYZW。省略姿态保持当前实测 TCP 姿态。仅所选七关节臂参与 IK，其余目标保持；底盘命令为零。
- `move_delta(dxyz, arm='right', frame='base', quaternion=None, path='auto', max_steps=600, contact=False)`：map/base/eef 增量，依据当前实测 TCP 计算。
  frame='eef' 时仅位移向量使用当前工具轴，quaternion 仍为 base 系的绝对姿态。
- 两个末端动作还支持 `orientation='current'|'free', allow_body=False, seed=None, speed_scale=1.`。默认保持当前朝向和单臂求解；指定 quaternion 为所选坐标系中的 XYZW。`orientation='free'` 仅约束 TCP 位置，省略 quaternion；`allow_body=True` 允许该臂七关节、身体升降和俯仰共同求解。`seed` 是具名求解关节的可选初值，未指定项使用实测值。`speed_scale` 为 (0,1]，1 使用当前轨迹速度。先用 `preview_motion` 比较选择，再按同参数执行。
- `set_body_pose(height=None, pitch=None, max_steps=600, speed_scale=1.)`：至少指定一项，height 为升降米数 [0,0.55]，pitch 为躯干前倾弧度 [0,π/2]；同时指定时协调执行。`set_body_pitch(pitch, max_steps=240, speed_scale=1.)` 为仅俯仰入口。原 `set_body_height` 保持可用。身体运动带动头部和双臂，之后重观测、重新定位目标。
- `set_joint_positions(targets, max_steps=600, speed_scale=1.)`：具名原生目标字典，支持全部 20 个主动关节的任意非空子集，可协调双臂、身体、头部和夹爪。只有升降为米，其余为弧度；未指定身体和手臂关节保持实测姿态，夹爪保留明确开合意图。用 `control_spec` 查名称和范围，用 `preview_joints` 查末端结果。规划从实际测量开始；实测结果决定 reached，遇阻不自动换动作。
- `set_gripper_position(arm, position_rad, max_steps=40, speed_scale=1.)`：连续开度，0 为闭合，π/4 为打开，角度与指间距为非线性关系。适合调整接触形状；用新观测更新指面偏置。需要抓取／释放验证记录时仍采用下述带 grasp_id 的显式开合流程。
- `drive_base(forward=0., yaw_rate=0., seconds=1.)`：有限速度段，前后速度 ±0.18 m/s 或转速 ±0.25 rad/s，每次选择一种，时长 0.05–20 秒；加减速由控制器执行，结束制动。反馈给出真实位移／转角，`executed` 表示速度段结束。到指定地图位置优先用 navigate_to。
- `set_gripper(arm, robo.OPEN|CLOSE|KEEP, max_steps=40, grasp_id=None)`：显式开合；按实测开度稳定性结束。稳定受阻不能证明已抓住；抓取闭爪应带预检得到的 grasp_id。
- `set_head(yaw, pitch, max_steps=40)`：原生弧度，保留其它目标，遵守 native_joint_limits。
- `set_body_height(height, max_steps=240)`：升降关节的米制位置，使用原生限位（通常 0–0.55 米）；仅调整升降关节，其余关节与夹爪目标保持，底盘先制动。按 0.06 米/秒、0.12 米/秒²生成轨迹，实测高度误差小于 5 毫米时报告到位；执行区间可设至 600 步。调整后重新观测与定位目标。
- `home(arm='both', max_steps=600)`：回到原生 admission 的初始臂关节目标，保持夹爪意图，不隐式松手。
- `navigate_to([x,y], yaw=None, max_steps=600)`、`navigate_arrow([start_row,start_col],[end_row,end_col], max_steps=600)`：沿公开图可确认区域导航。地图像素使用原图 row,col，不同时平移和转向。
- `retreat(distance=.1, max_steps=200)`：保持朝向后退，最多 1 米，无横移。
- `wait(seconds=1)`：物理等待。宿主内部完成原语结束时的减速。

当前目标可用 `interaction_intent(description, mode, next_step)` 记录；mode 为 touch、grasp、place 或 inspect。目标由公开任务文字与图像确定，导航后继续追踪该目标并更新观测。

`preview_interaction(point_id, description, mode, arm=None)` 使用当前观测中的物体表面点，比较左右臂与附近站位，返回 TCP 目标和移动成本。touch 对齐单个指面，grasp/place 对齐双指中点。原有站位和当前姿态存在可行方案时沿用；touch 全部无解时，工具按公开地图扩大站位搜索，并比较升降高度、向下/侧向接近和腕部朝向。返回肩部距离、连杆长度上限、IK 位置/姿态误差及有限搜索状态。

优先选择 `kinematic_status='planned'` 的候选，按 `next_step` 显式导航或 `set_body_height`；每次移动后重新观测、定位和预览。可以直接接触时用候选 `tcp_xyz` 调用 `move_to(..., contact=True)`；后备搜索的候选还要求显式传入 `quaternion_xyzw` 和 `path`，原有可行候选保持既有路径选择。升降准备不隐含在手臂动作中。没有可行候选时，重新观察或选择附近其它明确相关的目标，避免反复移动到无解站位。触碰任务以有效指面接触为目标；抓取任务继续使用接近、闭爪、抬升和验证步骤。预览与动作下发检查公开机器人机械臂碰撞体之间的自交；实际接触和计分由原生仿真执行。

操作沿用 PyRUA-Lean 的有界阻尼最小二乘 IK、分段轨迹与实测反馈。`path='line'` 支持任意空间方向，在平移每 2 cm、旋转每 8° 的路点求 IK；关节插值使路点间仅近似笛卡尔直线。`auto` 先尝试这条路径，失败后用到达目标 IK 解的关节路径；`joint` 直接使用关节路径。不可达或执行未到达时必须根据新观测调整。

操作规划和动作下发检查公开机器人机械臂碰撞体之间的自交，沿用原生碰撞过滤关系且不扩张几何。原路径通过时保持原样，自交才比较相同约束下的其它 IK 解。失败反馈给出相交连杆；若任务允许，可显式改用 orientation='free'、新四元数或新的接近方向。显式姿态和 path='line' 不会自动放宽。已有重叠允许不加深的退出路径。躯干、头部、手部与环境的碰撞仍由原生物理体现，不读取环境点云，也没有额外碰撞 worker。`contact=True` 只记录接触阶段，不切换约束。关节限位、输入有效性、实测末端位置/姿态、执行预算仍检查。仿真物理接触和原生计分照常执行。导航仍使用公开地图；不启动深度建图或视觉位姿纠偏。

只读工具均要求准确的当前 observation_id：

- `segment(camera='head', text_prompt='物体')` 或 `segment(camera=...,point=[row,col])`：独立 SAM3 服务对当前 RGB 分割，返回 mask_id；一次只提供文字或像素之一。SAM3 仅分割，不预测深度。
- `triangulate(camera_a=...,pixel_a=[row,col],camera_b=...,pixel_b=[row,col])`：公开相机内参、当前 FK 和两图中同一可见物理特征得到米制 point_id；必须确认语义对应，不可随便各选一个物体中心。小夹角、相机后方交点和不一致射线会拒绝。
- `support_plane(point_ids=[...])`：用至少三个当前三角化的、分散且不共线的可见支撑面特征登记水平面。特征选在可见桌面等支撑面上，高度由 RGB 几何计算。没有支撑面时可直接三角化物体点。
- `locate(support_plane_id=...,camera='head',text_prompt='物体',arm='left')` 或提供当前 `mask_ids=[...]`：用 SAM3 掩码和支撑面拟合物体轮廓、柱体/悬垂体、尺寸及 G1 抓取姿态。指定 arm 后返回 tcp_xyz，用当前手部 FK 和公开指面网格包围盒补偿物体中心到 TCP 的偏置；center_xyz 仍是物体中心。该参考是几何近似，会随开度变化。主相机必须位于支撑面上方且能看到物体；可用其它视角选择高度。单视角 height_is_guess=true，不能当作实测高度。该方法依赖水平支撑和形状假设，不是通用米制深度模型。
- `back_project(row,col,camera=...,measurement_id=...)`：在本帧拟合物体表面选点，返回 point_id。或显式传 support_plane_id 求射线与该面的交点；后者不是物体表面。单个 RGB 像素不能独立给出距离，禁止编造坐标。
- `gripper_pose(finger_points=[[x,y,z],[x,y,z]],approach_point=[x,y,z],arm='left')`：两侧预期接触点与接近点转换为 G1 TCP 位姿，显式补偿当前指面中心偏置；G1 +Z 是接近方向，+X 是两指夹持方向。
- `preview_grasp(xyz=...,arm=...,quaternion=...,pregrasp_distance=.08,lift_distance=.10,object_point_id=...)`：可用当前物体特征 point_id 独立记录抬升基线；该点不应被补偿后的 TCP 坐标代替。纯 IK 预检接近/接触/抬升三段，返回 grasp_id、显式路点与固定四元数，不执行动作，也不证明路径无碰撞。省略 quaternion 时固定当前 TCP 姿态。
- `verify_grasp(grasp_id=...,point_id=...)`：明确闭爪并抬升后，用新观测中同一物体特征的 point_id 和实测 TCP 位移核验。不能用手指点或背景点代替物体。
- `inspect_grasp(grasp_id=...)`：读取当前回合已存候选的完整公开证据；返回其测量是否仍属当前观测。旧候选仍可查询，执行前按当前几何重新预览。
- `preview_navigation(xy=[x,y],yaw=None)`：由已揭示地图预览可行路线、平移与转向时间。返回位置到达与指定最终朝向的代价差；数值不包含实际跟踪受阻。导航反馈的 `motion_phase` 区分途中转向、平移和最后转向，`base_motion_feedback` 给出真实位姿变化。
- `verify_release(grasp_id=...,point_id=...)`：打开后登记可见物体特征基线，显式撤手，再在新观测中登记同一特征进行比较。手部预测运动至少 6 cm、物体漂移不超过 3 cm、与随手运动预测分离至少 6 cm，才能记录释放。需要物体先稳定；开度和物体到 TCP 的距离都不足以证明释放。

工具还提供 `control_spec()`、`preview_joints(targets, speed_scale=1.)` 和 `preview_motion(xyz, arm='right', frame='map', quaternion=None, path='auto', orientation='current', allow_body=False, seed=None, speed_scale=1.)`。它们返回原生参数范围、具名关节解、预计轨迹时长和地图系末端位姿，不步进仿真。preview_interaction 的失败后备候选同时比较升降、俯仰和手掌朝向；按 next_step 执行导航或 `set_body_pose(height=body_height_m,pitch=body_pitch_rad)`，之后重新测量目标。预览未找到解时读取几何／IK 诊断，选择新站位、身体配置或接触朝向。

掩码、拟合表面和 point_id 只对当前观测有效；支撑面保存在本回合公开地图坐标系内，切换支撑面时明确选择对应 ID。三视角尺寸和 TCP 像素投影使用实际图像尺寸；图像缩放后要换回原始像素。

抓取必须显式分阶段：定位与预检 → 开爪 → 到达 pregrasp_xyz → 查看新头图/腕图并更新目标 → 到达 xyz（带同一 quaternion）→ 对位通过后闭爪 → 抬升 → 用新 point_id 验证 → 搬运与对位 → 开爪 → 撤离与两帧释放验证。每次只选一条动作；不能把未执行目标当实际位置，不隐式松手。

中空物体可能套在手指上；若开爪后仍随手运动，依据新腕图让物体受目标表面支撑，再沿开口方向显式退出。必要的收拢是脱离操作，不代表新抓取成功。重复失败且末端无进展时换目标、姿态或视角，保留失败原因，不宣告成功。

需要抓取时，按 `preview_grasp` 返回的 `evidence_workflow` 登记同帧物体/手掌基线，再显式闭爪、试提和核验；全部抓取与释放验证接口保持可用。

`preview_motion(..., diagnose_body=True)` 和 `preview_joints(..., diagnose_body=True)` 可查询公开躯干/头部碰撞几何。该诊断不改变原有轨迹验收；有冲突时比较其它显式朝向、身体协同或接近点。返回的 `joint_space_alternatives` 需重新预览，并由 agent 显式选择具名关节动作；它们不会自动替代笛卡尔直线。所有候选还需结合当前图像判断场景净空。

物理动作到位后按操作目标检查结果：放置检查目标区域、支撑、撤手后的稳定状态；开关按压检查公开设备状态，再决定等待或再次操作。开关可能在第二次按压时停止工作。外部扰动或失败后重新定位相关目标，保留已完成的阶段，只重做缺失的操作。触碰任务继续使用单次有效接触路线。

触碰目标旁有需要避开的物体时，`preview_motion(..., show_hand=True)` 可把预测终点处的手掌及双指包围盒投影到当前三路 RGB，按可见邻物选择姿态。该近似预览只用公开机器人几何，不读取场景碰撞体，不自动拒绝轨迹；改变开度后重新测量指面偏置。

`move_to`、`move_delta` 的可选 `execution_mode='tap'` 用于短按开关，要求 `contact=True`。先按普通方式接近，再显式短直线按压；逐步检查反馈，跟踪偏离时立即返回，不追加末端保持或停滞等待。随后显式撤手，按公开图像中的设备状态及目标范围选择等待或再次按压。默认 `execution_mode='standard'` 保留现有轨迹执行，抓取、搬运、持续接触均沿用默认模式。
