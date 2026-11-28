---
name: pick-up-object
description: 用当前可见实体和空闲夹爪完成抓取，并核验物体随手离开支撑。
---

# 抓取物体

遵循 behavior-baseline 和 native-primitives。先从头图辨认目标实体、可夹持实心部位和周边净空，从腕图及状态确认空闲手；不要张开持物手。目标站位或胸高不合适时先调整，再重新选点。

读取当前 state.roboharness.head_image_id，用头图原始局部 u/v 调用 plan_grasp_point_filter_rgbd_lite，plan_arm 按空闲手和可达侧选择。读取下一轮 last_tool_result 的真实 plan_id，调用 exec_plan_pose。计划执行会张开所选手并经过安全位接近；图像或姿态改变后不能编造或复用不匹配的抓取计划。

到位后检查两指是否跨住目标实体而非支撑面，必要时用相应 head／wrist 接口按新图修正；确认后 close_gripper。闭合成功仍需沿有净空方向抬升，用新图确认目标离开原支撑并随手运动。空夹、拖动、压住和仅 holding=True 都不是可靠抓取。

可靠抓起后保留持物力；评估物体与身体、家具及另一手的净空，再选 set_arm_to_grasp_position 或合适的携带姿态。两只空闲手可分别抓取多个物体，但每次均独立观察和核验。失败后换抓取部位、接近方向或站位，不原样重复失败动作。
