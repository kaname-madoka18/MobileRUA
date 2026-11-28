# 016 把箱子搬到车库存放

官方任务 ID：`16`；任务名：`moving_boxes_to_storage`。

## 场景与目标

起始情况：客厅地面有2个储物箱。车后备箱和门都没有锁，直接推开即可。门是向房间里开的，换句话说你从车库推门就可以把门打开。从车库推门进去的房间是客厅和厨房，客厅和厨房是在一起的中间没有门阻隔。

目标：把2个箱子移到车库，下面一个接触地面，上面一个叠在它上面。

## 详细操作命令

1. 前往客厅，找到2个储物箱。
2. 从客厅地面拿起储物箱1。
3. 从客厅地面拿起储物箱2。
4. 拿着储物箱1和储物箱2前往车库。
5. 把储物箱1放到车库地面上，松开并确认放稳。
6. 把储物箱2放到车库里的储物箱1顶部，松开并确认放稳。

## 完成检查

- 底层箱在车库地面上，另一箱稳定叠在底层箱上；上下顺序可互换。

## 原始任务描述

> Move the two storage containers from the living room to the garage. In the garage, place one container on the floor and stack the other container on top of it (either order is fine).

## 来源与适用范围

- [训练集原始描述](../assets/tasks/tasks.jsonl)：`task_index=16`，第17行。
- [本地正式任务定义](../assets/tasks/activity_definitions/moving_boxes_to_storage/problem0.bddl)：核对对象、初始关系和目标。
- 本任务已有原始文字描述，无需观看训练 demo 补写；上述步骤是据此整理的一条操作顺序。
- 同类物体后的数字用于对应和区分对象；实际操作时按所列起点辨认物体。导航路线、抓取位置和加热时长随当前场景确定。
- 打开后再取放；每次放置后松开并确认物体落稳。清洁、加热和切割按目标状态检查完成。

