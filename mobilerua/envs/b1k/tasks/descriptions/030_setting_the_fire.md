# 030 点燃壁炉

官方任务 ID：`30`；任务名：`setting_the_fire`。

## 场景与目标

起始情况：客厅桌上有报纸和打火机，地面有2块柴，房内有燃木壁炉。车后备箱和门都没有锁，直接推开即可。门是向房间里开的，换句话说你从车库推门就可以把门打开。从车库推门进去的房间是客厅和厨房，客厅和厨房是在一起的中间没有门阻隔。

目标：在壁炉内把2块柴放到报纸上，点燃整堆材料，最后关闭打火机。

## 详细操作命令

1. 走到客厅壁炉旁，确认炉膛内有放置空间。
2. 从客厅桌上拿起报纸。
3. 把报纸放入燃木壁炉的炉膛内部，松开并确认放稳。
4. 从客厅地面拿起柴块1。
5. 从客厅地面拿起柴块2。
6. 把柴块1放到炉膛内的报纸上，并保持柴块位于壁炉内部，松开并确认放稳。
7. 把柴块2放到炉膛内的报纸上，并保持柴块位于壁炉内部，松开并确认放稳。
8. 从客厅桌上拿起打火机。
9. 开启打火机，把火焰靠近炉膛中的报纸或一块柴，点燃其中一件。
10. 保持材料相互接触，等待报纸和2块柴全部着火。
11. 关闭打火机，移开打火机。

## 完成检查

- 报纸和2块柴全部处于着火状态。
- 2块柴在报纸上，且都在壁炉内部。
- 打火机处于关闭状态。

## 原始任务描述

> In the living room, place the newspaper from the table into the wood fireplace, then put both pieces of firewood from the floor on top of the newspaper. Use the cigar lighter to ignite any one of the items so that the whole pile catches fire, and then turn the lighter off.

## 来源与适用范围

- [训练集原始描述](../assets/tasks/tasks.jsonl)：`task_index=30`，第31行。
- [本地正式任务定义](../assets/tasks/activity_definitions/setting_the_fire/problem0.bddl)：核对对象、初始关系和目标。
- 本任务已有原始文字描述，无需观看训练 demo 补写；上述步骤是据此整理的一条操作顺序。
- 同类物体后的数字用于对应和区分对象；实际操作时按所列起点辨认物体。导航路线、抓取位置和加热时长随当前场景确定。
- 打开后再取放；每次放置后松开并确认物体落稳。清洁、加热和切割按目标状态检查完成。

