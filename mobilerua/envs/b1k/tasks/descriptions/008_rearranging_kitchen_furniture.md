# 008 收纳厨房小电器

官方任务 ID：`8`；任务名：`rearranging_kitchen_furniture`。

## 场景与目标

起始情况：厨房台面上有烤面包机、食物料理机和法压壶。

目标：将3件物品放进同一个厨房柜子，最后关闭这个柜子。

## 详细操作命令

1. 在厨房墙上选定一个能容纳3件物品的柜子，打开柜门。
2. 从厨房台面上拿起烤面包机。
3. 从厨房台面上拿起食物料理机。
4. 把烤面包机放入选定的同一个厨房柜子内部，松开并确认放稳。
5. 把食物料理机放入选定的同一个厨房柜子内部，松开并确认放稳。
6. 从厨房台面上拿起法压壶。
7. 把法压壶放入选定的同一个厨房柜子内部，松开并确认放稳。
8. 关闭选定的厨房柜门。

## 完成检查

- 3件物品都在同一个柜子内。
- 该柜子已经关闭。

## 原始任务描述

> Move the toaster, food processor, and French press from the kitchen countertop into the same kitchen cabinet, and make sure that cabinet is closed at the end.

## 来源与适用范围

- [训练集原始描述](../assets/tasks/tasks.jsonl)：`task_index=8`，第9行。
- [本地正式任务定义](../assets/tasks/activity_definitions/rearranging_kitchen_furniture/problem0.bddl)：核对对象、初始关系和目标。
- 本任务已有原始文字描述，无需观看训练 demo 补写；上述步骤是据此整理的一条操作顺序。
- 同类物体后的数字用于对应和区分对象；实际操作时按所列起点辨认物体。导航路线、抓取位置和加热时长随当前场景确定。
- 打开后再取放；每次放置后松开并确认物体落稳。清洁、加热和切割按目标状态检查完成。

