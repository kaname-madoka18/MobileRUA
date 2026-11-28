# 040 用微波炉制作爆米花

官方任务 ID：`40`；任务名：`make_microwave_popcorn`。

## 场景与目标

起始情况：厨房台面上有装着未熟爆米花原料的爆米花袋，厨房有微波炉。

目标：把爆米花袋放进微波炉加热，使袋内出现熟爆米花。

## 详细操作命令

1. 走到厨房微波炉前，打开炉门。
2. 从厨房台面上拿起装着原料的爆米花袋。
3. 把装着原料的爆米花袋放入微波炉内部，松开并确认放稳。
4. 关闭微波炉门，启动加热。
5. 等待原料完成转化，直到出现熟爆米花，且熟爆米花仍在爆米花袋内。
6. 停止微波炉加热。

## 完成检查

- 熟爆米花已生成。
- 爆米花袋包含熟爆米花。

## 原始任务描述

> In the kitchen, take the popcorn bag from the countertop, put it into the microwave, and heat it until the popcorn is cooked so the cooked popcorn ends up inside the bag.

## 来源与适用范围

- [训练集原始描述](../assets/tasks/tasks.jsonl)：`task_index=40`，第41行。
- [本地正式任务定义](../assets/tasks/activity_definitions/make_microwave_popcorn/problem0.bddl)：核对对象、初始关系和目标。
- 本任务已有原始文字描述，无需观看训练 demo 补写；上述步骤是据此整理的一条操作顺序。
- 同类物体后的数字用于对应和区分对象；实际操作时按所列起点辨认物体。导航路线、抓取位置和加热时长随当前场景确定。
- 打开后再取放；每次放置后松开并确认物体落稳。清洁、加热和切割按目标状态检查完成。

