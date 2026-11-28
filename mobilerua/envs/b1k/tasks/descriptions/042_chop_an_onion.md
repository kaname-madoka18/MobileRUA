# 042 切洋葱丁并收拾工具

官方任务 ID：`42`；任务名：`chop_an_onion`。

## 场景与目标

起始情况：厨房水槽里有1个甜洋葱；台面上有砧板、削皮刀和碗。

目标：把洋葱切丁装碗，再把刀和砧板放进水槽。

## 详细操作命令

1. 走到厨房水槽旁。
2. 从水槽里拿起甜洋葱。
3. 把甜洋葱放到台面上的砧板上，松开并确认放稳。
4. 从厨房台面上拿起削皮刀。
5. 在砧板上切洋葱，直到整颗洋葱转化为洋葱丁。
6. 把削皮刀放进水槽内部。
7. 拿起砧板，将全部洋葱丁倒进台面上的碗里。
8. 把倒空的砧板放进水槽内部。

## 完成检查

- 洋葱丁已生成，并由碗容纳。
- 削皮刀和砧板都在水槽内。

## 原始任务描述

> In the kitchen, take the Vidalia onion out of the sink, dice it on the chopping board with the paring knife, put the diced onion into the bowl on the countertop, then place both the paring knife and the chopping board into the sink.

## 来源与适用范围

- [训练集原始描述](../assets/tasks/tasks.jsonl)：`task_index=42`，第43行。
- [本地正式任务定义](../assets/tasks/activity_definitions/chop_an_onion/problem0.bddl)：核对对象、初始关系和目标。
- 本任务已有原始文字描述，无需观看训练 demo 补写；上述步骤是据此整理的一条操作顺序。
- 同类物体后的数字用于对应和区分对象；实际操作时按所列起点辨认物体。导航路线、抓取位置和加热时长随当前场景确定。
- 打开后再取放；每次放置后松开并确认物体落稳。清洁、加热和切割按目标状态检查完成。

