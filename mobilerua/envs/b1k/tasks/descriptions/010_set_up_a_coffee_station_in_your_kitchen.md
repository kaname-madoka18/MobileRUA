# 010 布置厨房咖啡角

官方任务 ID：`10`；任务名：`set_up_a_coffee_station_in_your_kitchen`。

## 场景与目标

起始情况：厨房咖啡机、滤纸、咖啡杯、杯碟和电热水壶在台面上；瓶装咖啡在厨房架子上。

目标：以台面上的咖啡机为中心布置咖啡用品。

## 详细操作命令

1. 走到厨房台面前，确认咖啡机保持在台面上。
2. 从厨房架子上拿起瓶装咖啡。
3. 从厨房台面上拿起咖啡滤纸。
4. 把瓶装咖啡放到咖啡机旁的台面上，松开并确认放稳。
5. 把咖啡滤纸放到咖啡机顶部，松开并确认放稳。
6. 从厨房台面上拿起杯碟。
7. 从厨房台面上拿起咖啡杯。
8. 把杯碟放到咖啡机旁的台面上，松开并确认放稳。
9. 把咖啡杯放到刚摆好的杯碟上，松开并确认放稳。
10. 从厨房台面上拿起电热水壶。
11. 把电热水壶放到咖啡机旁的台面上，松开并确认放稳。

## 完成检查

- 咖啡机在台面上，瓶装咖啡、杯碟和电热水壶均与咖啡机相邻。
- 滤纸在咖啡机上，咖啡杯在杯碟上。

## 原始任务描述

> Set up a coffee station on the kitchen countertop: keep the coffee maker on the countertop, move the bottle of coffee from the kitchen shelf to the counter next to the coffee maker, place a paper coffee filter on top of the coffee maker, put the saucer next to the coffee maker with the coffee cup on the saucer, and place the electric kettle next to the coffee maker.

## 来源与适用范围

- [训练集原始描述](../assets/tasks/tasks.jsonl)：`task_index=10`，第11行。
- [本地正式任务定义](../assets/tasks/activity_definitions/set_up_a_coffee_station_in_your_kitchen/problem0.bddl)：核对对象、初始关系和目标。
- 本任务已有原始文字描述，无需观看训练 demo 补写；上述步骤是据此整理的一条操作顺序。
- 同类物体后的数字用于对应和区分对象；实际操作时按所列起点辨认物体。导航路线、抓取位置和加热时长随当前场景确定。
- 打开后再取放；每次放置后松开并确认物体落稳。清洁、加热和切割按目标状态检查完成。

