# 084 整理卫生间物品

官方任务 ID：`84`；任务名：`tidying_bathroom`。

## 场景与目标

起始情况：卫生间水槽台上有香皂、皂碟和软木塞；地面有抽纸盒、卫生纸和垃圾桶。

目标：卫生纸放马桶上，抽纸盒放水槽台，香皂放皂碟上，软木塞入桶。

## 详细操作命令

1. 进入卫生间，找到马桶、水槽台和垃圾桶。
2. 从卫生间地面拿起卫生纸。
3. 从卫生间地面拿起抽纸盒。
4. 把卫生纸放到马桶的可承托表面上，松开并确认放稳。
5. 把抽纸盒放到水槽的台面上，松开并确认放稳。
6. 确认皂碟放稳在水槽台面上。
7. 从水槽台面上拿起香皂。
8. 从水槽台面上拿起软木塞。
9. 把香皂放到皂碟的承托面上，松开并确认放稳。
10. 把软木塞放入卫生间垃圾桶内部，松开并确认放稳。

## 完成检查

- 卫生纸在马桶上，抽纸盒在水槽台上。
- 香皂由皂碟承托。
- 软木塞在垃圾桶内。

## 原描述与正式定义的核对

- 英文描述的 countertop 在本地 BDDL 中对应 sink 的承托面；香皂的正式关系是 ontop soap_dish，步骤明确为放到皂碟承托面。

## 原始任务描述

> Tidy the bathroom by putting the toilet tissue on the toilet, placing the tissue dispenser and soap dish on the countertop, putting the soap in the soap dish, and throwing the cork into the trash can.

## 来源与适用范围

- [训练集原始描述](../assets/tasks/tasks.jsonl)：`task_index=84`，第85行。
- [本地正式任务定义](../assets/tasks/activity_definitions/tidying_bathroom/problem0.bddl)：核对对象、初始关系和目标。
- 本任务已有原始文字描述，无需观看训练 demo 补写；上述步骤是据此整理的一条操作顺序。
- 同类物体后的数字用于对应和区分对象；实际操作时按所列起点辨认物体。导航路线、抓取位置和加热时长随当前场景确定。
- 打开后再取放；每次放置后松开并确认物体落稳。清洁、加热和切割按目标状态检查完成。

