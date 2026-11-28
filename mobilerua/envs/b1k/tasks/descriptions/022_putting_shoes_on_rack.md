# 022 把鞋放到鞋架

官方任务 ID：`22`；任务名：`putting_shoes_on_rack`。

## 场景与目标

起始情况：走廊地面有2只运动鞋和2只凉鞋；走廊有鞋架。

目标：把4只鞋全部放到鞋架上，两只运动鞋相邻，两只凉鞋相邻。

## 详细操作命令

1. 走到走廊鞋架旁，找到能承托鞋子的架面。
2. 从走廊地面拿起运动鞋1。
3. 从走廊地面拿起运动鞋2。
4. 把运动鞋1放到鞋架的架面上，松开并确认放稳。
5. 把运动鞋2放到同一鞋架上运动鞋1旁边，松开并确认放稳。
6. 从走廊地面拿起凉鞋1。
7. 从走廊地面拿起凉鞋2。
8. 把凉鞋1放到鞋架的另一处架面上，松开并确认放稳。
9. 把凉鞋2放到同一鞋架上凉鞋1旁边，松开并确认放稳。

## 完成检查

- 4只鞋都接触鞋架，并且都不接触地面。
- 2只运动鞋彼此相邻，2只凉鞋彼此相邻。

## 原始任务描述

> Pick up the two gym shoes and the two sandals from the corridor floor and place them onto the hallstand (shoe rack) in the corridor, making sure they are on the rack and not on the floor. Arrange them so the two gym shoes are next to each other and the two sandals are next to each other.

## 来源与适用范围

- [训练集原始描述](../assets/tasks/tasks.jsonl)：`task_index=22`，第23行。
- [本地正式任务定义](../assets/tasks/activity_definitions/putting_shoes_on_rack/problem0.bddl)：核对对象、初始关系和目标。
- 本任务已有原始文字描述，无需观看训练 demo 补写；上述步骤是据此整理的一条操作顺序。
- 同类物体后的数字用于对应和区分对象；实际操作时按所列起点辨认物体。导航路线、抓取位置和加热时长随当前场景确定。
- 打开后再取放；每次放置后松开并确认物体落稳。清洁、加热和切割按目标状态检查完成。

