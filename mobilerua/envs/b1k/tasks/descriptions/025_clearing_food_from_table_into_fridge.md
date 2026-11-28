# 025 把桌上食物装盒冷藏

官方任务 ID：`25`；任务名：`clearing_food_from_table_into_fridge`。

## 场景与目标

起始情况：厨房早餐桌的两个盘子上分别有半只鸡和半个苹果派；台面上有2个保鲜盒。

目标：将两份食物分别装盒，把2个盒子放进冰箱并关门。

## 详细操作命令

1. 走到厨房台面前，区分保鲜盒1和保鲜盒2；若盒盖阻挡装入，先打开。
2. 从早餐桌上的盘子1上拿起半只鸡。
3. 从早餐桌上的盘子2上拿起半个苹果派。
4. 把半只鸡放入保鲜盒1内部，松开并确认放稳。
5. 把半个苹果派放入保鲜盒2内部，松开并确认放稳。
6. 打开厨房冰箱门。
7. 从厨房台面上拿起装好食物的保鲜盒1。
8. 从厨房台面上拿起装好食物的保鲜盒2。
9. 把装好食物的保鲜盒1放入同一台厨房冰箱内部，松开并确认放稳。
10. 把装好食物的保鲜盒2放入同一台厨房冰箱内部，松开并确认放稳。
11. 关闭厨房冰箱门。

## 完成检查

- 半只鸡和半个苹果派均已装入保鲜盒。
- 2个保鲜盒都在冰箱内，冰箱门已关闭。

## 原始任务描述

> Pack the half chicken and the half apple pie from the plates on the breakfast table into the two tupperware containers from the countertop, then put both tupperware containers inside the refrigerator in the kitchen and make sure the refrigerator is closed at the end.

## 来源与适用范围

- [训练集原始描述](../assets/tasks/tasks.jsonl)：`task_index=25`，第26行。
- [本地正式任务定义](../assets/tasks/activity_definitions/clearing_food_from_table_into_fridge/problem0.bddl)：核对对象、初始关系和目标。
- 本任务已有原始文字描述，无需观看训练 demo 补写；上述步骤是据此整理的一条操作顺序。
- 同类物体后的数字用于对应和区分对象；实际操作时按所列起点辨认物体。导航路线、抓取位置和加热时长随当前场景确定。
- 打开后再取放；每次放置后松开并确认物体落稳。清洁、加热和切割按目标状态检查完成。

