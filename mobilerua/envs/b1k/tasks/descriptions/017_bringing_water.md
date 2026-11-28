# 017 把水送到客厅

官方任务 ID：`17`；任务名：`bringing_water`。

## 场景与目标

起始情况：厨房冰箱内有2个瓶子，目标位置为客厅沙发旁的白色茶几，客厅和厨房中间没有阻隔。厨房里有一个嵌在落地高柜中的黑色烤箱和一台白色落地式冰箱，二者相邻。

目标：把2个瓶子放上客厅茶几，并关冰箱。

## 详细操作命令

1. 前往厨房冰箱旁，打开冰箱门。
2. 从厨房冰箱里拿起瓶子1。
3. 从厨房冰箱里拿起瓶子2。
4. 拿着瓶子1和瓶子2前往客厅茶几旁。
5. 把瓶子1放到客厅同一张茶几上，松开并确认放稳。
6. 把瓶子2放到客厅同一张茶几上，松开并确认放稳。
7. 返回厨房并关闭冰箱门。

## 完成检查

- 2个瓶子都在客厅茶几上。
- 厨房冰箱已经关闭。

## 原始任务描述

> Retrieve the two bottles from the refrigerator in the kitchen, bring them to the living room, and place both on the coffee table. Make sure the refrigerator is closed when you finish.

## 来源与适用范围

- [训练集原始描述](../assets/tasks/tasks.jsonl)：`task_index=17`，第18行。
- [本地正式任务定义](../assets/tasks/activity_definitions/bringing_water/problem0.bddl)：核对对象、初始关系和目标。
- 本任务已有原始文字描述，无需观看训练 demo 补写；上述步骤是据此整理的一条操作顺序。
- 同类物体后的数字用于对应和区分对象；实际操作时按所列起点辨认物体。导航路线、抓取位置和加热时长随当前场景确定。
- 打开后再取放；每次放置后松开并确认物体落稳。清洁、加热和切割按目标状态检查完成。

