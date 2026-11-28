# 012 准备午餐盒

官方任务 ID：`12`；任务名：`preparing_lunch_box`。

## 场景与目标

起始情况：厨房砧板上有2半苹果、1个三明治和1块巧克力曲奇；包装盒在台面上，瓶装茶在冰箱内。厨房里有一个嵌在落地高柜中的黑色烤箱和一台白色落地式冰箱，二者相邻。

目标：把所有食物和瓶装茶装进同一个包装盒，最后关冰箱。

## 详细操作命令

1. 走到厨房台面前，确认包装盒内部可以放入物品。
2. 从厨房砧板上拿起半个苹果1。
3. 从厨房砧板上拿起半个苹果2。
4. 把半个苹果1放入台面上的同一个包装盒内部，松开并确认放稳。
5. 把半个苹果2放入台面上的同一个包装盒内部，松开并确认放稳。
6. 从厨房砧板上拿起三明治。
7. 从厨房砧板上拿起巧克力曲奇。
8. 把三明治放入台面上的同一个包装盒内部，松开并确认放稳。
9. 把巧克力曲奇放入台面上的同一个包装盒内部，松开并确认放稳。
10. 打开厨房白色冰箱门，黑色烤箱旁边的是冰箱。
11. 从厨房冰箱里拿起瓶装茶。
12. 把瓶装茶放入装有食物的同一个包装盒内部，松开并确认放稳。
13. 关闭厨房冰箱门。

## 完成检查

- 2半苹果、三明治、曲奇和瓶装茶全部在同一个包装盒内。
- 冰箱门已关闭。

## 原始任务描述

> Put both apple halves, the club sandwich, and the chocolate chip cookie from the chopping board on the kitchen countertop into the packing box on the countertop. Then take the bottle of tea out of the refrigerator, put it into the same box, and close the refrigerator when you're done.

## 来源与适用范围

- [训练集原始描述](../assets/tasks/tasks.jsonl)：`task_index=12`，第13行。
- [本地正式任务定义](../assets/tasks/activity_definitions/preparing_lunch_box/problem0.bddl)：核对对象、初始关系和目标。
- 本任务已有原始文字描述，无需观看训练 demo 补写；上述步骤是据此整理的一条操作顺序。
- 同类物体后的数字用于对应和区分对象；实际操作时按所列起点辨认物体。导航路线、抓取位置和加热时长随当前场景确定。
- 打开后再取放；每次放置后松开并确认物体落稳。清洁、加热和切割按目标状态检查完成。

