# 041 炒卷心菜

官方任务 ID：`41`；任务名：`cook_cabbage`。

## 场景与目标

起始情况：厨房冰箱里有1棵卷心菜和1根辣椒；砧板、切肉刀和煎锅在厨房台面上。厨房里有一个嵌在落地高柜中的黑色烤箱和一台白色落地式冰箱，二者相邻。

目标：把卷心菜和辣椒切丁，放入炉灶上的煎锅炒熟，并保留在锅中。

## 详细操作命令

1. 打开厨房冰箱门。
2. 从厨房冰箱里拿起卷心菜。
3. 从厨房冰箱里拿起辣椒。
4. 把卷心菜放到厨房台面上的砧板上，松开并确认放稳。
5. 把辣椒放到同一块砧板的空位上，松开并确认放稳。
6. 从厨房台面上拿起切肉刀。
7. 在砧板上切卷心菜，直到完整卷心菜变成卷心菜丁。
8. 在砧板上切辣椒，直到完整辣椒变成辣椒丁。
9. 把切肉刀放回台面空位。
10. 从厨房台面上拿起煎锅。
11. 把煎锅放到炉灶的加热区上，松开并确认放稳。
12. 拿起砧板，将卷心菜丁和辣椒丁一起倒入煎锅，再把砧板放回台面。
13. 开启对应炉灶加热区，加热锅中食材。
14. 等待卷心菜丁和辣椒丁都煮熟，然后关闭炉灶；两种熟菜丁都留在煎锅中。

## 完成检查

- 熟卷心菜丁与熟辣椒丁均已生成。
- 煎锅同时包含这两种熟菜丁。

## 原始任务描述

> From the kitchen refrigerator, take the cabbage and the chili, dice them on the chopping board with the knife, cook the diced cabbage and diced chili in the frying pan on the stove, and leave the cooked, diced cabbage and cooked, diced chili in the frying pan.

## 来源与适用范围

- [训练集原始描述](../assets/tasks/tasks.jsonl)：`task_index=41`，第42行。
- [本地正式任务定义](../assets/tasks/activity_definitions/cook_cabbage/problem0.bddl)：核对对象、初始关系和目标。
- 本任务已有原始文字描述，无需观看训练 demo 补写；上述步骤是据此整理的一条操作顺序。
- 同类物体后的数字用于对应和区分对象；实际操作时按所列起点辨认物体。导航路线、抓取位置和加热时长随当前场景确定。
- 打开后再取放；每次放置后松开并确认物体落稳。清洁、加热和切割按目标状态检查完成。

