# 014 把采购物品搬进厨房

官方任务 ID：`14`；任务名：`carrying_in_groceries`。

## 场景与目标

起始情况：车库汽车后备箱内有采购袋，袋内装有1个番茄和1盒牛奶；后备箱初始打开。车后备箱和门都没有锁，直接推开即可。门是向房间里开的，换句话说你从车库推门就可以把门打开。从车库推门进去的房间是客厅和厨房，客厅和厨房是在一起的中间没有门阻隔。

目标：取出采购袋，把番茄和牛奶放入同一台厨房冰箱，关好后备箱和冰箱。

## 详细操作命令

1. 走到车库汽车后备箱旁；若后备箱已关，先打开。
2. 从汽车后备箱里拿起装着番茄和牛奶的采购袋。
3. 把装着番茄和牛奶的采购袋放到车旁可暂放的位置，松开并确认放稳。
4. 关闭汽车后备箱。
5. 拿起采购袋，将袋子带到厨房并放到冰箱附近。
6. 打开选定的厨房冰箱门。
7. 从采购袋里拿起番茄。
8. 从采购袋里拿起盒装牛奶。
9. 把番茄放入选定的厨房冰箱内部，松开并确认放稳。
10. 把盒装牛奶放入装有番茄的同一台冰箱内部，松开并确认放稳。
11. 关闭使用的冰箱，确认任务指定的厨房冰箱也已关闭。

## 完成检查

- 番茄和牛奶在同一台厨房冰箱内。
- 汽车后备箱和任务要求关闭的厨房冰箱均已关闭。

## 原始任务描述

> Take the sack of groceries out of the car trunk in the garage, bring it to the kitchen, and put both the tomato and the carton of milk into the refrigerator in the kitchen. When you're done, close the car trunk and make sure the refrigerator in the kitchen is closed.

## 来源与适用范围

- [训练集原始描述](../assets/tasks/tasks.jsonl)：`task_index=14`，第15行。
- [本地正式任务定义](../assets/tasks/activity_definitions/carrying_in_groceries/problem0.bddl)：核对对象、初始关系和目标。
- 本任务已有原始文字描述，无需观看训练 demo 补写；上述步骤是据此整理的一条操作顺序。
- 同类物体后的数字用于对应和区分对象；实际操作时按所列起点辨认物体。导航路线、抓取位置和加热时长随当前场景确定。
- 打开后再取放；每次放置后松开并确认物体落稳。清洁、加热和切割按目标状态检查完成。

