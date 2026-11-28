# 048 把食物切丁分类装碗

官方任务 ID：`48`；任务名：`canning_food`。

## 场景与目标

起始情况：厨房冰箱里有牛排和菠萝，柜子里有2个碗；台面有砧板，刀放在砧板上。厨房里有一个嵌在落地高柜中的黑色烤箱和一台白色落地式冰箱，二者相邻。

目标：牛排丁和菠萝丁分别装入2个碗，将碗收柜，并关好冰箱和柜门。

## 详细操作命令

1. 打开厨房柜门。
2. 从厨房柜子里拿起碗1。
3. 从厨房柜子里拿起碗2。
4. 把碗1放到厨房台面上，松开并确认放稳。
5. 把碗2放到厨房台面上，松开并确认放稳。
6. 打开厨房冰箱门。
7. 从冰箱里拿起牛排。
8. 把牛排放到台面上的砧板上，松开并确认放稳。
9. 从砧板上拿起切肉刀，把牛排切成牛排丁。
10. 把刀放到台面空位，拿起砧板，把牛排丁全部倒入碗1，再把砧板放回台面。
11. 从冰箱里拿起菠萝。
12. 把菠萝放到已经清空的砧板上，松开并确认放稳。
13. 拿起切肉刀，把菠萝切成菠萝丁。
14. 把刀放到台面空位，拿起砧板，把菠萝丁全部倒入碗2，再把砧板放回台面。
15. 从厨房台面上拿起装好食物的碗1。
16. 从厨房台面上拿起装好食物的碗2。
17. 把装好食物的碗1放入原厨房柜子内部，松开并确认放稳。
18. 把装好食物的碗2放入原厨房柜子内部，松开并确认放稳。
19. 关闭厨房冰箱门。
20. 关闭厨房柜门。

## 完成检查

- 牛排丁与菠萝丁均已生成。
- 一个碗装满牛排丁且没有菠萝丁；另一个碗装满菠萝丁且没有牛排丁。
- 2个碗都在柜子内，冰箱和柜门均已关闭。

## 原始任务描述

> In the kitchen, open the refrigerator and the cabinet. Take the steak and the pineapple out of the refrigerator and take two bowls from the cabinet. On the chopping board on the countertop, use the carving knife to dice the steak and to dice the pineapple. Put only the diced steak into one bowl and only the diced pineapple into the other bowl - do not mix them. Place both bowls back inside the cabinet, then close the refrigerator and close the cabinet.

## 来源与适用范围

- [训练集原始描述](../assets/tasks/tasks.jsonl)：`task_index=48`，第49行。
- [本地正式任务定义](../assets/tasks/activity_definitions/canning_food/problem0.bddl)：核对对象、初始关系和目标。
- 本任务已有原始文字描述，无需观看训练 demo 补写；上述步骤是据此整理的一条操作顺序。
- 同类物体后的数字用于对应和区分对象；实际操作时按所列起点辨认物体。导航路线、抓取位置和加热时长随当前场景确定。
- 打开后再取放；每次放置后松开并确认物体落稳。清洁、加热和切割按目标状态检查完成。

