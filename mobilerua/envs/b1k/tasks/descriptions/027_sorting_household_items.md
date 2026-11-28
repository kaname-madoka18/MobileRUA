# 027 分类收纳日用品

官方任务 ID：`27`；任务名：`sorting_household_items`。

## 场景与目标

起始情况：卧室地面篮1有2瓶清洁剂和卫生巾盒；篮2有皂液器、牙膏和牙刷；卫生间水槽台上有杯子。厨房里有一个嵌在落地高柜中的黑色烤箱和一台白色落地式冰箱，二者相邻。

目标：清洁剂并排放水槽下，卫生巾盒放架子，皂液器放水槽台，牙刷放杯里，牙膏放杯旁。

## 详细操作命令

1. 确认卧室到卫生间的通路可通行，若门关闭则先打开。
2. 从卧室篮1里拿起清洁剂1。
3. 从卧室篮1里拿起清洁剂2。
4. 拿着清洁剂1和清洁剂2前往卫生间水槽旁。
5. 把清洁剂1放到卫生间水槽下方的地面上，松开并确认放稳。
6. 把清洁剂2放到水槽下方、清洁剂1旁边的地面上，松开并确认放稳。
7. 从卧室篮1里拿起卫生巾盒。
8. 从卧室篮2里拿起皂液器。
9. 拿着卫生巾盒和皂液器前往卫生间架子旁。
10. 把卫生巾盒放到卫生间架子上，松开并确认放稳。
11. 拿着皂液器前往卫生间水槽旁。
12. 把皂液器放到卫生间水槽的台面上，松开并确认放稳。
13. 确认杯子仍放在水槽台面上。
14. 从卧室篮2里拿起牙刷。
15. 从卧室篮2里拿起牙膏。
16. 拿着牙刷和牙膏前往卫生间水槽旁。
17. 把牙刷放入水槽台上的杯子内部，松开并确认放稳。
18. 把牙膏放到水槽台面上的杯子旁边，松开并确认放稳。

## 完成检查

- 2瓶清洁剂位于水槽下方且彼此相邻。
- 卫生巾盒在架子上；皂液器和杯子在水槽台面上。
- 牙刷在杯内；牙膏与杯子相邻。

## 原描述与正式定义的核对

- 英文描述要求牙膏和牙刷都放杯内；本地 BDDL 对牙膏要求 nextto cup，对牙刷要求 inside cup。此处按 BDDL 分别摆放，保留原文以便核对。

## 原始任务描述

> From the two baskets on the bedroom floor, take out the items and organize them in the bathroom: place both detergent bottles under the bathroom sink next to each other; put the box of sanitary napkins on the bathroom shelf; set the soap dispenser on the sink; make sure the cup remains on the sink; put both the toothpaste tube and the toothbrush inside the cup.

## 来源与适用范围

- [训练集原始描述](../assets/tasks/tasks.jsonl)：`task_index=27`，第28行。
- [本地正式任务定义](../assets/tasks/activity_definitions/sorting_household_items/problem0.bddl)：核对对象、初始关系和目标。
- 本任务已有原始文字描述，无需观看训练 demo 补写；上述步骤是据此整理的一条操作顺序。
- 同类物体后的数字用于对应和区分对象；实际操作时按所列起点辨认物体。导航路线、抓取位置和加热时长随当前场景确定。
- 打开后再取放；每次放置后松开并确认物体落稳。清洁、加热和切割按目标状态检查完成。

