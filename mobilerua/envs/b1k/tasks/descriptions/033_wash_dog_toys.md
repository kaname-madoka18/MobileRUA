# 033 清洗狗玩具

官方任务 ID：`33`；任务名：`wash_dog_toys`。

## 场景与目标

起始情况：杂物间柜内有2只脏泰迪熊、1个有碎屑的网球和1个脏垒球。厨房里有一个嵌在落地高柜中的黑色烤箱和一台白色落地式冰箱，二者相邻。

目标：用洗衣机清洗全部4件玩具。

## 详细操作命令

1. 打开杂物间柜门，再打开洗衣机门。
2. 从杂物间柜子里拿起泰迪熊1。
3. 从杂物间柜子里拿起泰迪熊2。
4. 把泰迪熊1放入洗衣机滚筒内部，松开并确认放稳。
5. 把泰迪熊2放入洗衣机滚筒内部，松开并确认放稳。
6. 从杂物间柜子里拿起网球。
7. 从杂物间柜子里拿起垒球。
8. 把网球放入洗衣机滚筒内部，松开并确认放稳。
9. 把垒球放入洗衣机滚筒内部，松开并确认放稳。
10. 关闭洗衣机门，启动洗衣机。
11. 等待洗涤生效，直到2只泰迪熊都没有污垢和灰尘、网球没有碎屑、垒球没有污垢。
12. 完成清洗后停止洗衣机。

## 完成检查

- 2只泰迪熊均无污垢和灰尘。
- 网球无碎屑，垒球无污垢。

## 原始任务描述

> In the utility room, take the two teddy toys, the tennis ball, and the softball out of the cabinet and wash them in the washer so that both teddies are free of dirt and dust, the tennis ball has no debris, and the softball has no dirt.

## 来源与适用范围

- [训练集原始描述](../assets/tasks/tasks.jsonl)：`task_index=33`，第34行。
- [本地正式任务定义](../assets/tasks/activity_definitions/wash_dog_toys/problem0.bddl)：核对对象、初始关系和目标。
- 本任务已有原始文字描述，无需观看训练 demo 补写；上述步骤是据此整理的一条操作顺序。
- 同类物体后的数字用于对应和区分对象；实际操作时按所列起点辨认物体。导航路线、抓取位置和加热时长随当前场景确定。
- 打开后再取放；每次放置后松开并确认物体落稳。清洁、加热和切割按目标状态检查完成。

