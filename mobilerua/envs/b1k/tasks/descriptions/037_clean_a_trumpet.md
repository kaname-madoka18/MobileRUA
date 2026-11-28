# 037 清洁小号

官方任务 ID：`37`；任务名：`clean_a_trumpet`。

## 场景与目标

起始情况：卧室书桌上有覆灰的短号和刷子；任务名称中的 trumpet 对应这个 cornet 物体。

目标：用刷子清除桌上短号的灰尘。

## 详细操作命令

1. 走到卧室书桌前，找到短号和刷子。
2. 从书桌上拿起刷子。
3. 把刷毛贴到短号有灰尘的表面，沿表面来回刷动。
4. 调整刷子接触位置，覆盖剩余有灰尘的部位，直到短号不再覆灰。

## 完成检查

- 指定短号不再被灰尘覆盖。

## 原始任务描述

> In the bedroom, pick up the scrub brush from the desk and scrub the cornet (trumpet) on the desk until it's no longer covered in dust.

## 来源与适用范围

- [训练集原始描述](../assets/tasks/tasks.jsonl)：`task_index=37`，第38行。
- [本地正式任务定义](../assets/tasks/activity_definitions/clean_a_trumpet/problem0.bddl)：核对对象、初始关系和目标。
- 本任务已有原始文字描述，无需观看训练 demo 补写；上述步骤是据此整理的一条操作顺序。
- 同类物体后的数字用于对应和区分对象；实际操作时按所列起点辨认物体。导航路线、抓取位置和加热时长随当前场景确定。
- 打开后再取放；每次放置后松开并确认物体落稳。清洁、加热和切割按目标状态检查完成。

