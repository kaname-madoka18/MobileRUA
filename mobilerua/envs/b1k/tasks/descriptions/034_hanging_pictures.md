# 034 挂海报

官方任务 ID：`34`；任务名：`hanging_pictures`。

## 场景与目标

起始情况：厨房台面上有1张海报，厨房墙上有可用的挂钉。

目标：将海报挂接到厨房任意一个墙钉上。

## 详细操作命令

1. 进入厨房，选定一个可挂海报的墙钉。
2. 从厨房台面上拿起海报。
3. 把海报移到选定墙钉前，将海报的挂接位置与墙钉对齐。
4. 将海报挂到墙钉上，使海报与墙钉形成连接。
5. 松开海报并确认海报仍连接在墙钉上。

## 完成检查

- 海报与厨房一个墙钉形成 attached 连接。

## 原始任务描述

> Pick up the poster from the kitchen countertop and hang it on one of the wall nails in the kitchen.

## 来源与适用范围

- [训练集原始描述](../assets/tasks/tasks.jsonl)：`task_index=34`，第35行。
- [本地正式任务定义](../assets/tasks/activity_definitions/hanging_pictures/problem0.bddl)：核对对象、初始关系和目标。
- 本任务已有原始文字描述，无需观看训练 demo 补写；上述步骤是据此整理的一条操作顺序。
- 同类物体后的数字用于对应和区分对象；实际操作时按所列起点辨认物体。导航路线、抓取位置和加热时长随当前场景确定。
- 打开后再取放；每次放置后松开并确认物体落稳。清洁、加热和切割按目标状态检查完成。

