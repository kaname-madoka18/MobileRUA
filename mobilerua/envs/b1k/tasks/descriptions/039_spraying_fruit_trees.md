# 039 给果树喷农药

官方任务 ID：`39`；任务名：`spraying_fruit_trees`。

## 场景与目标

起始情况：花园地面有1个装有农药的喷雾器，目标是2棵树。

目标：使用喷雾器让2棵树都被农药覆盖。

## 详细操作命令

1. 前往花园，从地面拿起农药喷雾器。
2. 走到树1旁，将喷嘴朝向树1树干的目标表面。
3. 开启喷洒，沿树干移动喷嘴并调整站位，直到树1被农药覆盖。
4. 走到树2旁，将喷嘴朝向树2树干。
5. 喷洒并覆盖剩余目标表面，直到树2也被农药覆盖。
6. 停止喷洒。

## 完成检查

- 2棵树都被任务指定的农药覆盖。

## 原始任务描述

> In the garden, pick up the pesticide atomizer on the floor and spray pesticide onto both trees until each tree trunk is fully covered.

## 来源与适用范围

- [训练集原始描述](../assets/tasks/tasks.jsonl)：`task_index=39`，第40行。
- [本地正式任务定义](../assets/tasks/activity_definitions/spraying_fruit_trees/problem0.bddl)：核对对象、初始关系和目标。
- 本任务已有原始文字描述，无需观看训练 demo 补写；上述步骤是据此整理的一条操作顺序。
- 同类物体后的数字用于对应和区分对象；实际操作时按所列起点辨认物体。导航路线、抓取位置和加热时长随当前场景确定。
- 打开后再取放；每次放置后松开并确认物体落稳。清洁、加热和切割按目标状态检查完成。

