# 036 清扫庭院

官方任务 ID：`36`；任务名：`clean_a_patio`。

## 场景与目标

起始情况：花园露台地面被泥覆盖，扫帚放在该地面上。

目标：用扫帚清除目标露台地面的泥。

## 详细操作命令

1. 前往花园，找到覆有泥的露台地面和扫帚。
2. 从花园地面拿起扫帚，调整朝向使刷毛接触泥覆盖区域。
3. 沿地面来回扫动扫帚，逐片覆盖有泥的区域。
4. 移动到尚未清扫的区域继续扫，直到整片目标地面不再覆有泥。

## 完成检查

- 目标露台地面不再被泥覆盖。

## 原始任务描述

> Pick up the broom in the garden and sweep the mud off the patio floor until the floor is no longer covered in mud.

## 来源与适用范围

- [训练集原始描述](../assets/tasks/tasks.jsonl)：`task_index=36`，第37行。
- [本地正式任务定义](../assets/tasks/activity_definitions/clean_a_patio/problem0.bddl)：核对对象、初始关系和目标。
- 本任务已有原始文字描述，无需观看训练 demo 补写；上述步骤是据此整理的一条操作顺序。
- 同类物体后的数字用于对应和区分对象；实际操作时按所列起点辨认物体。导航路线、抓取位置和加热时长随当前场景确定。
- 打开后再取放；每次放置后松开并确认物体落稳。清洁、加热和切割按目标状态检查完成。

