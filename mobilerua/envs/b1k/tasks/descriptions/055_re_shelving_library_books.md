# 055 把图书放回书柜

官方任务 ID：`55`；任务名：`re_shelving_library_books`。

## 场景与目标

起始情况：客厅桌上有3本书，客厅有书柜。

目标：把3本书从桌上放进客厅书柜。

## 详细操作命令

1. 进入客厅，选定一个有空位的书柜。
2. 从客厅桌上拿起书1。
3. 从客厅桌上拿起书2。
4. 把书1放入选定的客厅书柜内部，松开并确认放稳。
5. 把书2放入选定的客厅书柜内部，松开并确认放稳。
6. 从客厅桌上拿起书3。
7. 把书3放入选定的客厅书柜内部，松开并确认放稳。

## 完成检查

- 3本书都在客厅书柜内。

## 原描述与正式定义的核对

- 英文描述提到 desk、library books 和 notebooks；本地 BDDL 只有客厅 table 上的3个 book 实例，没有单列 notebook。步骤按这3本实际任务物品编写。

## 原始任务描述

> Put the library books and notebooks from the desk into the bookcase.

## 来源与适用范围

- [训练集原始描述](../assets/tasks/tasks.jsonl)：`task_index=55`，第56行。
- [本地正式任务定义](../assets/tasks/activity_definitions/re_shelving_library_books/problem0.bddl)：核对对象、初始关系和目标。
- 本任务已有原始文字描述，无需观看训练 demo 补写；上述步骤是据此整理的一条操作顺序。
- 同类物体后的数字用于对应和区分对象；实际操作时按所列起点辨认物体。导航路线、抓取位置和加热时长随当前场景确定。
- 打开后再取放；每次放置后松开并确认物体落稳。清洁、加热和切割按目标状态检查完成。

