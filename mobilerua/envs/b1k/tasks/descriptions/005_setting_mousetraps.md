# 005 摆放捕鼠夹

官方任务 ID：`5`；任务名：`setting_mousetraps`。

## 场景与目标

起始情况：卫生间柜子顶部放有4个捕鼠夹；卫生间有水槽和地面。

目标：把4个捕鼠夹都放到同一片卫生间地面，至少2个靠近同一个水槽。

## 详细操作命令

1. 走到卫生间柜子前，找到柜顶的4个捕鼠夹。
2. 选定同一个卫生间水槽，并在其下方选定放置位置。
3. 从卫生间柜子顶部拿起捕鼠夹1。
4. 从卫生间柜子顶部拿起捕鼠夹2。
5. 把捕鼠夹1放到选定水槽下方的卫生间地面上，松开并确认放稳。
6. 把捕鼠夹2放到选定水槽下方的卫生间地面上，松开并确认放稳。
7. 从卫生间柜子顶部拿起捕鼠夹3。
8. 从卫生间柜子顶部拿起捕鼠夹4。
9. 把捕鼠夹3放到马桶下方的卫生间地面上，松开并确认放稳。
10. 把捕鼠夹4放到马桶下方的卫生间地面上，松开并确认放稳。

## 完成检查

- 4个捕鼠夹均由同一个地面对象承托。
- 至少2个捕鼠夹位于同一个水槽下方或与该水槽相邻。

## 原描述与正式定义的核对

- 英文描述写作“from the cabinet”；BDDL 初始关系是 ontop，即捕鼠夹在柜顶，步骤据此明确取物起点。

## 原始任务描述

> Take the four mousetraps from the cabinet in the bathroom and place them on the bathroom floor. Make sure all four end up on the same floor surface, and ensure that at least two of them are either under or directly next to the same bathroom sink.

## 来源与适用范围

- [训练集原始描述](../assets/tasks/tasks.jsonl)：`task_index=5`，第6行。
- [本地正式任务定义](../assets/tasks/activity_definitions/setting_mousetraps/problem0.bddl)：核对对象、初始关系和目标。
- 本任务已有原始文字描述，无需观看训练 demo 补写；上述步骤是据此整理的一条操作顺序。
- 同类物体后的数字用于对应和区分对象；实际操作时按所列起点辨认物体。导航路线、抓取位置和加热时长随当前场景确定。
- 打开后再取放；每次放置后松开并确认物体落稳。清洁、加热和切割按目标状态检查完成。

