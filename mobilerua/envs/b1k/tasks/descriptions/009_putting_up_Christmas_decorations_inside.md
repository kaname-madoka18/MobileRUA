# 009 布置室内圣诞装饰

官方任务 ID：`9`；任务名：`putting_up_Christmas_decorations_inside`。

## 场景与目标

起始情况：客厅藤篮内有花环、3根拐杖糖和2支柱形蜡烛；客厅地面有3个礼盒和圣诞树。厨房里有一个嵌在落地高柜中的黑色烤箱和一台白色落地式冰箱，二者相邻。

目标：把花环与2根糖放到同一沙发，另一根糖与2支蜡烛放到餐厅桌上，礼盒移到圣诞树旁。

## 详细操作命令

1. 在客厅选定一张沙发，在餐厅选定一张桌子。
2. 从客厅藤篮里拿起花环。
3. 从客厅藤篮里拿起拐杖糖1。
4. 把花环放到选定的客厅沙发上，松开并确认放稳。
5. 把拐杖糖1放到放有花环的同一张沙发上，松开并确认放稳。
6. 从客厅藤篮里拿起拐杖糖2。
7. 从客厅藤篮里拿起拐杖糖3。
8. 把拐杖糖2放到放有花环的同一张沙发上，松开并确认放稳。
9. 拿着拐杖糖3前往餐厅选定的桌子旁。
10. 把拐杖糖3放到选定的餐厅桌面上，松开并确认放稳。
11. 从客厅藤篮里拿起柱形蜡烛1。
12. 从客厅藤篮里拿起柱形蜡烛2。
13. 拿着柱形蜡烛1和柱形蜡烛2前往餐厅选定的桌子旁。
14. 把柱形蜡烛1放到选定的同一张餐厅桌面上，松开并确认放稳。
15. 把柱形蜡烛2放到选定的同一张餐厅桌面上，松开并确认放稳。
16. 从客厅地面拿起礼盒1。
17. 从客厅地面拿起礼盒2。
18. 把礼盒1放到客厅圣诞树下方或紧邻树的地面上，松开并确认放稳。
19. 把礼盒2放到客厅圣诞树下方或紧邻树的地面上，松开并确认放稳。
20. 从客厅地面拿起礼盒3。
21. 把礼盒3放到客厅圣诞树下方或紧邻树的地面上，松开并确认放稳。

## 完成检查

- 花环和2根拐杖糖在同一张客厅沙发上；另1根糖在餐厅桌上。
- 2支柱形蜡烛在同一张餐厅桌上。
- 3个礼盒均位于圣诞树下方、旁边或与树接触。

## 原始任务描述

> In the living room, take the wreath, three candy canes, and two pillar candles out of the wicker basket. Place the wreath and two of the candy canes on the same living-room sofa. Put the remaining candy cane on top of a dining-room table. Put both pillar candles together on top of one dining-room table (they can share the same table). Finally, place all three gift boxes under or right next to the Christmas tree in the living room.

## 来源与适用范围

- [训练集原始描述](../assets/tasks/tasks.jsonl)：`task_index=9`，第10行。
- [本地正式任务定义](../assets/tasks/activity_definitions/putting_up_Christmas_decorations_inside/problem0.bddl)：核对对象、初始关系和目标。
- 本任务已有原始文字描述，无需观看训练 demo 补写；上述步骤是据此整理的一条操作顺序。
- 同类物体后的数字用于对应和区分对象；实际操作时按所列起点辨认物体。导航路线、抓取位置和加热时长随当前场景确定。
- 打开后再取放；每次放置后松开并确认物体落稳。清洁、加热和切割按目标状态检查完成。

