# 049 制作披萨

官方任务 ID：`49`；任务名：`make_pizza`。

## 场景与目标

起始情况：厨房烤盘上已有披萨面团；冰箱内3个保鲜盒分别装有碎奶酪、2个蘑菇和4片意式辣香肠；甜洋葱在砧板上。

目标：切好蘑菇和洋葱，将奶酪、香肠、半蘑菇和洋葱丁铺到面团上，烤成披萨并留在烤盘上。

## 详细操作命令

1. 打开厨房冰箱，找到装有奶酪、蘑菇和香肠的3个保鲜盒。
2. 从冰箱里拿起装碎奶酪的保鲜盒。
3. 从冰箱里拿起装2个蘑菇的保鲜盒。
4. 把装碎奶酪的保鲜盒放到厨房台面上，松开并确认放稳。
5. 把装2个蘑菇的保鲜盒放到厨房台面上，松开并确认放稳。
6. 从冰箱里拿起装4片意式辣香肠的保鲜盒。
7. 把装4片意式辣香肠的保鲜盒放到厨房台面上，松开并确认放稳。
8. 从厨房台面上拿起切肉刀。
9. 将砧板上的甜洋葱切成洋葱丁，把刀暂放台面，并把洋葱丁移入台面上的碗中暂存。
10. 从蘑菇保鲜盒中取出蘑菇1，放到砧板上。
11. 拿起切肉刀，将蘑菇1切成两半，再把刀暂放台面。
12. 把蘑菇1切出的两半铺到烤盘里的披萨面团上。
13. 从蘑菇保鲜盒中取出蘑菇2，放到砧板上。
14. 拿起切肉刀，将蘑菇2切成两半，再把刀暂放台面。
15. 把蘑菇2切出的两半铺到烤盘里的披萨面团上。
16. 拿起碎奶酪保鲜盒，向烤盘中的披萨面团倾倒奶酪，然后放下保鲜盒。
17. 从香肠保鲜盒里拿起意式辣香肠片1。
18. 从香肠保鲜盒里拿起意式辣香肠片2。
19. 把意式辣香肠片1放到烤盘里的披萨面团上，松开并确认放稳。
20. 把意式辣香肠片2放到烤盘里的披萨面团上，松开并确认放稳。
21. 从香肠保鲜盒里拿起意式辣香肠片3。
22. 从香肠保鲜盒里拿起意式辣香肠片4。
23. 把意式辣香肠片3放到烤盘里的披萨面团上，松开并确认放稳。
24. 把意式辣香肠片4放到烤盘里的披萨面团上，松开并确认放稳。
25. 拿起暂存洋葱丁的碗，把洋葱丁倒到披萨面团上，再放下碗。
26. 打开烤箱门，把装好配料的整只烤盘移入烤箱。
27. 关闭烤箱门，启动烤箱加热。
28. 等待食材和面团转化为完成的披萨。
29. 停止烤箱加热；保持成品披萨由原烤盘承托。

## 完成检查

- 成品披萨已经生成。
- 成品披萨仍在烤盘上。

## 原始任务描述

> Make a pizza on the cookie sheet in the kitchen: take the grated cheese, the four pieces of pepperoni, and the two mushrooms from their tupperware containers in the refrigerator; chop the Vidalia onion on the chopping board with the knife, and also chop the two whole mushrooms in half; top the pizza dough that's already on the cookie sheet with the cheese, pepperoni, halved mushrooms, and chopped onion; bake it in the oven until it becomes a pizza, and leave the finished pizza on the cookie sheet.

## 来源与适用范围

- [训练集原始描述](../assets/tasks/tasks.jsonl)：`task_index=49`，第50行。
- [本地正式任务定义](../assets/tasks/activity_definitions/make_pizza/problem0.bddl)：核对对象、初始关系和目标。
- 本任务已有原始文字描述，无需观看训练 demo 补写；上述步骤是据此整理的一条操作顺序。
- 同类物体后的数字用于对应和区分对象；实际操作时按所列起点辨认物体。导航路线、抓取位置和加热时长随当前场景确定。
- 打开后再取放；每次放置后松开并确认物体落稳。清洁、加热和切割按目标状态检查完成。

