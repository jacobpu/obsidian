tiler表示某个空间
cosize(tiler): 表示tiler可以访问index空间， 值空间
size(layout) * cosize(tiler): m * n * cosize,  该空间扩张m * n倍
complement: 该空间需要多少个layout A才能填充-》layout B
composition: 这些个layout B，如何用tiler表示

是否可以理解为本来这个layoutB就是用tiler表示
然后呢 layoutB需要product一个layoutA，得到一个总的空间 (layoutB, layoutA)


layout2， tile（2， 2）： （2，6） 取内部4个点， cosize=9

| 1   |     | 1   |
| --- | --- | --- |
|     |     |     |
| 1   |     | 1   |
**图1**


现在使用layout2和另一个layout1 （2， 2）组成更大的layout_3
（layout2，layout1）

| 1   |     | 1   |     |     |     |
| --- | --- | --- | --- | --- | --- |
|     |     |     |     |     |     |
| 1   |     | 1   |     |     |     |
|     |     |     |     |     |     |
|     |     |     |     |     |     |
|     |     |     |     |     |     |

**图2**

tile也更新为tile_new，以同样的模式在layout3中取值，结果如下

| 1   |     | 1   | 1   |     | 1   |
| --- | --- | --- | --- | --- | --- |
|     |     |     |     |     |     |
| 1   |     | 1   | 1   |     | 1   |
| 1   |     | 1   | 1   |     | 1   |
|     |     |     |     |     |     |
| 1   |     | 1   | 1   |     | 1   |
**图3**

layout3的index空间为 cosize(tile) * size(layout1) = 9 * 4 = 36, 也就是layout3的index值个数

complement(layout1,  36) 就是layout2 ， **如果layout1合适的话**
composition(layout2, tiler) 就是图1中的4个‘1’位置节点

(layout1, composition(...) ) 如果转置一下即(composition(...), layout1) 就是**图3**的结果


**总结：**
**tile**的作用是在某一个layout中抽选出特定排布的值，tile值域扩张开的空间，假设为layout2.
现在layout2进一步扩张，扩张**layout1** size倍
即(layout2, layout1)得到总空间layout3

对应的tile取值也随之扩张，这个结果的转置就是logical_product



因为complement(layout1, 36) 不一定是layout2
**这是站在layout合理，而tile不合理的场景下的理解**


