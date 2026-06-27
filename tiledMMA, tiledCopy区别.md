**同：**
1. 基于**atom**  在目标数据上进行操作
由硬件特性决定：比如说mma处理的数据以及排布，ldmatric处理的数据以及排布

2. 使用**tiled**，使用更多线程，更多次重复操作，组成一个**逻辑单元**
像是mma和ldmatric都是基于warp 32个线程来操作的，一个block中存在多个tensor core，可以一次性执行多个mma计算。为了充分利用硬件资源，使用更多的warp(线程）很有必要。同时我们或许希望每一个warp不只是计算一次mma，而是可以循环计算多次(**为什么**)

3. 最后将**thread block**目标数据，通过CuTe进行各种layout的变换，拆分为最
基础atom结构，交由atom完成对应的操作

多级tiling查看这篇文章
[(99+ 封私信 / 80 条消息) CUTLASS 笔记 (3)：Tiled MMA - 知乎](https://zhuanlan.zhihu.com/p/1950555644814946318)


**异**
1. %% tiledMMA中的permutation，直接可以指定tiled处理的数据范围， thr_layout指定有多少个warp并行计算mma atom。 而tiledCopy中也是直接指定tiled处理的数据，LayoutCopy_TV，tiledMN %%
2. 
![[Pasted image 20260624104128.png]]


[[tiledCopy源码]]
[[TiledMMA源码]]
