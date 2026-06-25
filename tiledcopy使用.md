## 关键layout的作用

[(99+ 封私信 / 80 条消息) CUTLASS CuTe GEMM细节分析（二）——TiledCopy与cp.async - 知乎](https://zhuanlan.zhihu.com/p/703560147)
![[Pasted image 20260622140658.png]]

**Tiler_MN： 代表TiledCopy执行一次copy时，操作的Src/Dst Tensor的Shape，也就是说，Src/Dst Tensor的Shape是Tiler_MN即可，TiledCopy并不会对Stride做强制的要求。**


**TiledLayout_TV所表达的含义为：给定一个Thread的ID，以及这个Thread所负责的Tensor分块中某个元素的坐标，返回这个元素在Tiled_MN中的坐标。**


文中还提到了连续性的分析，详情可以查看链接


## 搬运逻辑
[(99+ 封私信 / 80 条消息) cute tiledCopy、tiledMMA之TV layout - 知乎](https://zhuanlan.zhihu.com/p/1975631734021321133)

### tiledCopy数据内容
![[Pasted image 20260622150716.png]]


### local_tile获取当前block需要获取的global mem空间

![[Pasted image 20260622144759.png]]



### partition获取每个线程需要拷贝的数据
#### 数据分布情况
gA shape: (128, 32, 8)
TileMN: (32, 32)

![[Pasted image 20260622145002.png]]

#### 首先先将gA拆分为多个TileMN
本质上也是使用**local_tile**， 进一步拆分
![[Pasted image 20260622145150.png]]

#### 其次将TileMN拆分为线程数据
**TiledLayout_TV** 定义了每一个线程的每一个读取内存的地址
根据TiledLayout_TV，将TileMN拆分， warp中每一个线程加载各自对应的数据
本质上使用的是**local_partition**

即 gA：((32, 32), (4,1), 8) local_partition  
结果： **在32，32的TileMN中每个线程读取8个数据， 在M方向重复4次， K方向重复一次，但是一共有8个K**

![[Pasted image 20260622150228.png]]
![[Pasted image 20260622150243.png]]



**细节：**
核心原因是 gmem→smem 的**拷贝模式（TiledCopy）必须和数据的连续维对齐** ，才能做到合并访问（coalesced）和向量化加载：
这里的TiledCopy的线程是行优先， 而A的数据也是行优先，所以线程可以使用uint128读取连续的128字节


## 总结：
总而言之，tiledCopy维护了一个单元的数据拷贝，以及(thrd, val)映射。 tiledCopy会将目标数据拆分为多个单元数据结构，然后针对没有给单元数据，根据(thrd, val)映射，将拷贝任务拆分给warp内部的各个线程