**examples\cute\tutorial\sgemm_2.cu**

计算数据以及计算逻辑与[[CuTe_GEMM原始案例]]一致，只是使用了tiledMMA[[TiledMMA源码]]， tiledCopy[[tiledcopy使用]]封装

### 1 获取global block memory
#### 1.1定义block
由于一个sm上存在多个tensor core，所以在设计block时会分配整数倍 单次MMA计算能够处理的数据，充分利用多个tensor core的资源

#### 1.2定位block
根据当前blockIdx的值，使用local_tile[[相关CuTe算子]]从global memory中找到对应的block
![[Pasted image 20260622165235.png]]

### 2 memory_thread映射
#### 2.1 tiledMMA定义
![[Pasted image 20260622165722.png]]
一共16x16个线程
####  2.2 tileCopy定义
一共32x8线程 每个线程读取1个数据
![[Pasted image 20260622165552.png|585]]

####  2.3 使用tiledCopy快速完成映射![[Pasted image 20260622165417.png]]


#### 2.4 使用tiledMMA完成数据到线程寄存器的映射
![[Pasted image 20260622170008.png]]


#### 2.5 数据拷贝/流水线
##### 2.5.1 提前拷贝global memory的k_tile=0的数据到寄存器
![[Pasted image 20260622170055.png]]

##### 2.5.2 循环计算所有的k_tile
**使用了一个二阶的流水线，将gemm计算和内存拷贝结合**
1. 首先将寄存器数据拷贝到share mem中，这样tCsA, tCsB就有对应的值，可以完成gemm的计算
2. 同时拷贝下一个k_tile即(k_tile_next)数据到寄存器上，为下一步计算做好准备
![[Pasted image 20260622170152.png]]