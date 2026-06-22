**examples\cute\tutorial\sgemm_1.cu**

这是一个使用CuTe的基础案例，基本上包含了使用CuTe拆分数据给每一个线程的流程

#### 输入数据：
m=5120, n=5120, k=4096

#### 分块数据（每个block计算的gemm）：
![[Pasted image 20260615143318.png]]


#### 数据的布局及线程的分布：
![[Pasted image 20260615143521.png]]

##### 矩阵计算公式
D = A * B + C， 后续的内存定义都会采用A, B, C命名

##### share_memory
计算gemm，需要先将数据放到share_memory中方便重复利用。定义sA, sB, sC

##### 寄存器布局
最后计算的时候需要加载到寄存器上，所以定义tA, tB, tC layout将share memory加载到对应的寄存器上


##### block，线程布局
m(5120)， n(5120), 拆分为(5120/128, 5120/128) 个block(128, 128)
每个block内部有16 * 16 = 256个线程


#### 数据范围划分
这一步主要是计算block数据，以及thread的数据的布局

##### 找到block对应的显存上的数据
![[Pasted image 20260615152505.png]]
**local_tile**内部其实就是zipped_divide,通过mA zipped_divide cta_tiler, 将数据拆分为多个部分，然后根据cta_coord取出对应的部分。 这一部分就是当前block需要的
拿A举例，原始数据是(M，K), cta_tiler是(bm, bk)，我们需要获取(blockIdx.x, _ ）即第blockIdx.x个块的所有K（因为我们没有在K轴上进行拆分）
所以最终的结果是(bm, bk, k). bk * k = K


##### 拆分global数据，share memory数据到寄存器
![[Pasted image 20260615154022.png]]

![[Pasted image 20260615165215.png]]


**local_partition**
gA就是我们刚刚获取到当前block需要处理的所有数据(bm, bk, k)=》(128, 8, 4096/8)
tA寄存器数据 (32, 8)
local_partition本质上就是outer_partition,参见[CuTe算子](相关CuTe算子) 
结果layout的shape((32, 8), (128/32, 4096/8)
一共有256个线程，所以相关每个线程从(32,8)的数据中根据threadIdx.x加载一个数据， 然后需要加载 128 / 32  * 4096/8 个. 
THR_M=128/32 = 4
THR_k = 8 / 8 = 1
k = 4096 / 8 =512

其实前面这些都是在操作tensor内部的指针，也就是说寄存器上并没有维护真实的数据，而是维护了只想hbm和share_mem中的指针以及布局，通过这个去访问真实的数据

![[Pasted image 20260615165405.png]]
**make_tensor_like**才是真实的在寄存器中开辟一块空间用户维护最终的计算结果



#### 内存拷贝以及计算
得到数据的布局之后，就可以真正的开始拷贝数据，并且完成计算

![[Pasted image 20260615165521.png]]

每次拷贝THR_M， THR_K到share_mem
最后使用gemm完成计算，将结果写入tCrC


这里的gemm其实没有调用tensor core。这个案例是一个简单的gemm。
![[Pasted image 20260615172056.png]]
这里会创建一个通用的MMA_Atom来计算


