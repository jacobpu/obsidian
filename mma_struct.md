![[Pasted image 20260616101431.png]]

这个struct维护了一个mma的ptx指令。通过这个ptx指令调用tensor core。同时维护了每个线程需要维护的寄存器的信息


MMA_Traits
![[Pasted image 20260616145048.png]]

根据架构特异化模板类
![[Pasted image 20260616110720.png]]
定义了A,B,C,D的数据类型，以及线程读取寄存器数据的排布。
线程根据这个排布读取对应A,B,C,D中的寄存器。 比如说根据这个排布的x,y。 得到的结果就是layout中的下标。 详情可以查看CuTe官方文档


