实际上，在 CuTe 中有一个隐含的假设：**映射 f 一定是恒等映射**。也就是说，**参与 copy 运算的 src 和 dst，在相同的坐标下一定对应着同一个数据**
所以不会采用如下的操作
![[Pasted image 20260621213033.png]]

而是直接修改dst排布，使用c**omposition引入逻辑抽象**，使用dst'
![[Pasted image 20260621213006.png]]

比如说这个f可以是倒叙，移位等各种操作，也可以是[[layout_Mapping]]中提到的C_layout这个线程寄存器读取的排布


**注意使用copy，必须要相同的坐标下对应的是同一个数据！**

比如说我现在希望从hbm中拷贝数据到share memory里，现在有两份layout，一份是hbm上的layout: src_tv， 一份是share memory上的layout: dst_tv。

可以确保通过tv完成拷贝： src(**src_tv(t, v)**) = dst(**dst_tv(t,v)**)
但是使用copy时，我们需要保证**下标相同** ： **src_tv(t,v) = dst_tv(t,v)**


**TiledCopy的处理**
![[Pasted image 20260621215136.png]]
引入S, D使得src_tv(t,v)于dst_tv(t,v)之间互相完成映射

同时引入R，R表示S或者D
![[Pasted image 20260621215255.png]]

![[Pasted image 20260621215331.png]]

**本质上来说就是先让(src_t, src_v) 以及 （dst_t, dst_v)都先转换为ID，最后根据R_inverse(ID), 转化为src或者dst的空间**

![[Pasted image 20260621215458.png]]

代码中的具体实现：
![[Pasted image 20260621215507.png]]

疑问： 这里直接定义明确了SrcLayout， DstLayout这是为什么，难道Src和Dst的排布是提前就可以确认的吗？