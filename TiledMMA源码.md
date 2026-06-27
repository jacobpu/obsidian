![[Pasted image 20260616150235.png]]
TiledMMA继承MMA_Atom, 拓展了一些功能，主要是负责数据的排布，可以看到继承了MMA_Atom中Traits部分的各种layout

**ThrLayoutVMNK**
AtomThrID是Atom中逻辑线程和物理线程的映射关系
AtomLayoutMNK是MNK中以Atom为tile的layout
![[Pasted image 20260616151545.png]]
tiled_product就是zipped_product然后将第二维度展开


![[Pasted image 20260617103037.png]]
根据映射，按照线程，数据排布重新组织数据[[thrfrg_C]]

tiledMMA通过get_slice构造一个ThrMMA
![[Pasted image 20260626112731.png]]
传入threadIdx.x， 转化为coord
![[Pasted image 20260626112629.png]]


## ThrMMA
![[Pasted image 20260626111416.png]]
rank<1,1>表示嵌套，即mode1内部的mode1的rank
mode0->thr_vmn
mode1内部的mode0 -> _
mode1内部的mode1 -> _ repeat<rank<1,1>(_ ) 其实就是保留所有
**最后返回的当前线程对应的所有内容**