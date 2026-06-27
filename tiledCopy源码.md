### make_tiled_copy
#### 使用
![[Pasted image 20260623091718.png]]
uint128_t表示Copy_Atom一次读取128bit数据(单线程)
#### 源码
![[Pasted image 20260623091607.png]]
layout_mn： raked_product
其实就是普通的product，不过是将乘法的后者-val_layout，放到每一个mode的前面， 也就是可以理解为val_layout是tile， thr_layout是以tile为基础的的layout

layout_tv: 待研究

### TiledCopy
类似与TiledMMA
继承Copy_Atom，Copy_Atom提供Atom单元拷贝能力
TiledCopy进一步基于Copy_Atom提供更复杂的数据拷贝能力
![[Pasted image 20260623093315.png]]

#### tidfrg_S
![[Pasted image 20260623093709.png]]
right_inverse(AtomLayoutRef{}).compose(AtomLayoutSrc{}
**这一段其实就是将Src layout同步到Ref空间**
[[tidfrg_D]]

#### tidfrg_D
**将Dst layout同步到Ref空间**
![[Pasted image 20260623103842.png]]


[(99+ 封私信 / 80 条消息) CUTLASS 笔记 (4)：Tiled Copy - 知乎](https://zhuanlan.zhihu.com/p/1968745447741972494)
![[Pasted image 20260623103815.png]]


#### tile2thrfrg

![[Pasted image 20260623110710.png]]

首先zipped_divide将TiledLayout_TV拆分为Atom数据的排布组合
然后针对第一个mode(Atom数据)， 进一步使用ref的layout表示


#### get_slice：
通过get_slice获取ThrCopy对象
![[Pasted image 20260623094538.png]]


### ThrCopy
本质上ThrCopy就是维护了一个TiledCopy以及ThrIdx(线程号)
通过ThrIdx获取对应的TiledCopy中的数据

![[Pasted image 20260623094509.png]]
partition_S:
本质上就是调用TileCopy的tidfrg_S然后获取其中thr_idx_的内容返回


**atom的拷贝是如何引入的，上述接口只是在对数据进行拆分，没有实际考虑atom中的映射等，需要继续深入研究**