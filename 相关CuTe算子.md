
logical_divide
![[Pasted image 20260615162839.png]]

local_tile
![[Pasted image 20260615152713.png]]

![[Pasted image 20260615152732.png]]



local_partition
![[Pasted image 20260615154141.png]]

![[Pasted image 20260615154203.png]]


#### 对比
inner_parition, outer_partition的本质都是先使用zipped_partition
区别就是inner_partition是在rank1上找到对应的Coord，获取整个rank0.也就是说获取整个Coord对应的tile的数据
而outer_partition实在rank0上找到对应的coord位置，获取所有的rank1. 也就是说获取所有tile中的某些数据。


zip
![[Pasted image 20260623111516.png]]


coalesce
![[Pasted image 20260623111629.png]]

解包
![[Pasted image 20260623111730.png]]