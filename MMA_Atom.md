![[Pasted image 20260616111303.png]]
MMA_Atom继承MMA_Traits，获取MMA_Traits维护的类型以及layout排布
而MMA_Traits中又维护有MMA_Operation，MMA_Operation中维护了mma ptx指令，用于最终的计算[traits](mma_struct)

![[Pasted image 20260616111425.png]]
call将本地指针的父类结构Traits传入mma_unpack,完成tensor core的计算

![[Pasted image 20260616111536.png]]
mma_unpack将Traits还原为MMA_Op(也就是对应架构的struct，例如SM80_16x8x16_F16F16F16F16_TN)
![[Pasted image 20260616145201.png]]


