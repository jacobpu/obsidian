global mem中沿着k方向每次计算一个block_k, 计算k次

所以global_mem后缀是k
share memory内部设置了3个pipe，所以tAsA后缀是pipe(3)
**share memory中的pipe就是保存一个global中block**
**设置多个pipes就是为了实现并行，即计算当前tile时，同时拷贝下一个tile的数据**
![[Pasted image 20260627152037.png]]

提前进行async copy ，填充除了最后一个的share memory pipes
![[Pasted image 20260627152456.png]]


**global-》block-》tile**

global：
![[Pasted image 20260627154238.png]]

block:
![[Pasted image 20260627154350.png]]


tile:
![[Pasted image 20260627154410.png|579]]


ga
![[Pasted image 20260627155629.png]]

以上pipe，k都是block层面的数据
再进一步深入到mma，atom层面，每次计算的都是tile层次的数据
所以在每一个block中，进一步for循环计算所有的tile


![[Pasted image 20260627153820.png]]
可以看到for循环遍历k_block，这个block其实就是tile
当计算到当前block数据中最后一个tile的时候，切换tXsA_p的指向，指向新的pipe(就是新的block)


![[Pasted image 20260627154022.png]]
每一次都需要提前拷贝下一个tile数据到寄存器
**tile级别的并行，即下一个tile的数据拷贝与当前tile的计算并行**


![[Pasted image 20260627154100.png]]
**block级别的并行：当计算第一个tile的时候，提前拷贝下一个block数据到share_mem的某一个pipe中，实现后续for循环计算tiles的时候，同时cp async block数据**

注意share mem的pipe 除了最后一个 在之前已经提前cp async了



![[Pasted image 20260627154553.png]]
gemm计算