[(99+ 封私信 / 80 条消息) tensorcore中ldmatrix指令的优势是什么？ - 知乎](https://www.zhihu.com/question/600927104/answer/3029266372)
![[Pasted image 20260623142533.png]]

可以通过**LDS**（**L**oa**D** **S**hared Memory）来实现， 根据图1b的寄存器布局可以看到，由于源数据的不连续性想要通过LDS指令实现16x16-fp16数据从共享内存到寄存器的加载需要**四条LDS.32指令**，每条指令加载其中的8x8-fp16矩阵

NVidia 提供了**LDSM**（**L**oa**D** **M**atrix from **S**hared Memory，ldmatrix的SASS表示）[[3]](https://www.zhihu.com/question/600927104/answer/3029266372#ref_3)指令来实现**一条指令**完成对16x16-fp16矩阵的加载
  

LDS是SIMT体系中的共享内存加载模式，其执行和结果都是**lane oriented**，即lane执行该命令，lane中的私有寄存器接收该结果。但LDSM是Tensor Core体系的共享内存加载模式-协作式加载模式，也就是说该指令是通过warp内的**lane共同参与协作来完成数据的加载，并且该指令写出的寄存器有全局lane写出的能力**


cutlass中对应的实现：
operation
![[Pasted image 20260623143516.png]]

traits
![[Pasted image 20260623143555.png]]


