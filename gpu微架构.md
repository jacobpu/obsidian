![[Pasted image 20260702115827.png]]
发射后的stall和计算单元的关联

因为turing一个区只有16个core，所以如果需要计算一个warp32线程，需要分为2两个cycle执行，那么同warp，如果连续两个指令都需要使用相同的计算单元，那么需要stall 2 cycle，确保上一条指令成功执行完毕

同理LDG这些访存pipe也是，一个partition只有8个unit，所以32个线程需要4个cycle


其实内存系统比较复杂，详细可以查看这里
[(99+ 封私信 / 80 条消息) CUTLASS 笔记 (9)：NCU 性能分析和 Pipelining - 知乎](https://zhuanlan.zhihu.com/p/2044094637862819756)
![[Pasted image 20260703141324.png]]




throttle理解：


各种stall也可也参考上述链接

![[Pasted image 20260703141354.png]]




![[Pasted image 20260703155827.png]]



![[Pasted image 20260703155817.png]] 




nivida官方学习视频：
[Requests, Wavefronts, Sectors Metrics: Understanding and Optimizing Memory-Bound Kernels with Nsight Compute S32089 | GTC Digital April 2021 | NVIDIA On-Demand](https://www.nvidia.com/en-us/on-demand/session/gtcspring21-s32089/)