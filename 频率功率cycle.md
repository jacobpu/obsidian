**gpu中有多个clock domain**，比如说sm，L2, hbm
[Gpu__cycles_active vs. sm__cycles_active.max - Developer Tools / Nsight Compute - NVIDIA Developer Forums](https://forums.developer.nvidia.com/t/gpu-cycles-active-vs-sm-cycles-active-max/283597)

The gpu__ metrics are not in the same clock domain as the sm__ metrics. gpc__, tpc__, sm__, smsp__, l1tex__, and gcc__ are all in the same clock domain. This means the __elapsed_cycles.avg will be the same or approximately the same (if collected in multiple passes there may be a difference).

elapsed cycle / freq(cycle/s) = duration
一般使用sm的作为计算

active cycle仅表示sm至少有一个warp reside的cycle数， 如果active cycle低，可能说明occupancy低，或者程序布局不行cycle都stall了

**似乎hbm或者说L2的功耗太高，也会让sm降频，保证功耗整体一致？**
**待研究**


power/频率
[Optimize Data Center Efficiency for AI and HPC Workloads with Power Profiles | NVIDIA Technical Blog](https://developer.nvidia.com/blog/optimize-data-center-efficiency-for-ai-and-hpc-workloads-with-power-profiles/)

[AI效率墙：为什么堆GPU不再带来线性性能提升 - CSDN文库](https://wenku.csdn.net/column/9ooxw6btfpp)