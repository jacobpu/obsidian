[Questions about MIO, LSU, L1/SMEM, and Instruction Dispatch on SM80+ Architectures - Developer Tools / Nsight Compute - NVIDIA Developer Forums](https://forums.developer.nvidia.com/t/questions-about-mio-lsu-l1-smem-and-instruction-dispatch-on-sm80-architectures/346532)

![[Pasted image 20260713112817.png]]
总体来说分为3类，
**一类**是固定延时的pipelines，主要是计算相关的内容alu ,fma，这一类就不需要经过mio
**shared:** tensor core

**二类三类**都是和内存相关的，就需要经过mio，而且这些pipeline是sm之间共享的，所以不同的sub-partition之间要经过裁断才能够使用
![[Pasted image 20260713113014.png]]

|      |                                                                                                                                                                                                                              |
| ---- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `xu` | Transcendental and Data Type Conversion Unit. The XU pipeline is responsible for special functions such as sin, cos, and reciprocal square root. It is also responsible for int-to-float, and float-to-int type conversions. |

**sub-partition:**
sub-partition有自己独立的计算单元，这一部分是sub-partition内部shared

**mio的角色**
MIO is a generic dispatch unit feeding data from SM sub-partitions into arbiters for shared pipelines for L1TEX (LSU and TEX) as well as other shared units such as IDC (Index Constant Cache) and CBU (Control Branch Unit).


**throttle：**
![[Pasted image 20260713113733.png]]

有独立tex_throttle,  LG throttle， 其他的都被认为是mio_throttle



**difference： mio queue, lsu queue， mio throttle, lg throttle**
[What's the difference between MIO and LSU instruction queue in Volta architecture? - CUDA / CUDA Programming and Performance - NVIDIA Developer Forums](https://forums.developer.nvidia.com/t/whats-the-difference-between-mio-and-lsu-instruction-queue-in-volta-architecture/124749)

lg throttle其实是给local, global instruction画了一个水位线，如果lg的instruction太多了，就会stall warp的local, global instruction, 避免这些instruction将整个L1, L2的硬件资源消耗殆尽，让share mem这种快速执行的instruction可以正常执行

share mem instruction和lg instruction共享部分的pipeline


课程
[Requests, Wavefronts, Sectors Metrics: Understanding and Optimizing Memory-Bound Kernels with Nsight Compute S32089 | GTC Digital April 2021 | NVIDIA On-Demand](https://www.nvidia.com/en-us/on-demand/session/gtcspring21-s32089/)