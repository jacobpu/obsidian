![[Pasted image 20260618110758.png]]

[(99+ 封私信 / 80 条消息) cute 之 简单GEMM实现 - 知乎](https://zhuanlan.zhihu.com/p/667521327)
BLAS的读取习惯(column major)和深度学习的读取习惯(row major)不一致
所以深度学习在尝试调用BLAS类时需要做一定的转置处理，如上所示，对结果进行转置即trans(D) = trans(B) trans(A)

然后根据注释可以发现深度学习的输入B正好和blas中B的规格一致，(k,n) col Maj
于是照着公式传入trans(B)即可

但是A却不一致
BLAS: A(m,k) col Maj
深度学习：A(m,k) row Maj

**这些数据的排布只是逻辑上的排布，真实的数据就是一个一维度的数组**
**所以深度学习 A(m, k) row Maj的数据传入给BLAS， BLAS会按照col Maj自动解读为(k, m) ， 而(k, m) col Maj， 正好就是BLAS对于trans(A)的要求。 所以A就不需要转置。** 


转置：行->列， 列->行
maj: 优先读取行/列

所以依次转置，可以等价为maj的切换


这只是blas的要求，**在cutlass或者说mma中并没有这个要求**