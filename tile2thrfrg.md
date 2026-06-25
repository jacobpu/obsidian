![[Pasted image 20260624155456.png]]
以tidfrg_D为例，解析tile2thrfrg


[[ldmatrix]]
right_inverse(AtomLayoutRef{}).compose(AtomLayoutDst{}
**将Dst layout同步到Ref空间**, 即(dst_thr, dst_val) -> (ref_thr, ref_val)
ref可能是dst也可能是src，总之将dst, src都统一到ref空间

![[Pasted image 20260624155807.png]]
zipped_divide一个单纯的shape，其实就是将TiledLayout_TV进行简单的分块，不会修改原始layout数据的布局。
第一个维度变成Atom处理的数据规模，第二维度为tile中Atom处理数据的排布


![[Pasted image 20260624160017.png]]
ref2trg =>> (dst_thr, dst_val) -> (ref_thr, ref_val)
对第一维度，也就是Atom处理数据的规模，进行compose，保留第二维度不变
其