
################################################################################
#  DIRECT TRACE of TiledCopy::tidfrg_D + tile2thrfrg
#  (calling real instrumented code in copy_atom.hpp)
#  Data types from sgemm_sm80.cu  TN path
################################################################################

--- TiledCopy copyA ---
TiledCopy
  Tiler_MN:       (_16,_64)
  TiledLayout_TV: ((_8,_16),_8):((_128,_1),_16)
Copy_Atom
  ThrID:        _1:_0
  ValLayoutSrc: (_1,_8):(_0,_1)
  ValLayoutDst: (_1,_8):(_0,_1)
  ValLayoutRef: (_1,_8):(_0,_1)
  ValueType:    16b

--- Input layout (sA, smem A) ---
  shape: (_128,_64,_3)
  layout: (_128,_64,_3):(_1,_128,_8192)

>>> Calling copyA.tidfrg_D_debug_print(sA_layout) ...

  ================================================================
  tidfrg_D  TRACE
  ================================================================

  [TiledCopy params]
    Tiler_MN:       (_16,_64)
    TiledLayout_TV: ((_8,_16),_8):((_128,_1),_16)
    AtomNumThr:     _1
    AtomNumVal:     _8
    AtomLayoutRef:  (_1,_8):(_0,_1)
    AtomLayoutDst:  (_1,_8):(_0,_1)

  [INPUT] dtensor:
    shape: (_128,_64,_3)
    full:  (_128,_64,_3):(_1,_128,_8192)

  [STEP 1] zipped_divide(dtensor, Tiler_MN{})
    shape: ((_16,_64),(_8,_1,_3))
    full:  ((_16,_64),(_8,_1,_3)):((_1,_128),(_16,_0,_8192))
	**总结：数据按照Tiler_MN格式重新排布**

  [ref2dst = right_inverse(AtomLayoutRef).compose(AtomLayoutDst)]
    ref2dst: (_1,_8):(_0,_1)

  >>> Calling tile2thrfrg_debug_print ...

    ╔══════════════════════════════════════════════════════════╗
    ║  tile2thrfrg  TRACE                                     ║
    ╚══════════════════════════════════════════════════════════╝

    [tile2thrfrg INPUT] tensor (from zipped_divide):
      shape: ((_16,_64),(_8,_1,_3))
      full:  ((_16,_64),(_8,_1,_3)):((_1,_128),(_16,_0,_8192))

    [tile2thrfrg INPUT] ref2trg:
      (_1,_8):(_0,_1)

    [STEP A] atom_layout_TV = zipped_divide(TiledLayout_TV, 
                           make_shape(AtomNumThr, AtomNumVal))
      TiledLayout_TV: ((_8,_16),_8):((_128,_1),_16)
      AtomNumThr:     _1
      AtomNumVal:     _8
      -> atom_layout_TV shape: ((_1,_8),((_8,_16),_1))
      -> atom_layout_TV full:  ((_1,_8),((_8,_16),_1)):((_0,_16),((_128,_1),_0))
      [ ((atom_tid,atom_val),(rest_tid,rest_val)) -> (M,N) coord ]

**STEP A总结：将TiledLayout_TV按照Atom排布, mode0为Atom的(tid, val)

    [STEP B] trg_layout_TV = atom_layout_TV.compose(ref2trg, _)
      -> trg_layout_TV shape: ((_1,_8),((_8,_16),_1))
      -> trg_layout_TV full:  ((_1,_8),((_8,_16),_1)):((_0,_16),((_128,_1),_0))
      [ ((trg_tid,trg_val),(rest_tid,rest_val)) -> (M,N) coord ]
**STEP B总结：映射到目标ref的tid, val维度空间。 统一DST， SRC空间

    [STEP C] thrval2mn = coalesce(zip(trg_layout_TV), Shape<_1,Shape<_1,_1>>{})
      zip flattens: ((trg_tid,rest_tid),(trg_val,rest_val)) -> (M,N)
      coalesce: normalizes the layout
      -> thrval2mn shape: ((_8,_16),(_8,_1))
      -> thrval2mn full:  ((_8,_16),(_8,_1)):((_128,_1),(_16,_0))
      [ ((trg_tid,rest_tid),(trg_val,rest_val)) -> (M,N) coord ]
**STEP C总结：zip一下，将线程id放到mode0，val放到mode1

    [STEP D] tv_tensor = tensor.compose(thrval2mn, _)
      -> tv_tensor shape: (((_8,_16),(_8,_1)),(_8,_1,_3))
      -> tv_tensor full:  (((_8,_16),(_8,_1)),(_8,_1,_3)):(((_1024,_1),(_128,_0)),(_16,_0,_8192))
      [ ((thrid,val),(RestM,RestN,...)) ]
**STEP D总结：将tensor第一维度tiled_mn用tid，val表示，第二维度不做处理

    [STEP E] tv_tensor(make_coord(_,_), _)  [UNFURL]
      -> result shape: ((_8,_16),(_8,_1),(_8,_1,_3))
      -> result full:  ((_8,_16),(_8,_1),(_8,_1,_3)):((_1024,_1),(_128,_0),(_16,_0,_8192))
      [ (Thr,(FrgV,FrgX),(RestM,RestN,...)) ]

    ╔══════════════════════════════════════════════════════════╗
    ║  tile2thrfrg TRACE COMPLETE                             ║
    ╚══════════════════════════════════════════════════════════╝
  <<< Returned from tile2thrfrg_debug_print

  ================================================================
  tidfrg_D TRACE COMPLETE
  ================================================================

<<< Returned from tidfrg_D_debug_print()

================================================================================
  BONUS: partition_D for thread 0
================================================================================

Thread 0 partition_D result shape: ((_8,_1),_8,_1,_3)
Thread 0 partition_D result layout: ((_8,_1),_8,_1,_3):((_128,_0),_16,_0,_8192)

  Base offset (from identity-data tensor, v=M=K=pipe=0):
    Thread 0:  smem[0]
    Thread 16: smem[2]
    => Thread 16 starts 8 later = one val-stripe offset in M

  First 8 elements for Thread 0:
  CPY_v    CPY_M    CPY_K    -> smem_idx
  0        0        0        -> 0
  1        0        0        -> 128
  2        0        0        -> 256
  3        0        0        -> 384
  4        0        0        -> 512
  5        0        0        -> 640
  6        0        0        -> 768
  7        0        0        -> 896

  First 4 elements for Thread 16:
  CPY_v    CPY_M    CPY_K    -> smem_idx
  0        0        0        -> 2
  1        0        0        -> 130
  2        0        0        -> 258
  3        0        0        -> 386

################################################################################
#  DONE — All trace output printed from INSIDE copy_atom.hpp
################################################################################