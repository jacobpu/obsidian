![[Pasted image 20260625212132.png]]

以cutlass-main/examples/cute/tutorial/sgemm_sm80.cu为例，打印每一阶段的输出


模拟输出：
![[Pasted image 20260625212301.png]]


真实输出：
![[Pasted image 20260625214629.png]]



详细输出：
################################################################################
#  DIRECT TRACE of TiledMMA::thrfrg_C  (calling real code in mma_atom.hpp)
#  Data types from sgemm_sm80.cu  TN path
################################################################################

--- TiledMMA summary ---
  MMA Op:       SM80_16x8x16_F16F16F16F16_TN
  TiledMMA:     2x2 atoms in M,N, 1 in K
  Threads:      128
  Tile MxNxK:   32x32x16
  Atom MxNxK:   16x8x16
TiledMMA
  ThrLayoutVMNK:  (_32,_2,_2,_1):(_1,_32,_64,_0)
  PermutationMNK: (_32,_32,_16)
MMA_Atom
  ThrID:      _32:_1
  Shape_MNK:  (_16,_8,_16)
  LayoutA_TV: ((_4,_8),(_2,_2,_2)):((_32,_1),(_16,_8,_128))
  LayoutB_TV: ((_4,_8),(_2,_2)):((_16,_1),(_8,_64))
  LayoutC_TV: ((_4,_8),(_2,_2)):((_32,_1),(_16,_8))


--- Input tensor (gC) ---
  shape: (_128,_128)
  layout: (_128,_128):(_1,_128)

>>> Calling mma.thrfrg_C_debug_print(gC.layout()) ...

══════════════════════════════════════════════════════════════
  thrfrg_C TRACE  (sgemm_sm80.cu  TN path)
══════════════════════════════════════════════════════════════

[INPUT] ctensor:
  shape: (_128,_128)
  full:  (_128,_128):(_1,_128)

[STEP 1] t_tile = make_tile(perm_M, perm_N)
  perm_M = _32
  perm_N = _32
  t_tile = Tile(_32, _32)

[STEP 2] t_tensor = logical_divide(input, t_tile)
  shape: ((_32,_4),(_32,_4))
  full:  ((_32,_4),(_32,_4)):((_1,_32),(_128,_4096))

[STEP 3] c_tile = make_tile(make_layout(atom_M), make_layout(atom_N))
  AtomShape_MNK = (_16,_8,_16)
  atom_M = _16
  atom_N = _8
  c_tile = Tile(layout(16), layout(8))

[STEP 4] c_tensor = zipped_divide(t_tensor, c_tile)
  shape: ((_16,_8),(_8,_16))
  full:  ((_16,_8),(_8,_16)):((_1,_128),(_16,_1024))

[STEP 5] tv_tensor = c_tensor.compose(AtomLayoutC_TV{}, _)
  AtomLayoutC_TV: ((_4,_8),(_2,_2)):((_32,_1),(_16,_8))
  shape: (((_4,_8),(_2,_2)),(_8,_16))
  full:  (((_4,_8),(_2,_2)),(_8,_16)):(((_256,_1),(_128,_8)),(_16,_1024))

[STEP 6] thr_tile = make_tile(_, make_tile(layout(thrM), layout(thrN)))
  thr_layout_vmnk_: (_32,_2,_2,_1):(_1,_32,_64,_0)
  thrM = _2, thrN = _2

[STEP 7] thr_tensor = zipped_divide(tv_tensor, thr_tile)
  shape: (((_4,_8),(_2,_2)),((_2,_2),(_4,_8)))
  full:  (((_4,_8),(_2,_2)),((_2,_2),(_4,_8))):(((_256,_1),(_16,_1024)),((_128,_8),(_32,_2048)))

══════════════════════════════════════════════════════════════
  thrfrg_C TRACE COMPLETE  (returning to caller)
══════════════════════════════════════════════════════════════

<<< Returned from thrfrg_C_debug_print()

================================================================================
  BONUS: partition_C for thread 0  (end-to-end demo)
================================================================================

Thread 0  (ThrV,ThrM,ThrN,ThrK) = (0,0,0,_0)
partition_C result shape: ((_2,_2),_4,_8)
partition_C result layout: ((_2,_2),_4,_8):((_128,_8),_32,_2048)

Base offset for Thread 0:  0  (M=0, N=0)
Base offset for Thread 32: 16  (M=16, N=0)

First 8 elements mapped to Thread 0:
  FrgV     M_sub    N_sub    M_global     N_global    
  ------   ------   ------   ------       ------      
  0        0        0        M=0           N=0          
  0        0        1        M=0           N=16         
  0        0        2        M=0           N=32         
  0        0        3        M=0           N=48         
  0        0        4        M=0           N=64         
  0        0        5        M=0           N=80         
  0        0        6        M=0           N=96         
  0        0        7        M=0           N=112        

Thread 32 (ThrV,ThrM,ThrN,ThrK) = (0,1,0,_0)
Base offset for Thread 32: 16  (M=16, N=0)
First 4 elements mapped to Thread 32:
  FrgV     M_sub    N_sub    M_global     N_global    
  ------   ------   ------   ------       ------      
  0        0        0        M=16          N=0          
  0        0        1        M=16          N=16         
  0        0        2        M=16          N=32         
  0        0        3        M=16          N=48         
  => Thread 32 handles M-atom index 1 (ThrM=1), same N positions

################################################################################
#  DONE — All trace output above was printed from INSIDE mma_atom.hpp
################################################################################