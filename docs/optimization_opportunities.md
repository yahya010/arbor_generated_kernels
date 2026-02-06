# Arbor GPU Kernel Optimization Opportunities for H100

## 1. Memory Access Patterns
**Current:** Indirection through `node_index[tid]` breaks coalescing
```cuda
double v = params.v[node_index[tid]];  // Scattered reads!
```
**Optimize:** Reorganize data or use shared memory for frequently accessed values

## 2. Math Operations
**Current:** Using `exp()` and `expm1()` - relatively expensive
**Optimize:** 
- Use `__expf()` intrinsics for single precision
- Consider polynomial approximations for critical paths
- H100 has excellent FP64 performance, but FP32 is still 2x faster

## 3. Warp-Level Reductions
**Current:** `reduce_by_key` uses shuffle + atomic
**Location:** `mechanisms/generated/default/*_gpu.cu` line ~104
**Optimize:**
- Use H100's new warp-group features
- Reduce atomic contention with better binning
- Consider cooperative groups

## 4. Occupancy
**Current:** Fixed block size of 128 threads
**Optimize:**
- Profile register usage (likely high due to many temporaries)
- Tune block size for H100's SM (132 SMs!)
- Consider splitting complex kernels

## 5. Data Layout
**Current:** Array-of-Pointers (AoP) for state variables
```cuda
arb_value_type ** restrict state_vars
```
**Optimize:** Structure-of-Arrays (SoA) for better coalescing

## 6. Computation Patterns
**Current:** Each thread computes 3 gates independently
**Optimize:**
- Fuse operations across gates
- Use tensor cores for matrix operations (if applicable)
- Vectorize with float2/float4

## Where to Start:
1. **Profile first:** Use Nsight Compute on the busyring benchmark
2. **Extract `advance_state`** - it's the compute hotspot (90%+ of time)
3. **Focus on memory bandwidth** - likely the bottleneck
4. **Validate results** - compare spike counts with original
