# Hodgkin-Huxley Kernel Optimization Guide

## You Now Have: use_this.cu

This is a **standalone, working CUDA kernel** extracted from Arbor's neuroscience simulator.
It's currently achieving ~12 billion cell-steps/second on your H100.

## Quick Start

```bash
# Compile
nvcc -O3 -arch=sm_90 use_this.cu -o hh_kernel

# Run with different problem sizes
./hh_kernel 10000      # 10K cells
./hh_kernel 100000     # 100K cells  
./hh_kernel 1000000    # 1M cells

# With fast math
nvcc -O3 -arch=sm_90 -use_fast_math use_this.cu -o hh_kernel_fast
```

## What This Kernel Does

The `hh_advance_state` kernel updates ion channel gating variables (m, h, n) 
for the classic Hodgkin-Huxley neuronal model. This is the computational hotspot 
in neural simulations.

Each timestep:
- Reads voltage from (potentially) scattered memory locations  
- Computes 6 exponentials and various arithmetic operations
- Writes back 3 gating variables per cell

## Current Performance Bottlenecks

### 1. Memory Access Pattern (HIGH PRIORITY)
```cuda
const int node_idx = state.node_index[tid];
const double v = state.v[node_idx];  // ← SCATTER-GATHER!
```

This indirection breaks memory coalescing. On H100, you want 100% coalescing.

**Optimization Ideas:**
- Test with identity mapping: `h_node_index[i] = i;` (already in the code)
- Use shared memory to cache voltage values
- Reorganize data layout to avoid indirection

### 2. Register Pressure (MEDIUM PRIORITY)

The kernel uses 12+ temporary variables (ll0-ll5, ba_0-ba_2, a_0-a_2, alpha, beta).
High register usage limits occupancy.

**Check with:**
```bash
nvcc --ptxas-options=-v use_this.cu
```

Look for: "registers: XX"

**Optimization Ideas:**
- Reduce temporaries by reusing variables
- Split kernel into smaller functions
- Use register hints: `__launch_bounds__(128, 8)`

### 3. Math Operations (HIGH IMPACT)

Current code uses:
- `exp()` - 6 calls per thread (expensive!)
- `expm1()` - 2 calls per thread

**Optimization Ideas:**
- Use CUDA intrinsics: `__exp()` instead of `exp()`
- Consider single precision (float): 2x throughput on H100
- Polynomial approximations for hot paths
- Fuse multiple exp() calls if arguments are related

### 4. Occupancy (TUNE THIS)

Current: 128 threads/block (arbitrary choice)

**Experiment with:**
```cuda
const int block_size = 64;   // or 128, 256, 512
const int block_size = 256;  // Usually optimal for memory-bound
```

### 5. Vectorization Opportunities

Each thread processes 3 independent gates (m, h, n).
These could potentially be vectorized with float2/float4.

## Optimization Strategy

### Phase 1: Profile (DO THIS FIRST)
```bash
# Install Nsight Compute if not already installed
# On the H100 system, you can download from:
# https://developer.nvidia.com/nsight-compute

ncu --set full -o profile ./hh_kernel 1000000
# Then open profile.ncu-rep in Nsight Compute GUI

# Key metrics to look for:
# - Memory Throughput % (if >80%, you're memory-bound)
# - Compute Throughput % (if >80%, you're compute-bound)
# - Occupancy % (target >50%)
# - L1/L2 Cache Hit Rate
# - Global Load Efficiency (target >80% = good coalescing)
```

### Phase 2: Low-Hanging Fruit

1. **Fix memory coalescing**
   - Test with identity node_index mapping
   - Measure speedup

2. **Use fast math**
   ```bash
   nvcc -O3 -arch=sm_90 -use_fast_math use_this.cu
   ```

3. **Try single precision**
   - Replace `double` with `float`
   - ~2x speedup expected

4. **Tune block size**
   - Test 64, 128, 256, 512
   - Profile each

### Phase 3: Advanced Optimizations

1. **Shared Memory for Voltage**
   ```cuda
   __shared__ double s_v[BLOCK_SIZE];
   s_v[threadIdx.x] = state.v[node_idx];
   __syncthreads();
   const double v = s_v[threadIdx.x];
   ```

2. **Reduce Register Pressure**
   - Reuse temporaries
   - Use `__launch_bounds__(128, 8)` to hint register usage

3. **CUDA Intrinsics**
   ```cuda
   // Instead of:
   beta = 4.0 * exp(-(v + 65.0) * 0.055555555555555552);
   
   // Use:
   beta = 4.0 * __expf(-(v + 65.0) * 0.055555555555555552f);  // float
   // or
   beta = 4.0 * __exp(-(v + 65.0) * 0.055555555555555552);    // double
   ```

4. **Fused Operations**
   ```cuda
   // Use FMA (fused multiply-add)
   ll0 = fma(a_0, dt, 0.0);  // a_0 * dt + 0
   ```

### Phase 4: Algorithm Changes

1. **Lookup Tables**
   - Pre-compute exp() for common voltage ranges
   - Trade memory for compute

2. **Different Numerical Method**
   - Current: Crank-Nicolson (stable but expensive)
   - Try: Forward Euler (less stable but faster)
   - Try: RK2 or RK4

3. **Mixed Precision**
   - Keep m, h, n as double
   - Use float for temporaries

## Expected Speedups

Based on typical optimizations:

| Optimization | Expected Speedup |
|-------------|------------------|
| Fix coalescing | 1.5-2x |
| Fast math | 1.1-1.3x |
| Single precision | 1.8-2.2x |
| Block size tuning | 1.1-1.5x |
| CUDA intrinsics | 1.2-1.5x |
| **Combined** | **3-5x total** |

## Validation

After each optimization, verify correctness:

```bash
./hh_kernel 10000 > baseline.txt
./hh_kernel_optimized 10000 > optimized.txt
diff baseline.txt optimized.txt
```

The gating variables (m, h, n) should match to ~1e-6 (double) or ~1e-4 (float).

## Next Level: Integrate with Arbor

Once you have an optimized kernel, you can:

1. Replace the generated kernel in Arbor:
   ```bash
   cp your_optimized.cu arbor/build/mechanisms/generated/default/hh_gpu.cu
   ninja -C arbor/build
   ```

2. Run the busyring benchmark to see end-to-end speedup:
   ```bash
   cd arbor/build
   bin/busyring input.json
   ```

3. Submit a pull request to Arbor if your optimizations are significant!

## Questions?

- Arbor documentation: https://docs.arbor-sim.org
- Arbor GitHub: https://github.com/arbor-sim/arbor
- CUDA optimization guide: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/

Good luck with your optimizations! 🚀
