# Arbor Generated GPU Kernels

This repository contains all GPU kernels generated from the [Arbor](https://github.com/arbor-sim/arbor) neuroscience simulator, extracted for optimization and analysis on H100 GPUs.

## 🎯 Purpose

- **Extract** GPU kernels from Arbor for standalone optimization
- **Optimize** kernels for NVIDIA H100 architecture
- **Share** optimizations back with the Arbor community
- **Benchmark** performance improvements

## 📁 Repository Structure

```
arbor_generated_kernels/
├── kernels/               # All 48 generated CUDA kernels from Arbor
│   ├── default/          # 17 kernels - Standard mechanisms (HH, synapses, etc.)
│   ├── allen/            # 17 kernels - Allen Institute cell models
│   ├── bbp/              # 12 kernels - Blue Brain Project mechanisms
│   └── stochastic/       #  2 kernels - Stochastic/probabilistic mechanisms
├── standalone/           # Standalone optimizable versions
│   ├── use_this.cu       # HH kernel (C++/CUDA) - ready to optimize!
│   └── hh_kernel_inline.py  # HH kernel (Python + inline CUDA)
├── docs/                 # Documentation and guides
│   ├── ARBOR_KERNELS_MAP.md          # Complete map of all kernels
│   ├── KERNEL_FORMATS.md             # Guide to C++ vs Python formats
│   ├── OPTIMIZATION_GUIDE.md         # How to optimize kernels
│   └── optimization_opportunities.md # Specific optimization targets
└── README.md            # This file
```

## 🚀 Quick Start

### Option 1: Pure CUDA (C++)
```bash
cd standalone
nvcc -O3 -arch=sm_90 use_this.cu -o hh_kernel
./hh_kernel 100000
```

### Option 2: Python + Inline CUDA
```bash
cd standalone
source ~/miniconda3/bin/activate  # If using conda
python hh_kernel_inline.py 100000
```

Both give **identical results**!

## 📊 What's Included

### All 48 Generated Kernels

| Category | Count | Description |
|----------|-------|-------------|
| **Default** | 17 | HH, synapses (exp2syn, expsyn), pas, nax, kamt, etc. |
| **Allen** | 17 | Ca channels (HVA, LVA), K channels (Kv2, Kv3), Na (NaTa, NaV), Ih, Im, SK |
| **BBP** | 12 | CaDynamics_E2, Ca_HVA, NaTa_t, K_Pst, SK_E2, etc. |
| **Stochastic** | 2 | ou_input, calcium_based_synapse |

### Standalone Optimizable Kernels

- **use_this.cu** - Hodgkin-Huxley (HH) ion channel kernel
  - Fully standalone C++/CUDA
  - No Arbor dependencies
  - Includes test harness and benchmarking
  - Currently: ~12 billion cell-steps/sec on H100

- **hh_kernel_inline.py** - Same kernel in Python
  - CuPy-based implementation
  - Inline CUDA code as string
  - Easy iteration and prototyping

## 🎯 Optimization Targets

### High Priority (Most Used)
1. ✅ **hh_gpu.cu** - Hodgkin-Huxley (already extracted!)
2. **exp2syn_gpu.cu** - Double exponential synapse
3. **pas_gpu.cu** - Passive leak current
4. **expsyn_gpu.cu** - Exponential synapse

### Key Optimization Opportunities

1. **Memory Access**
   - Non-coalesced reads via `node_index` indirection
   - Opportunity for 1.5-2x speedup

2. **Math Operations**
   - Multiple `exp()` calls (expensive!)
   - Use CUDA intrinsics: 1.2-1.5x speedup

3. **Register Pressure**
   - High register usage limits occupancy
   - Reduce temporaries: 1.1-1.5x speedup

4. **Block Size Tuning**
   - Currently fixed at 128 threads
   - Optimize for H100: 1.1-1.5x speedup

**Expected total speedup: 3-5x** with combined optimizations

## 📖 Documentation

- **[ARBOR_KERNELS_MAP.md](docs/ARBOR_KERNELS_MAP.md)** - Complete guide to all 48 kernels
- **[KERNEL_FORMATS.md](docs/KERNEL_FORMATS.md)** - C++ vs Python: which to use?
- **[OPTIMIZATION_GUIDE.md](docs/OPTIMIZATION_GUIDE.md)** - How to optimize kernels
- **[optimization_opportunities.md](docs/optimization_opportunities.md)** - Specific optimization targets

## 🔬 Hardware

These kernels were extracted and tested on:
- **GPU:** NVIDIA H100 80GB HBM3 (8x GPUs)
- **Compute Capability:** 9.0
- **CUDA:** 12.0.140
- **Compiler:** GCC 12.4.0

## 🛠️ How to Use

### 1. Explore Available Kernels
```bash
ls kernels/default/    # Standard mechanisms
ls kernels/allen/      # Allen Institute models
ls kernels/bbp/        # Blue Brain Project
ls kernels/stochastic/ # Stochastic mechanisms
```

### 2. Extract a Kernel for Optimization
```bash
# Example: Extract synapse kernel
cp kernels/default/exp2syn_gpu.cu standalone/exp2syn_optimized.cu

# Add standalone test harness (see use_this.cu as template)
# Optimize and benchmark!
```

### 3. Optimize
- Modify CUDA code
- Use intrinsics (`__exp`, `__fma`)
- Tune block sizes
- Improve memory access patterns
- Reduce register usage

### 4. Benchmark
```bash
# Compile and run
nvcc -O3 -arch=sm_90 your_kernel.cu -o benchmark
./benchmark 1000000

# Compare with original
diff <(./original 10000) <(./optimized 10000)
```

### 5. Validate
- Results must match original (within FP tolerance)
- Gating variables in [0,1]
- Spike counts match in full simulation

### 6. Share
- Create pull request to [Arbor](https://github.com/arbor-sim/arbor)
- Share with JSC (Jülich Supercomputing Centre)
- Document speedups and validation

## 📈 Benchmarking

### Current Performance (HH kernel)
```
Hardware: H100 80GB
Cells: 100,000
Timesteps: 1,000
Performance: ~12 billion cell-steps/second
```

### After Optimization (Target)
```
Expected: ~36-60 billion cell-steps/second
Speedup: 3-5x
```

## 🤝 Contributing Back to Arbor

Arbor is **open source** (BSD 3-clause) and welcomes optimizations!

### Steps:
1. Fork [Arbor](https://github.com/arbor-sim/arbor)
2. Optimize a kernel
3. Validate results
4. Create pull request with:
   - Optimized kernel code
   - Benchmark data showing speedup
   - Validation results
   - Description of changes

### What to Include:
```markdown
## Optimization: HH Kernel for H100

**Speedup:** 3.2x
**Hardware:** NVIDIA H100
**Changes:**
- Used __exp() intrinsics
- Improved memory coalescing
- Reduced register pressure

**Validation:**
✓ Spike counts match original
✓ Gating variables within 1e-6
✓ Tested 10K-10M cells
```

## 🔗 Links

- **Arbor Project:** https://github.com/arbor-sim/arbor
- **Arbor Docs:** https://docs.arbor-sim.org
- **Arbor Chat:** https://gitter.im/arbor-sim/community
- **CUDA Best Practices:** https://docs.nvidia.com/cuda/cuda-c-best-practices-guide

## 📜 License

These kernels are generated from Arbor, which is licensed under BSD 3-Clause.

Original Arbor code: Copyright © 2016-2024 Arbor contributors

See: https://github.com/arbor-sim/arbor/blob/master/LICENSE

## ✨ Credits

- **Arbor Team** - Original simulator and kernel generator (modcc)
- **Allen Institute** - Cell models and mechanisms
- **Blue Brain Project** - BBP mechanisms

## 🎯 Goals

1. ✅ Extract all 48 kernels from Arbor
2. ✅ Create standalone HH kernel (C++ and Python)
3. 🎯 Optimize for H100 (3-5x target)
4. 🎯 Validate optimizations
5. 🎯 Contribute back to Arbor
6. 🎯 Help neuroscience community run faster simulations!

---

**Ready to optimize? Start with `standalone/use_this.cu`!** 🚀
