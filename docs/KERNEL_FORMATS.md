# HH Kernel - Two Formats for Optimization

You now have the **same kernel in two formats** - pick whichever is easier for you to optimize!

## 📁 Files Available:

### 1. **use_this.cu** - Pure CUDA (C++)
- Standalone C++/CUDA file
- Compile with: `nvcc -O3 -arch=sm_90 use_this.cu -o hh_kernel`
- Run with: `./hh_kernel 100000`
- **Best for:** Low-level CUDA optimization, PTX inspection, nvcc flags

### 2. **hh_kernel_inline.py** - Python + Inline CUDA
- Python wrapper with CUDA kernel as string
- Run with: `python hh_kernel_inline.py 100000`
- Uses CuPy for compilation and execution
- **Best for:** Quick iteration, integration with Python workflows, Jupyter notebooks

---

## ✅ Validation: Both Give Same Results

### C++ Version (use_this.cu):
```
Cell    m        h        n
   0  0.0529   0.5961   0.3177
   1  0.0531   0.5951   0.3181
```

### Python Version (hh_kernel_inline.py):
```
Cell    m        h        n
   0  0.0529   0.5961   0.3177
   1  0.0531   0.5951   0.3181
```

**✓ Values match exactly!**

---

## 🔧 How to Optimize Each Format

### Option A: Optimize the C++ Version

```bash
# Edit the kernel in use_this.cu
nano use_this.cu

# Compile with different flags
nvcc -O3 -arch=sm_90 -use_fast_math use_this.cu -o hh_optimized

# Test performance
./hh_optimized 1000000

# Check register usage
nvcc --ptxas-options=-v use_this.cu 2>&1 | grep registers

# Profile with Nsight Compute
ncu --set full -o profile ./hh_optimized 1000000
```

**Advantages:**
- Direct access to compilation flags
- Can inspect PTX/SASS assembly
- No Python overhead
- Best performance

### Option B: Optimize the Python Version

```python
# Edit the kernel code in hh_kernel_inline.py
# The CUDA kernel is in the CUDA_KERNEL_CODE string

# Example optimization: Use CUDA intrinsics
# Find this line in CUDA_KERNEL_CODE:
#   beta = 4.0 * exp(-(voltage + 65.0) * 0.055555555555555552);
#
# Change to:
#   beta = 4.0 * __exp(-(voltage + 65.0) * 0.055555555555555552);

# Run and compare
python hh_kernel_inline.py 1000000
```

**Advantages:**
- Quick iteration (no compile step)
- Easy to script benchmarks
- Can integrate with numpy/matplotlib
- Great for Jupyter notebooks
- Easy parameter sweeps

---

## 📊 Example: Trying Different Block Sizes

### C++ Version:
```cpp
// Edit use_this.cu, line ~244
const int block_size = 256;  // Change from 128
```

### Python Version:
```python
# Edit hh_kernel_inline.py, line ~199
self.block_size = 256  # Change from 128
```

Then run both and compare!

---

## 🚀 Workflow for Optimization

### Recommended Approach:

1. **Quick prototyping in Python**
   - Fast iteration on algorithm changes
   - Easy parameter sweeps
   - Quick visualization of results

2. **Final optimization in C++**
   - Fine-tune with compiler flags
   - Inspect assembly for best performance
   - Profile with Nsight Compute

3. **Contribute back to Arbor**
   - If Python version is faster → extract kernel code
   - If C++ version is faster → use that directly
   - Either way, you have validated results!

---

## 💡 Example Optimization in Both Formats

Let's say you want to use CUDA intrinsics for faster exp():

### In use_this.cu (C++):
```cpp
// Line ~89: Change
beta = 4.0 * exp(-(v + 65.0) * 0.055555555555555552);

// To:
beta = 4.0 * __exp(-(v + 65.0) * 0.055555555555555552);

// Do the same for all other exp() calls
```

### In hh_kernel_inline.py (Python):
```python
# In CUDA_KERNEL_CODE string, line ~61: Change
beta = 4.0 * exp(-(voltage + 65.0) * 0.055555555555555552);

# To:
beta = 4.0 * __exp(-(voltage + 65.0) * 0.055555555555555552);
```

**Then compare performance:**
```bash
# C++ version
./hh_kernel 1000000        # Before
./hh_optimized 1000000     # After

# Python version
python hh_kernel_inline.py 1000000  # Automatically uses new code
```

---

## 📝 Sharing Your Optimizations

### Format for Arbor/JSC:

```markdown
## HH Kernel Optimization Report

**Hardware:** NVIDIA H100 80GB
**Baseline:** 12 billion cell-steps/sec
**Optimized:** 36 billion cell-steps/sec
**Speedup:** 3.0x

### Changes Made:
1. Used __exp() intrinsic instead of exp()
2. Increased block size from 128 to 256
3. Reduced register pressure

### Kernel Code:
[Attach either use_this.cu OR the CUDA_KERNEL_CODE from .py]

### Validation:
✓ Results match original to 1e-6
✓ All gating variables in [0,1]
✓ Tested on 10K to 10M cells
```

---

## 🎯 Which Format Should You Use?

| Use Case | Recommended Format |
|----------|-------------------|
| Quick experiments | **Python** |
| Parameter sweeps | **Python** |
| Jupyter notebooks | **Python** |
| Maximum performance | **C++** |
| PTX/SASS inspection | **C++** |
| Compiler flag tuning | **C++** |
| Integration with other tools | Either (both work!) |

---

## 🔥 Pro Tip: Use Both!

1. Prototype optimizations in Python (fast iteration)
2. Once you find something good, port to C++ for max performance
3. Validate both give same results
4. Share the C++ version with Arbor (easier for them to integrate)

Both formats compile the **exact same CUDA kernel** - just different wrappers!

---

## Running with Conda Environment

For the Python version:
```bash
source /home/yahya/miniconda3/bin/activate
python hh_kernel_inline.py 100000
```

Or create a shell script:
```bash
#!/bin/bash
source /home/yahya/miniconda3/bin/activate
python /home/yahya/hh_kernel_inline.py "$@"
```

Save as `run_hh.sh`, make executable, and run:
```bash
chmod +x run_hh.sh
./run_hh.sh 1000000
```

---

## Summary

✅ **use_this.cu** - Pure CUDA, maximum control
✅ **hh_kernel_inline.py** - Python wrapper, fast iteration
✅ Both give identical results
✅ Both are fully optimizable
✅ Pick whichever workflow you prefer!

Happy optimizing! 🚀
