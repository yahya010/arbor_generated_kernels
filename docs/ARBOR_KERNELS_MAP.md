# Complete Map of Arbor GPU Kernels

## 📍 Location
```
/home/yahya/arbor/build/mechanisms/generated/
```

## 📊 Summary

| Catalogue | CUDA Kernels | Description |
|-----------|--------------|-------------|
| **default** | 17 kernels | Standard mechanisms (HH, synapses, etc.) |
| **allen** | 17 kernels | Allen Institute cell models |
| **bbp** | 12 kernels | Blue Brain Project mechanisms |
| **stochastic** | 2 kernels | Stochastic/probabilistic mechanisms |
| **TOTAL** | **48 kernels** | All optimizable! |

---

## 🎯 Default Mechanisms (Most Used)

**Location:** `arbor/build/mechanisms/generated/default/`

### Ion Channels:
- **hh_gpu.cu** ← You already extracted this one! ✓
- **pas_gpu.cu** - Passive leak current
- **nax_gpu.cu** - Sodium channel (alternative)
- **kamt_gpu.cu** - A-type potassium channel
- **kdrmt_gpu.cu** - Delayed rectifier potassium
- **nernst_gpu.cu** - Nernst potential calculator

### Synapses:
- **exp2syn_gpu.cu** - Double exponential synapse (common!)
- **expsyn_gpu.cu** - Single exponential synapse
- **expsyn_curr_gpu.cu** - Current-based synapse
- **expsyn_stdp_gpu.cu** - STDP learning synapse

### Utility Mechanisms:
- **decay_gpu.cu** - Concentration decay
- **inject_gpu.cu** - Current injection
- **inject_norm_amount_gpu.cu** - Normalized injection
- **inject_norm_concentration_gpu.cu** - Concentration injection
- **v_clamp_gpu.cu** - Voltage clamp
- **v_limit_gpu.cu** - Voltage limiter
- **gj_gpu.cu** - Gap junction

---

## 🧠 Allen Institute Mechanisms

**Location:** `arbor/build/mechanisms/generated/allen/`

High-fidelity models from Allen Brain Institute:

### Calcium Channels:
- **CaDynamics_gpu.cu** - Calcium dynamics
- **Ca_HVA_gpu.cu** - High-voltage activated Ca
- **Ca_LVA_gpu.cu** - Low-voltage activated Ca

### Potassium Channels:
- **K_P_gpu.cu** - Persistent K channel
- **K_T_gpu.cu** - Transient K channel
- **Kd_gpu.cu** - Delayed K channel
- **Kv2like_gpu.cu** - Kv2-like K channel
- **Kv3_1_gpu.cu** - Kv3.1 K channel

### Sodium Channels:
- **NaTa_gpu.cu** - Transient Na channel
- **NaTs_gpu.cu** - Transient Na (slow)
- **NaV_gpu.cu** - Voltage-gated Na
- **Nap_gpu.cu** - Persistent Na

### Other:
- **Ih_gpu.cu** - H-current (HCN channel)
- **Im_gpu.cu** - M-current
- **Im_v2_gpu.cu** - M-current v2
- **SK_gpu.cu** - Small conductance K channel
- **Exp2Syn_gpu.cu** - Allen synapse model

---

## 🧬 Blue Brain Project Mechanisms

**Location:** `arbor/build/mechanisms/generated/bbp/`

Detailed models from Blue Brain Project:

- **CaDynamics_E2_gpu.cu** - Ca dynamics (Exponential Euler)
- **Ca_HVA_gpu.cu** - High-voltage Ca
- **Ca_LVAst_gpu.cu** - Low-voltage Ca (slow)
- **Ih_gpu.cu** - H-current
- **Im_gpu.cu** - M-current
- **K_Pst_gpu.cu** - Persistent K
- **K_Tst_gpu.cu** - Transient K
- **NaTa_t_gpu.cu** - Transient Na (type a)
- **NaTs2_t_gpu.cu** - Transient Na (type 2)
- **Nap_Et2_gpu.cu** - Persistent Na (Exponential Euler 2)
- **SK_E2_gpu.cu** - SK channel
- **SKv3_1_gpu.cu** - SKv3.1 channel

---

## 🎲 Stochastic Mechanisms

**Location:** `arbor/build/mechanisms/generated/stochastic/`

Probabilistic/random mechanisms:

- **ou_input_gpu.cu** - Ornstein-Uhlenbeck noise input
- **calcium_based_synapse_gpu.cu** - Ca-dependent stochastic synapse

---

## 🔍 How to Explore a Kernel

Pick any kernel and examine it:

```bash
# Example: Look at a synapse kernel
cat /home/yahya/arbor/build/mechanisms/generated/default/exp2syn_gpu.cu

# Find the main computational kernels
grep "^__global__" /home/yahya/arbor/build/mechanisms/generated/default/exp2syn_gpu.cu

# Check kernel size
wc -l /home/yahya/arbor/build/mechanisms/generated/default/exp2syn_gpu.cu
```

---

## 🎯 Which Kernels to Optimize?

### High Priority (Most Used in Simulations):
1. **hh_gpu.cu** ← You already have this! ✓
2. **exp2syn_gpu.cu** - Very common synapse
3. **pas_gpu.cu** - Used in every compartment
4. **expsyn_gpu.cu** - Common synapse variant

### Medium Priority (Realistic Models):
5. **allen/NaTa_gpu.cu** - Detailed Na channel
6. **allen/Kv3_1_gpu.cu** - Detailed K channel
7. **bbp/CaDynamics_E2_gpu.cu** - Ca dynamics

### Advanced (Specialized):
8. **expsyn_stdp_gpu.cu** - Learning simulations
9. **stochastic/ou_input_gpu.cu** - Stochastic input

---

## 🛠️ Extracting Other Kernels (Like You Did for HH)

### Method 1: Extract Manually
```bash
# Pick a kernel, e.g., exp2syn
cp /home/yahya/arbor/build/mechanisms/generated/default/exp2syn_gpu.cu \
   /home/yahya/exp2syn_standalone.cu

# Add standalone test harness (like in use_this.cu)
# Modify and optimize!
```

### Method 2: Use the Python Template
```python
# Copy hh_kernel_inline.py
cp hh_kernel_inline.py exp2syn_kernel.py

# Replace CUDA_KERNEL_CODE with content from exp2syn_gpu.cu
# Update the wrapper class for exp2syn parameters
```

### Method 3: Ask Me!
Just say: *"Can you extract exp2syn_gpu.cu like you did for HH?"*
And I'll create a standalone version for you!

---

## 📂 Source Files (Before Generation)

The `.cu` files are **generated from** these source files:

```bash
# Original mechanism descriptions (.mod files)
ls /home/yahya/arbor/mechanisms/default/*.mod
ls /home/yahya/arbor/mechanisms/allen/*.mod
ls /home/yahya/arbor/mechanisms/bbp/*.mod
```

Example:
- **Source:** `/home/yahya/arbor/mechanisms/default/hh.mod` (NMODL)
- **Generated:** `/home/yahya/arbor/build/mechanisms/generated/default/hh_gpu.cu` (CUDA)

The `modcc` compiler translates `.mod` → `.cu`

---

## 🚀 Optimizing Multiple Kernels

If you optimize several kernels:

```bash
# Create an optimization directory
mkdir /home/yahya/optimized_kernels

# Extract kernels you want to optimize
cp arbor/build/mechanisms/generated/default/hh_gpu.cu \
   optimized_kernels/hh_optimized.cu

cp arbor/build/mechanisms/generated/default/exp2syn_gpu.cu \
   optimized_kernels/exp2syn_optimized.cu

# Optimize each one
# Then benchmark all together in Arbor
```

---

## 📊 Kernel Complexity (LOC)

Quick comparison of kernel sizes:

```bash
wc -l /home/yahya/arbor/build/mechanisms/generated/default/*.cu | sort -n
```

Example output:
- Small: ~150 lines (pas, inject)
- Medium: ~200 lines (exp2syn, expsyn) ← Good optimization targets
- Large: ~400 lines (hh, complex channels) ← High impact if optimized!

---

## 💡 Next Steps

1. **You already have HH** ✓
   - `use_this.cu` (C++)
   - `hh_kernel_inline.py` (Python)

2. **Want another kernel?** Just ask!
   - "Extract exp2syn for me"
   - "Give me the Allen NaTa channel"
   - "I want to optimize Ca_HVA"

3. **Optimize and benchmark**
   - Test your optimizations
   - Compare performance

4. **Share with Arbor/JSC**
   - Submit optimized kernels
   - Help the neuroscience community!

---

## 🔗 Quick Reference

| What | Path |
|------|------|
| All kernels | `/home/yahya/arbor/build/mechanisms/generated/` |
| Default (HH, synapses) | `.../default/*.cu` |
| Allen Institute | `.../allen/*.cu` |
| Blue Brain Project | `.../bbp/*.cu` |
| Stochastic | `.../stochastic/*.cu` |
| Source NMODL files | `/home/yahya/arbor/mechanisms/` |
| Your extracted HH | `/home/yahya/use_this.cu` |
| Python version | `/home/yahya/hh_kernel_inline.py` |

---

**Total: 48 GPU kernels ready for optimization!** 🚀
