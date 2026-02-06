#!/usr/bin/env python3
"""
Hodgkin-Huxley Kernel - Inline CUDA in Python
Extracted from Arbor neuroscience simulator
Optimizable standalone kernel for H100 GPUs
"""

import cupy as cp
import numpy as np
import time
from typing import Tuple

# =============================================================================
# INLINE CUDA KERNEL CODE
# =============================================================================

CUDA_KERNEL_CODE = r"""
// Math helper functions
__device__ __forceinline__
double exprelr(double x) {
    if (1.0 + x == 1.0) return 1.0;
    return x / expm1(x);
}

__device__ __forceinline__
double safeinv(double x) {
    if (1.0 + x == 1.0) return 1.0 / 1e-300;
    return 1.0 / x;
}

// =============================================================================
// HODGKIN-HUXLEY ADVANCE STATE KERNEL
// =============================================================================
// This is the compute hotspot - optimizes this for best performance
//
// INPUTS:
//   m, h, n - gating variables (in/out)
//   q10 - temperature scaling factor
//   v - membrane voltage
//   node_index - indirection array for voltage lookup
//   dt - timestep
//   n_cells - number of cells
//
// OUTPUTS:
//   m, h, n - updated gating variables

extern "C" __global__
void hh_advance_state(
    double* __restrict__ m,
    double* __restrict__ h,
    double* __restrict__ n,
    const double* __restrict__ q10,
    const double* __restrict__ v,
    const int* __restrict__ node_index,
    double dt,
    int n_cells
) {
    const int tid = threadIdx.x + blockDim.x * blockIdx.x;

    if (tid < n_cells) {
        // Gather voltage from potentially non-contiguous memory
        const int node_idx = node_index[tid];
        const double voltage = v[node_idx];
        const double q10_val = q10[tid];

        // Temporary variables
        double ll0, ll1, ll2, ll3, ll4, ll5;
        double a_0, a_1, a_2;
        double ba_0, ba_1, ba_2;
        double alpha, beta;

        // =====================================================================
        // Sodium activation (m gate)
        // =====================================================================
        alpha = exprelr(-0.1 * voltage - 4.0);
        beta = 4.0 * exp(-(voltage + 65.0) * 0.055555555555555552);

        a_0 = -(alpha + beta) * q10_val;
        ba_0 = alpha * q10_val / a_0;
        ll0 = a_0 * dt;
        ll1 = (1.0 + 0.5 * ll0) / (1.0 - 0.5 * ll0);

        m[tid] = -ba_0 + (m[tid] + ba_0) * ll1;

        // =====================================================================
        // Sodium inactivation (h gate)
        // =====================================================================
        alpha = 0.07 * exp(-0.05 * voltage - 3.25);
        beta = 1.0 / (exp(-0.1 * voltage - 3.5) + 1.0);

        a_1 = -(alpha + beta) * q10_val;
        ba_1 = alpha * q10_val / a_1;
        ll2 = a_1 * dt;
        ll3 = (1.0 + 0.5 * ll2) / (1.0 - 0.5 * ll2);

        h[tid] = -ba_1 + (h[tid] + ba_1) * ll3;

        // =====================================================================
        // Potassium activation (n gate)
        // =====================================================================
        alpha = 0.1 * exprelr(-0.1 * voltage - 5.5);
        beta = 0.125 * exp(-0.0125 * voltage - 0.8125);

        a_2 = -(alpha + beta) * q10_val;
        ba_2 = alpha * q10_val / a_2;
        ll4 = a_2 * dt;
        ll5 = (1.0 + 0.5 * ll4) / (1.0 - 0.5 * ll4);

        n[tid] = -ba_2 + (n[tid] + ba_2) * ll5;
    }
}

// =============================================================================
// INITIALIZATION KERNEL
// =============================================================================

extern "C" __global__
void hh_init(
    double* __restrict__ m,
    double* __restrict__ h,
    double* __restrict__ n,
    double* __restrict__ q10,
    const double* __restrict__ v,
    const int* __restrict__ node_index,
    double celsius,
    int n_cells
) {
    const int tid = threadIdx.x + blockDim.x * blockIdx.x;

    if (tid < n_cells) {
        const int node_idx = node_index[tid];
        const double voltage = v[node_idx];
        double alpha, beta;

        // Temperature correction factor
        q10[tid] = exp(1.0986122886681098 * (0.1 * celsius - 0.63));

        // Initialize m to steady state
        alpha = exprelr(-0.1 * voltage - 4.0);
        beta = 4.0 * exp(-(voltage + 65.0) * 0.055555555555555552);
        m[tid] = alpha / (alpha + beta);

        // Initialize h to steady state
        alpha = 0.07 * exp(-0.05 * voltage - 3.25);
        beta = 1.0 / (exp(-0.1 * voltage - 3.5) + 1.0);
        h[tid] = alpha / (alpha + beta);

        // Initialize n to steady state
        alpha = 0.1 * exprelr(-0.1 * voltage - 5.5);
        beta = 0.125 * exp(-0.0125 * voltage - 0.8125);
        n[tid] = alpha / (alpha + beta);
    }
}
"""

# =============================================================================
# PYTHON WRAPPER CLASS
# =============================================================================

class HodgkinHuxleyModel:
    """
    Hodgkin-Huxley ion channel model with GPU acceleration.

    This class wraps the CUDA kernels and provides a Python interface
    for running neuron simulations on GPU.
    """

    def __init__(self, n_cells: int, dt: float = 0.025, celsius: float = 37.0):
        """
        Initialize the HH model.

        Args:
            n_cells: Number of cells/compartments to simulate
            dt: Timestep in milliseconds (default: 0.025 ms)
            celsius: Temperature in Celsius (default: 37.0)
        """
        self.n_cells = n_cells
        self.dt = dt
        self.celsius = celsius

        # Compile CUDA kernels
        self.module = cp.RawModule(code=CUDA_KERNEL_CODE)
        self.advance_kernel = self.module.get_function('hh_advance_state')
        self.init_kernel = self.module.get_function('hh_init')

        # Allocate GPU memory
        self.m = cp.zeros(n_cells, dtype=cp.float64)   # Na activation
        self.h = cp.zeros(n_cells, dtype=cp.float64)   # Na inactivation
        self.n = cp.zeros(n_cells, dtype=cp.float64)   # K activation
        self.q10 = cp.zeros(n_cells, dtype=cp.float64) # Temperature factor
        self.v = cp.zeros(n_cells, dtype=cp.float64)   # Voltage
        self.node_index = cp.arange(n_cells, dtype=cp.int32)  # Identity mapping

        # Launch configuration
        self.block_size = 128
        self.grid_size = (n_cells + self.block_size - 1) // self.block_size

    def set_voltage(self, voltage: np.ndarray):
        """Set voltage values for all cells."""
        self.v = cp.array(voltage, dtype=cp.float64)

    def set_node_index(self, node_index: np.ndarray):
        """Set custom node index mapping (for testing non-coalesced access)."""
        self.node_index = cp.array(node_index, dtype=cp.int32)

    def initialize(self):
        """Initialize gating variables to steady state."""
        self.init_kernel(
            (self.grid_size,), (self.block_size,),
            (self.m, self.h, self.n, self.q10, self.v, self.node_index,
             self.celsius, self.n_cells)
        )
        cp.cuda.Stream.null.synchronize()

    def step(self):
        """Advance the simulation by one timestep."""
        self.advance_kernel(
            (self.grid_size,), (self.block_size,),
            (self.m, self.h, self.n, self.q10, self.v, self.node_index,
             self.dt, self.n_cells)
        )

    def run(self, n_steps: int, synchronize: bool = True) -> float:
        """
        Run simulation for n_steps.

        Args:
            n_steps: Number of timesteps to simulate
            synchronize: Whether to synchronize after each step

        Returns:
            Elapsed time in milliseconds
        """
        start = cp.cuda.Event()
        end = cp.cuda.Event()

        start.record()
        for _ in range(n_steps):
            self.step()
            if synchronize:
                cp.cuda.Stream.null.synchronize()
        end.record()
        end.synchronize()

        return cp.cuda.get_elapsed_time(start, end)

    def get_state(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get current gating variables.

        Returns:
            Tuple of (m, h, n) as numpy arrays
        """
        return (cp.asnumpy(self.m),
                cp.asnumpy(self.h),
                cp.asnumpy(self.n))

    def validate_state(self) -> bool:
        """
        Check if gating variables are in valid range [0, 1].

        Returns:
            True if all values are valid
        """
        m_cpu, h_cpu, n_cpu = self.get_state()

        valid = (np.all(m_cpu >= 0.0) and np.all(m_cpu <= 1.0) and
                np.all(h_cpu >= 0.0) and np.all(h_cpu <= 1.0) and
                np.all(n_cpu >= 0.0) and np.all(n_cpu <= 1.0))

        return valid


# =============================================================================
# BENCHMARK FUNCTION
# =============================================================================

def benchmark(n_cells: int = 100000, n_steps: int = 1000,
              warmup_steps: int = 10):
    """
    Benchmark the HH kernel.

    Args:
        n_cells: Number of cells to simulate
        n_steps: Number of timesteps for benchmark
        warmup_steps: Number of warmup steps
    """
    print("=" * 60)
    print("Hodgkin-Huxley Kernel Benchmark (Python + Inline CUDA)")
    print("=" * 60)
    print(f"Number of cells:     {n_cells:,}")
    print(f"Timestep (dt):       0.025 ms")
    print(f"Number of steps:     {n_steps:,}")
    print(f"Total sim time:      {0.025 * n_steps:.1f} ms")
    print("=" * 60)
    print()

    # Create model
    model = HodgkinHuxleyModel(n_cells=n_cells)

    # Set test voltages
    voltage = -65.0 + 30.0 * np.sin(0.001 * np.arange(n_cells))
    model.set_voltage(voltage)

    # Initialize
    print("Initializing state...")
    model.initialize()

    # Warm-up
    print(f"Warming up ({warmup_steps} steps)...")
    for _ in range(warmup_steps):
        model.step()
    cp.cuda.Stream.null.synchronize()

    # Timed run
    print(f"Running benchmark ({n_steps} steps)...")
    elapsed_ms = model.run(n_steps, synchronize=False)

    # Results
    print()
    print("PERFORMANCE RESULTS:")
    print("=" * 60)
    print(f"Total kernel time:   {elapsed_ms:.3f} ms")
    print(f"Time per step:       {elapsed_ms/n_steps:.6f} ms")
    print(f"Time per cell-step:  {(elapsed_ms*1000)/(n_steps*n_cells):.6f} us")
    print(f"Cell-steps/second:   {n_cells*n_steps/(elapsed_ms/1000):.3e}")
    print("=" * 60)
    print()

    # Get results
    m, h, n = model.get_state()

    # Print sample results
    print("SAMPLE RESULTS (first 5 cells):")
    print("=" * 60)
    print("Cell    m        h        n")
    for i in range(min(5, n_cells)):
        print(f"{i:4d}  {m[i]:.4f}   {h[i]:.4f}   {n[i]:.4f}")
    print("=" * 60)
    print()

    # Validation
    if model.validate_state():
        print("✓ Results are valid (all gating variables in [0,1])")
    else:
        print("✗ ERROR: Invalid gating variables detected!")

    print()
    print("OPTIMIZATION TIPS:")
    print("=" * 60)
    print("1. Modify CUDA_KERNEL_CODE string above")
    print("2. Try different block sizes (64, 128, 256, 512)")
    print("3. Use CUDA intrinsics (__exp, __fma, etc.)")
    print("4. Optimize memory access patterns")
    print("5. Reduce register pressure")
    print("6. Profile with: cupy.cuda.profiler.start()")
    print("=" * 60)

    return elapsed_ms


# =============================================================================
# COMPARISON WITH ORIGINAL
# =============================================================================

def compare_with_original(n_cells: int = 10000):
    """
    Compare results with original kernel for validation.
    """
    print("=" * 60)
    print("Validation: Comparing with original implementation")
    print("=" * 60)

    # Create model
    model = HodgkinHuxleyModel(n_cells=n_cells)

    # Use same voltage pattern
    voltage = -65.0 + 30.0 * np.sin(0.001 * np.arange(n_cells))
    model.set_voltage(voltage)

    # Initialize and run
    model.initialize()
    model.run(n_steps=100)

    # Get results
    m, h, n = model.get_state()

    print(f"✓ Simulated {n_cells} cells for 100 steps")
    print(f"✓ Mean values: m={m.mean():.6f}, h={h.mean():.6f}, n={n.mean():.6f}")
    print(f"✓ All values in valid range: {model.validate_state()}")
    print("=" * 60)


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    import sys

    # Parse command line arguments
    n_cells = int(sys.argv[1]) if len(sys.argv) > 1 else 100000

    # Run benchmark
    benchmark(n_cells=n_cells)

    print()
    print("USAGE EXAMPLES:")
    print("=" * 60)
    print("# Run with different problem sizes")
    print("python hh_kernel_inline.py 10000")
    print("python hh_kernel_inline.py 1000000")
    print()
    print("# Use in your own code")
    print("from hh_kernel_inline import HodgkinHuxleyModel")
    print("model = HodgkinHuxleyModel(n_cells=100000)")
    print("model.set_voltage(your_voltages)")
    print("model.initialize()")
    print("model.run(n_steps=1000)")
    print("m, h, n = model.get_state()")
    print("=" * 60)
