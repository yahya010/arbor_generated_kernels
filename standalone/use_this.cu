// Standalone Hodgkin-Huxley Mechanism Kernel - Extracted from Arbor
// This is the COMPUTE HOTSPOT for neuronal simulations
// OPTIMIZATION TARGET: This kernel runs millions of times per simulation
//
// What this does: Advances the state of ion channel gates (m, h, n)
// using the Hodgkin-Huxley equations for neuronal membrane dynamics

#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <cstdlib>

//=============================================================================
// DEPENDENCIES (minimal - just a few math functions)
//=============================================================================

namespace math {
    // Safe exponential relative: x/(exp(x)-1)
    // Used for voltage-dependent rate functions
    __device__ __forceinline__
    double exprelr(double x) {
        if (1.0 + x == 1.0) return 1.0;  // Avoid division by zero
        return x / expm1(x);
    }

    __device__ __forceinline__
    double safeinv(double x) {
        if (1.0 + x == 1.0) return 1.0 / 1e-300;  // Avoid division by zero
        return 1.0 / x;
    }
}

//=============================================================================
// DATA STRUCTURE
//=============================================================================

struct HHState {
    int n_cells;              // Number of compartments to simulate
    double dt;                // Time step (milliseconds)

    // State variables (one per cell)
    double* m;                // Sodium activation gate
    double* h;                // Sodium inactivation gate
    double* n;                // Potassium activation gate
    double* q10;              // Temperature scaling factor

    // Input data
    double* v;                // Membrane voltage (mV)
    int* node_index;          // Indirection array (scatter-gather pattern)
};

//=============================================================================
// THE KERNEL TO OPTIMIZE
//=============================================================================
// This kernel advances the gating variables for Hodgkin-Huxley ion channels
// It's called once per timestep for every compartment in the simulation
//
// OPTIMIZATION OPPORTUNITIES:
// 1. Memory access: node_index[tid] causes non-coalesced reads of v[]
// 2. Register pressure: Many temporary variables (ll0-ll5, ba_0-ba_2, etc.)
// 3. Math operations: Multiple exp() calls are expensive
// 4. Occupancy: May be limited by register usage
// 5. ILP: Independent operations could be reordered for better pipelining

__global__
void hh_advance_state(HHState state) {
    const int tid = threadIdx.x + blockDim.x * blockIdx.x;

    if (tid < state.n_cells) {
        // Gather voltage from potentially non-contiguous memory
        // OPTIMIZATION: This breaks memory coalescing!
        const int node_idx = state.node_index[tid];
        const double v = state.v[node_idx];
        const double q10 = state.q10[tid];
        const double dt = state.dt;

        // Temporary variables for the solver
        // OPTIMIZATION: High register usage may limit occupancy
        double ll0, ll1, ll2, ll3, ll4, ll5;
        double a_0, a_1, a_2;
        double ba_0, ba_1, ba_2;
        double alpha, beta;

        //---------------------------------------------------------------------
        // Sodium activation (m gate)
        // dm/dt = alpha_m(V) * (1-m) - beta_m(V) * m
        //---------------------------------------------------------------------
        alpha = math::exprelr(-0.1 * v - 4.0);
        beta = 4.0 * exp(-(v + 65.0) * 0.055555555555555552);

        // Using Crank-Nicolson method for numerical stability
        a_0 = -(alpha + beta) * q10;
        ba_0 = alpha * q10 / a_0;
        ll0 = a_0 * dt;
        ll1 = (1.0 + 0.5 * ll0) / (1.0 - 0.5 * ll0);

        // Update state (note the sign: -ba_0 not +ba_0)
        state.m[tid] = -ba_0 + (state.m[tid] + ba_0) * ll1;

        //---------------------------------------------------------------------
        // Sodium inactivation (h gate)
        // dh/dt = alpha_h(V) * (1-h) - beta_h(V) * h
        //---------------------------------------------------------------------
        alpha = 0.07 * exp(-0.05 * v - 3.25);
        beta = 1.0 / (exp(-0.1 * v - 3.5) + 1.0);

        a_1 = -(alpha + beta) * q10;
        ba_1 = alpha * q10 / a_1;
        ll2 = a_1 * dt;
        ll3 = (1.0 + 0.5 * ll2) / (1.0 - 0.5 * ll2);

        state.h[tid] = -ba_1 + (state.h[tid] + ba_1) * ll3;

        //---------------------------------------------------------------------
        // Potassium activation (n gate)
        // dn/dt = alpha_n(V) * (1-n) - beta_n(V) * n
        //---------------------------------------------------------------------
        alpha = 0.1 * math::exprelr(-0.1 * v - 5.5);
        beta = 0.125 * exp(-0.0125 * v - 0.8125);

        a_2 = -(alpha + beta) * q10;
        ba_2 = alpha * q10 / a_2;
        ll4 = a_2 * dt;
        ll5 = (1.0 + 0.5 * ll4) / (1.0 - 0.5 * ll4);

        state.n[tid] = -ba_2 + (state.n[tid] + ba_2) * ll5;
    }
}

//=============================================================================
// INITIALIZATION KERNEL
//=============================================================================
// Sets initial values for gating variables based on steady-state at given voltage

__global__
void hh_init(HHState state, double celsius) {
    const int tid = threadIdx.x + blockDim.x * blockIdx.x;

    if (tid < state.n_cells) {
        const int node_idx = state.node_index[tid];
        const double v = state.v[node_idx];
        double alpha, beta;

        // Temperature correction factor: Q10 = 3
        state.q10[tid] = exp(1.0986122886681098 * (0.1 * celsius - 0.63));

        // Initialize m to steady state
        alpha = math::exprelr(-0.1 * v - 4.0);
        beta = 4.0 * exp(-(v + 65.0) * 0.055555555555555552);
        state.m[tid] = alpha / (alpha + beta);

        // Initialize h to steady state
        alpha = 0.07 * exp(-0.05 * v - 3.25);
        beta = 1.0 / (exp(-0.1 * v - 3.5) + 1.0);
        state.h[tid] = alpha / (alpha + beta);

        // Initialize n to steady state
        alpha = 0.1 * math::exprelr(-0.1 * v - 5.5);
        beta = 0.125 * exp(-0.0125 * v - 0.8125);
        state.n[tid] = alpha / (alpha + beta);
    }
}

//=============================================================================
// HOST CODE FOR TESTING
//=============================================================================

void check_cuda_error(const char* msg) {
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error (%s): %s\n", msg, cudaGetErrorString(err));
        exit(1);
    }
}

int main(int argc, char** argv) {
    // Problem size - adjust based on your testing needs
    const int n_cells = (argc > 1) ? atoi(argv[1]) : 100000;
    const double dt = 0.025;  // ms (typical timestep)
    const double celsius = 37.0;  // degC (body temperature)
    const int n_steps = 1000;  // Number of timesteps to run

    printf("==========================================\n");
    printf("Hodgkin-Huxley Kernel Benchmark\n");
    printf("==========================================\n");
    printf("Number of cells:     %d\n", n_cells);
    printf("Timestep (dt):       %.3f ms\n", dt);
    printf("Number of steps:     %d\n", n_steps);
    printf("Total sim time:      %.1f ms\n", dt * n_steps);
    printf("==========================================\n\n");

    // Allocate host memory
    size_t size_double = n_cells * sizeof(double);
    size_t size_int = n_cells * sizeof(int);

    double *h_m = (double*)malloc(size_double);
    double *h_h = (double*)malloc(size_double);
    double *h_n = (double*)malloc(size_double);
    double *h_q10 = (double*)malloc(size_double);
    double *h_v = (double*)malloc(size_double);
    int *h_node_index = (int*)malloc(size_int);

    // Initialize with test data
    for (int i = 0; i < n_cells; i++) {
        h_v[i] = -65.0 + 30.0 * sin(0.001 * i);  // Voltage pattern
        h_node_index[i] = i;  // Identity mapping (coalesced case)
        // For non-coalesced test, use: h_node_index[i] = (i * 7919) % n_cells;
    }

    // Allocate device memory
    HHState d_state;
    d_state.n_cells = n_cells;
    d_state.dt = dt;

    cudaMalloc(&d_state.m, size_double);
    cudaMalloc(&d_state.h, size_double);
    cudaMalloc(&d_state.n, size_double);
    cudaMalloc(&d_state.q10, size_double);
    cudaMalloc(&d_state.v, size_double);
    cudaMalloc(&d_state.node_index, size_int);
    check_cuda_error("malloc");

    // Copy input data to device
    cudaMemcpy(d_state.v, h_v, size_double, cudaMemcpyHostToDevice);
    cudaMemcpy(d_state.node_index, h_node_index, size_int, cudaMemcpyHostToDevice);
    check_cuda_error("memcpy H2D");

    // Launch configuration
    const int block_size = 128;  // OPTIMIZATION TARGET: Tune this
    const int grid_size = (n_cells + block_size - 1) / block_size;

    printf("Launch config: %d blocks x %d threads = %d threads\n",
           grid_size, block_size, grid_size * block_size);
    printf("==========================================\n\n");

    // Initialize state
    hh_init<<<grid_size, block_size>>>(d_state, celsius);
    check_cuda_error("init kernel");
    cudaDeviceSynchronize();

    // Warm-up run
    for (int step = 0; step < 10; step++) {
        hh_advance_state<<<grid_size, block_size>>>(d_state);
    }
    cudaDeviceSynchronize();

    // Timed run
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for (int step = 0; step < n_steps; step++) {
        hh_advance_state<<<grid_size, block_size>>>(d_state);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    check_cuda_error("advance_state kernel");

    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    // Copy results back
    cudaMemcpy(h_m, d_state.m, size_double, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_h, d_state.h, size_double, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_n, d_state.n, size_double, cudaMemcpyDeviceToHost);
    check_cuda_error("memcpy D2H");

    // Results
    printf("PERFORMANCE RESULTS:\n");
    printf("==========================================\n");
    printf("Total kernel time:   %.3f ms\n", milliseconds);
    printf("Time per step:       %.6f ms\n", milliseconds / n_steps);
    printf("Time per cell-step:  %.6f us\n",
           (milliseconds * 1000.0) / (n_steps * n_cells));
    printf("Cell-steps/second:   %.3e\n",
           (double)n_cells * n_steps / (milliseconds / 1000.0));
    printf("==========================================\n\n");

    // Validation: Print sample results
    printf("SAMPLE RESULTS (first 5 cells):\n");
    printf("==========================================\n");
    printf("Cell    m        h        n\n");
    for (int i = 0; i < 5 && i < n_cells; i++) {
        printf("%4d  %.4f   %.4f   %.4f\n", i, h_m[i], h_h[i], h_n[i]);
    }
    printf("==========================================\n\n");

    // Validation: Check that results are reasonable
    bool valid = true;
    for (int i = 0; i < n_cells; i++) {
        if (h_m[i] < 0.0 || h_m[i] > 1.0 ||
            h_h[i] < 0.0 || h_h[i] > 1.0 ||
            h_n[i] < 0.0 || h_n[i] > 1.0) {
            valid = false;
            printf("ERROR: Invalid gating variable at cell %d\n", i);
            break;
        }
    }

    if (valid) {
        printf("✓ Results are valid (all gating variables in [0,1])\n\n");
    }

    printf("OPTIMIZATION TIPS:\n");
    printf("==========================================\n");
    printf("1. Profile with: ncu --set full ./a.out\n");
    printf("2. Check occupancy, register usage, memory throughput\n");
    printf("3. Try different block sizes (64, 128, 256, 512)\n");
    printf("4. Experiment with float vs double precision\n");
    printf("5. Optimize memory access patterns (node_index indirection)\n");
    printf("6. Reduce register pressure (fewer temporary variables)\n");
    printf("7. Use CUDA math intrinsics (__exp, __fma, etc.)\n");
    printf("==========================================\n");

    // Cleanup
    cudaFree(d_state.m);
    cudaFree(d_state.h);
    cudaFree(d_state.n);
    cudaFree(d_state.q10);
    cudaFree(d_state.v);
    cudaFree(d_state.node_index);

    free(h_m);
    free(h_h);
    free(h_n);
    free(h_q10);
    free(h_v);
    free(h_node_index);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}

//=============================================================================
// COMPILATION AND PROFILING INSTRUCTIONS
//=============================================================================
/*

COMPILE:
--------
nvcc -O3 -arch=sm_90 use_this.cu -o hh_kernel

For H100 (compute capability 9.0):
nvcc -O3 -arch=sm_90 -use_fast_math use_this.cu -o hh_kernel

RUN:
----
./hh_kernel              # Default: 100,000 cells
./hh_kernel 1000000      # 1 million cells

PROFILE WITH NSIGHT COMPUTE:
----------------------------
ncu --set full -o profile ./hh_kernel 1000000

Then open profile.ncu-rep in Nsight Compute GUI

QUICK METRICS:
--------------
ncu --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed,\
              dram__throughput.avg.pct_of_peak_sustained_elapsed,\
              smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct,\
              launch__registers_per_thread \
    ./hh_kernel 1000000

KEY METRICS TO OPTIMIZE:
------------------------
1. Compute Throughput (SM Utilization) - target >80%
2. Memory Throughput (DRAM Utilization) - check if memory bound
3. Global Load Efficiency - should be >80% (coalescing)
4. Registers per thread - lower is better for occupancy
5. Achieved Occupancy - target >50%

*/
