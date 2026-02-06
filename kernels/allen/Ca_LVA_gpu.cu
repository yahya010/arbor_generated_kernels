#include <arbor/gpu/gpu_common.hpp>
#include <arbor/gpu/math_cu.hpp>
#include <arbor/gpu/reduce_by_key.hpp>
#include <arbor/mechanism_abi.h>

namespace arb {
namespace allen_catalogue {

#define PPACK_IFACE_BLOCK \
auto  _pp_var_width             __attribute__((unused)) = params_.width;\
auto  _pp_var_n_detectors       __attribute__((unused)) = params_.n_detectors;\
auto  _pp_var_dt                __attribute__((unused)) = params_.dt;\
arb_index_type * __restrict__ _pp_var_vec_ci            __attribute__((unused)) = params_.vec_ci;\
arb_value_type * __restrict__ _pp_var_vec_v             __attribute__((unused)) = params_.vec_v;\
arb_value_type * __restrict__ _pp_var_vec_i             __attribute__((unused)) = params_.vec_i;\
arb_value_type * __restrict__ _pp_var_vec_g             __attribute__((unused)) = params_.vec_g;\
arb_value_type * __restrict__ _pp_var_temperature_degC  __attribute__((unused)) = params_.temperature_degC;\
arb_value_type * __restrict__ _pp_var_diam_um           __attribute__((unused)) = params_.diam_um;\
arb_value_type * __restrict__ _pp_var_area_um2          __attribute__((unused)) = params_.area_um2;\
arb_value_type * __restrict__ _pp_var_time_since_spike  __attribute__((unused)) = params_.time_since_spike;\
arb_index_type * __restrict__ _pp_var_node_index        __attribute__((unused)) = params_.node_index;\
arb_index_type * __restrict__ _pp_var_peer_index        __attribute__((unused)) = params_.peer_index;\
arb_index_type * __restrict__ _pp_var_multiplicity      __attribute__((unused)) = params_.multiplicity;\
arb_value_type ** __restrict__ _pp_var_state_vars        __attribute__((unused)) = params_.state_vars;\
arb_value_type * __restrict__ _pp_var_weight            __attribute__((unused)) = params_.weight;\
auto& _pp_var_events            __attribute__((unused)) = params_.events;\
auto& _pp_var_mechanism_id      __attribute__((unused)) = params_.mechanism_id;\
auto const * const * _pp_var_random_numbers  __attribute__((unused)) = params_.random_numbers;\
arb_value_type * __restrict__ _pp_var_m __attribute__((unused)) = params_.state_vars[0];\
arb_value_type * __restrict__ _pp_var_h __attribute__((unused)) = params_.state_vars[1];\
arb_value_type * __restrict__ _pp_var_qt __attribute__((unused)) = params_.state_vars[2];\
arb_value_type * __restrict__ _pp_var_gbar __attribute__((unused)) = params_.parameters[0];\
auto& _pp_var_ion_ca __attribute__((unused)) = params_.ion_states[0];\
arb_index_type * __restrict__ _pp_var_ion_ca_index __attribute__((unused)) = params_.ion_states[0].index;\
//End of IFACEBLOCK

namespace {

using ::arb::gpu::exprelr;
using ::arb::gpu::safeinv;
using ::arb::gpu::min;
using ::arb::gpu::max;

__global__
void init(arb_mechanism_ppack params_) {
    int n_ = params_.width;
    int tid_ = threadIdx.x + blockDim.x*blockIdx.x;
    PPACK_IFACE_BLOCK;
    if (tid_<n_) {
        auto node_indexi_ = _pp_var_node_index[tid_];
        arb_value_type v = _pp_var_vec_v[node_indexi_];
        arb_value_type celsius = _pp_var_temperature_degC[node_indexi_];
        _pp_var_qt[tid_] = exp( 0.83290912293510388*((celsius- 21.0)* 0.10000000000000001));
        _pp_var_m[tid_] =  1.0/( 1.0+exp( -(v+ 40.0)* 0.16666666666666666));
        _pp_var_h[tid_] =  1.0/( 1.0+exp((v+ 90.0)* 0.15625));
    }
}

__global__
void multiply(arb_mechanism_ppack params_) {
    PPACK_IFACE_BLOCK;
    auto tid_ = threadIdx.x + blockDim.x*blockIdx.x;
    auto idx_ = blockIdx.y;    if(tid_<_pp_var_width) {
        _pp_var_state_vars[idx_][tid_] *= _pp_var_multiplicity[tid_];
    }
}

__global__
void advance_state(arb_mechanism_ppack params_) {
    int n_ = params_.width;
    int tid_ = threadIdx.x + blockDim.x*blockIdx.x;
    PPACK_IFACE_BLOCK;
    if (tid_<n_) {
        auto node_indexi_ = _pp_var_node_index[tid_];
        arb_value_type v = _pp_var_vec_v[node_indexi_];
        arb_value_type ba_1_, a_0_, mRat, hRat, ll0_, a_1_, ba_0_, ll2_, ll4_, ll1_, ll3_, ll5_;
        ll5_ =  0.;
        ll4_ =  0.;
        ll3_ =  0.;
        ll2_ =  0.;
        ll1_ =  0.;
        ll0_ =  0.;
        mRat = _pp_var_qt[tid_]/( 5.0+ 20.0/( 1.0+exp((v+ 35.0)* 0.20000000000000001)));
        hRat = _pp_var_qt[tid_]/( 20.0+ 50.0/( 1.0+exp((v+ 50.0)* 0.14285714285714285)));
        ll0_ =  1.0/( 1.0+exp( -(v+ 40.0)* 0.16666666666666666));
        a_0_ =  -1.0*mRat;
        ba_0_ = ll0_*mRat/a_0_;
        ll2_ = a_0_*_pp_var_dt;
        ll3_ = ( 1.0+ 0.5*ll2_)/( 1.0- 0.5*ll2_);
        _pp_var_m[tid_] =  -ba_0_+(_pp_var_m[tid_]+ba_0_)*ll3_;
        ll1_ =  1.0/( 1.0+exp((v+ 90.0)* 0.15625));
        a_1_ =  -1.0*hRat;
        ba_1_ = ll1_*hRat/a_1_;
        ll4_ = a_1_*_pp_var_dt;
        ll5_ = ( 1.0+ 0.5*ll4_)/( 1.0- 0.5*ll4_);
        _pp_var_h[tid_] =  -ba_1_+(_pp_var_h[tid_]+ba_1_)*ll5_;
    }
}

__global__
void compute_currents(arb_mechanism_ppack params_) {
    int n_ = params_.width;
    int tid_ = threadIdx.x + blockDim.x*blockIdx.x;
    PPACK_IFACE_BLOCK;
    if (tid_<n_) {
        auto ion_ca_indexi_ = _pp_var_ion_ca_index[tid_];
        auto node_indexi_ = _pp_var_node_index[tid_];
        arb_value_type conductivity_ = 0;
        arb_value_type current_ = 0;
        arb_value_type eca = _pp_var_ion_ca.reversal_potential[ion_ca_indexi_];
        arb_value_type v = _pp_var_vec_v[node_indexi_];
        arb_value_type ica = 0;
        arb_value_type g;
        g = _pp_var_gbar[tid_]*_pp_var_m[tid_]*_pp_var_m[tid_]*_pp_var_h[tid_];
        ica = g*(v-eca);
        current_ = ica;
        conductivity_ = g;
        _pp_var_vec_g[node_indexi_] = fma(10.0*_pp_var_weight[tid_], conductivity_, _pp_var_vec_g[node_indexi_]);
        _pp_var_vec_i[node_indexi_] = fma(10.0*_pp_var_weight[tid_], current_, _pp_var_vec_i[node_indexi_]);
        _pp_var_ion_ca.current_density[ion_ca_indexi_] = fma(10.0*_pp_var_weight[tid_], ica, _pp_var_ion_ca.current_density[ion_ca_indexi_]);
    }
}

} // namespace

void mechanism_Ca_LVA_gpu_init_(arb_mechanism_ppack* p) {
    auto n = p->width;
    unsigned block_dim = 128;
    unsigned grid_dim = ::arb::gpu::impl::block_count(n, block_dim);
    ::arb::gpu::launch(grid_dim, block_dim, init, *p);
    if (!p->multiplicity) return;
    ::arb::gpu::launch({grid_dim, 2}, block_dim, multiply, *p);
}

void mechanism_Ca_LVA_gpu_compute_currents_(arb_mechanism_ppack* p) {
    auto n = p->width;
    ::arb::gpu::launch_1d(n, 128, compute_currents, *p);
}

void mechanism_Ca_LVA_gpu_advance_state_(arb_mechanism_ppack* p) {
    auto n = p->width;
    ::arb::gpu::launch_1d(n, 128, advance_state, *p);
}

void mechanism_Ca_LVA_gpu_write_ions_(arb_mechanism_ppack* p) {}

void mechanism_Ca_LVA_gpu_post_event_(arb_mechanism_ppack* p) {}
void mechanism_Ca_LVA_gpu_apply_events_(arb_mechanism_ppack* p, arb_deliverable_event_stream* events) {}

} // namespace allen_catalogue
} // namespace arb
