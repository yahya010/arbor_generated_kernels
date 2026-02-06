#include <arbor/gpu/gpu_common.hpp>
#include <arbor/gpu/math_cu.hpp>
#include <arbor/gpu/reduce_by_key.hpp>
#include <arbor/mechanism_abi.h>

namespace arb {
namespace default_catalogue {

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
auto _pp_var_a0m __attribute__((unused)) = params_.globals[0];\
auto _pp_var_vhalfm __attribute__((unused)) = params_.globals[1];\
auto _pp_var_zetam __attribute__((unused)) = params_.globals[2];\
auto _pp_var_gmm __attribute__((unused)) = params_.globals[3];\
auto _pp_var_a0h __attribute__((unused)) = params_.globals[4];\
auto _pp_var_vhalfh __attribute__((unused)) = params_.globals[5];\
auto _pp_var_zetah __attribute__((unused)) = params_.globals[6];\
auto _pp_var_gmh __attribute__((unused)) = params_.globals[7];\
auto _pp_var_sha __attribute__((unused)) = params_.globals[8];\
auto _pp_var_shi __attribute__((unused)) = params_.globals[9];\
auto const * const * _pp_var_random_numbers  __attribute__((unused)) = params_.random_numbers;\
arb_value_type * __restrict__ _pp_var_m __attribute__((unused)) = params_.state_vars[0];\
arb_value_type * __restrict__ _pp_var_h __attribute__((unused)) = params_.state_vars[1];\
arb_value_type * __restrict__ _pp_var_gbar __attribute__((unused)) = params_.parameters[0];\
auto& _pp_var_ion_k __attribute__((unused)) = params_.ion_states[0];\
arb_index_type * __restrict__ _pp_var_ion_k_index __attribute__((unused)) = params_.ion_states[0].index;\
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
        _pp_var_m[tid_] =  1.0/( 1.0+exp( -(v-_pp_var_sha- 7.5999999999999996)* 0.071428571428571425));
        _pp_var_h[tid_] =  1.0/( 1.0+exp((v-_pp_var_shi+ 47.399999999999999)* 0.16666666666666666));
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
        arb_value_type celsius = _pp_var_temperature_degC[node_indexi_];
        arb_value_type ba_1_, a_0_, ll9_, ll8_, ll0_, ll7_, a_1_, ll6_, ll3_, ll1_, ba_0_, ll5_, ll4_, ll2_, qt;
        ll9_ =  0.;
        ll8_ =  0.;
        ll7_ =  0.;
        ll6_ =  0.;
        ll5_ =  0.;
        ll4_ =  0.;
        ll3_ =  0.;
        ll2_ =  0.;
        ll1_ =  0.;
        ll0_ =  0.;
        qt = exp( 1.0986122886681098*((celsius- 24.0)* 0.10000000000000001));
        ll0_ =  1.0/( 1.0+exp( -(v-_pp_var_sha- 7.5999999999999996)* 0.071428571428571425));
        ll1_ = exp(_pp_var_zetam*(v-_pp_var_vhalfm));
        ll2_ = exp(_pp_var_zetam*_pp_var_gmm*(v-_pp_var_vhalfm));
        a_0_ =  -1.0*qt*_pp_var_a0m*( 1.0+ll1_)/ll2_;
        ba_0_ = ll0_*qt*_pp_var_a0m*( 1.0+ll1_)/ll2_/a_0_;
        ll6_ = a_0_*_pp_var_dt;
        ll7_ = ( 1.0+ 0.5*ll6_)/( 1.0- 0.5*ll6_);
        _pp_var_m[tid_] =  -ba_0_+(_pp_var_m[tid_]+ba_0_)*ll7_;
        ll3_ =  1.0/( 1.0+exp((v-_pp_var_shi+ 47.399999999999999)* 0.16666666666666666));
        ll4_ = exp(_pp_var_zetah*(v-_pp_var_vhalfh));
        ll5_ = exp(_pp_var_zetah*_pp_var_gmh*(v-_pp_var_vhalfh));
        a_1_ =  -1.0*qt*_pp_var_a0h*( 1.0+ll4_)/ll5_;
        ba_1_ = ll3_*qt*_pp_var_a0h*( 1.0+ll4_)/ll5_/a_1_;
        ll8_ = a_1_*_pp_var_dt;
        ll9_ = ( 1.0+ 0.5*ll8_)/( 1.0- 0.5*ll8_);
        _pp_var_h[tid_] =  -ba_1_+(_pp_var_h[tid_]+ba_1_)*ll9_;
    }
}

__global__
void compute_currents(arb_mechanism_ppack params_) {
    int n_ = params_.width;
    int tid_ = threadIdx.x + blockDim.x*blockIdx.x;
    PPACK_IFACE_BLOCK;
    if (tid_<n_) {
        auto ion_k_indexi_ = _pp_var_ion_k_index[tid_];
        auto node_indexi_ = _pp_var_node_index[tid_];
        arb_value_type conductivity_ = 0;
        arb_value_type current_ = 0;
        arb_value_type ek = _pp_var_ion_k.reversal_potential[ion_k_indexi_];
        arb_value_type v = _pp_var_vec_v[node_indexi_];
        arb_value_type ik = 0;
        ik = _pp_var_gbar[tid_]*_pp_var_m[tid_]*_pp_var_h[tid_]*(v-ek);
        current_ = ik;
        conductivity_ = _pp_var_gbar[tid_]*_pp_var_m[tid_]*_pp_var_h[tid_];
        _pp_var_vec_g[node_indexi_] = fma(10.0*_pp_var_weight[tid_], conductivity_, _pp_var_vec_g[node_indexi_]);
        _pp_var_vec_i[node_indexi_] = fma(10.0*_pp_var_weight[tid_], current_, _pp_var_vec_i[node_indexi_]);
        _pp_var_ion_k.current_density[ion_k_indexi_] = fma(10.0*_pp_var_weight[tid_], ik, _pp_var_ion_k.current_density[ion_k_indexi_]);
    }
}

} // namespace

void mechanism_kamt_gpu_init_(arb_mechanism_ppack* p) {
    auto n = p->width;
    unsigned block_dim = 128;
    unsigned grid_dim = ::arb::gpu::impl::block_count(n, block_dim);
    ::arb::gpu::launch(grid_dim, block_dim, init, *p);
    if (!p->multiplicity) return;
    ::arb::gpu::launch({grid_dim, 2}, block_dim, multiply, *p);
}

void mechanism_kamt_gpu_compute_currents_(arb_mechanism_ppack* p) {
    auto n = p->width;
    ::arb::gpu::launch_1d(n, 128, compute_currents, *p);
}

void mechanism_kamt_gpu_advance_state_(arb_mechanism_ppack* p) {
    auto n = p->width;
    ::arb::gpu::launch_1d(n, 128, advance_state, *p);
}

void mechanism_kamt_gpu_write_ions_(arb_mechanism_ppack* p) {}

void mechanism_kamt_gpu_post_event_(arb_mechanism_ppack* p) {}
void mechanism_kamt_gpu_apply_events_(arb_mechanism_ppack* p, arb_deliverable_event_stream* events) {}

} // namespace default_catalogue
} // namespace arb
