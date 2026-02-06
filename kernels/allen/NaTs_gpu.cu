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
auto _pp_var_malphaF __attribute__((unused)) = params_.globals[0];\
auto _pp_var_mbetaF __attribute__((unused)) = params_.globals[1];\
auto _pp_var_mvhalf __attribute__((unused)) = params_.globals[2];\
auto _pp_var_mk __attribute__((unused)) = params_.globals[3];\
auto _pp_var_halphaF __attribute__((unused)) = params_.globals[4];\
auto _pp_var_hbetaF __attribute__((unused)) = params_.globals[5];\
auto _pp_var_hvhalf __attribute__((unused)) = params_.globals[6];\
auto _pp_var_hk __attribute__((unused)) = params_.globals[7];\
auto const * const * _pp_var_random_numbers  __attribute__((unused)) = params_.random_numbers;\
arb_value_type * __restrict__ _pp_var_m __attribute__((unused)) = params_.state_vars[0];\
arb_value_type * __restrict__ _pp_var_h __attribute__((unused)) = params_.state_vars[1];\
arb_value_type * __restrict__ _pp_var_qt __attribute__((unused)) = params_.state_vars[2];\
arb_value_type * __restrict__ _pp_var_gbar __attribute__((unused)) = params_.parameters[0];\
auto& _pp_var_ion_na __attribute__((unused)) = params_.ion_states[0];\
arb_index_type * __restrict__ _pp_var_ion_na_index __attribute__((unused)) = params_.ion_states[0].index;\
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
        arb_value_type celsius = _pp_var_temperature_degC[node_indexi_];
        arb_value_type v = _pp_var_vec_v[node_indexi_];
        arb_value_type r_7_, ha, r_4_, ma, hb, mb, r_0_, r_1_, r_2_, r_3_, r_5_, r_6_;
        _pp_var_qt[tid_] = exp( 0.83290912293510388*((celsius- 23.0)* 0.10000000000000001));
        r_0_ =  0.;
        r_1_ =  0.;
        r_1_ =  -(v-_pp_var_mvhalf);
        r_0_ = _pp_var_mk*exprelr(r_1_/_pp_var_mk);
        ma = _pp_var_malphaF*r_0_;
        r_2_ =  0.;
        r_3_ =  0.;
        r_3_ = v-_pp_var_hvhalf;
        r_2_ = _pp_var_hk*exprelr(r_3_/_pp_var_hk);
        ha = _pp_var_halphaF*r_2_;
        r_4_ =  0.;
        r_5_ =  0.;
        r_5_ = v-_pp_var_mvhalf;
        r_4_ = _pp_var_mk*exprelr(r_5_/_pp_var_mk);
        mb = _pp_var_mbetaF*r_4_;
        r_6_ =  0.;
        r_7_ =  0.;
        r_7_ =  -(v-_pp_var_hvhalf);
        r_6_ = _pp_var_hk*exprelr(r_7_/_pp_var_hk);
        hb = _pp_var_hbetaF*r_6_;
        _pp_var_m[tid_] = ma/(ma+mb);
        _pp_var_h[tid_] = ha/(ha+hb);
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
        arb_value_type ba_1_, ba_0_, a_0_, a_1_, r_7_, r_6_, r_5_, r_4_, ll1_, ma, ll2_, r_0_, r_1_, ll0_, ha, mb, hb, r_2_, ll3_, r_3_;
        ll3_ =  0.;
        ll2_ =  0.;
        ll1_ =  0.;
        ll0_ =  0.;
        r_0_ =  0.;
        r_1_ =  0.;
        r_1_ =  -(v-_pp_var_mvhalf);
        r_0_ = _pp_var_mk*exprelr(r_1_/_pp_var_mk);
        ma = _pp_var_malphaF*r_0_;
        r_2_ =  0.;
        r_3_ =  0.;
        r_3_ = v-_pp_var_hvhalf;
        r_2_ = _pp_var_hk*exprelr(r_3_/_pp_var_hk);
        ha = _pp_var_halphaF*r_2_;
        r_4_ =  0.;
        r_5_ =  0.;
        r_5_ = v-_pp_var_mvhalf;
        r_4_ = _pp_var_mk*exprelr(r_5_/_pp_var_mk);
        mb = _pp_var_mbetaF*r_4_;
        r_6_ =  0.;
        r_7_ =  0.;
        r_7_ =  -(v-_pp_var_hvhalf);
        r_6_ = _pp_var_hk*exprelr(r_7_/_pp_var_hk);
        hb = _pp_var_hbetaF*r_6_;
        a_0_ =  -(ma+mb)*_pp_var_qt[tid_];
        ba_0_ = ma*_pp_var_qt[tid_]/a_0_;
        ll0_ = a_0_*_pp_var_dt;
        ll1_ = ( 1.0+ 0.5*ll0_)/( 1.0- 0.5*ll0_);
        _pp_var_m[tid_] =  -ba_0_+(_pp_var_m[tid_]+ba_0_)*ll1_;
        a_1_ =  -(ha+hb)*_pp_var_qt[tid_];
        ba_1_ = ha*_pp_var_qt[tid_]/a_1_;
        ll2_ = a_1_*_pp_var_dt;
        ll3_ = ( 1.0+ 0.5*ll2_)/( 1.0- 0.5*ll2_);
        _pp_var_h[tid_] =  -ba_1_+(_pp_var_h[tid_]+ba_1_)*ll3_;
    }
}

__global__
void compute_currents(arb_mechanism_ppack params_) {
    int n_ = params_.width;
    int tid_ = threadIdx.x + blockDim.x*blockIdx.x;
    PPACK_IFACE_BLOCK;
    if (tid_<n_) {
        auto ion_na_indexi_ = _pp_var_ion_na_index[tid_];
        auto node_indexi_ = _pp_var_node_index[tid_];
        arb_value_type conductivity_ = 0;
        arb_value_type current_ = 0;
        arb_value_type ena = _pp_var_ion_na.reversal_potential[ion_na_indexi_];
        arb_value_type v = _pp_var_vec_v[node_indexi_];
        arb_value_type ina = 0;
        arb_value_type g;
        g = _pp_var_gbar[tid_]*_pp_var_m[tid_]*_pp_var_m[tid_]*_pp_var_m[tid_]*_pp_var_h[tid_];
        ina = g*(v-ena);
        current_ = ina;
        conductivity_ = g;
        _pp_var_vec_g[node_indexi_] = fma(10.0*_pp_var_weight[tid_], conductivity_, _pp_var_vec_g[node_indexi_]);
        _pp_var_vec_i[node_indexi_] = fma(10.0*_pp_var_weight[tid_], current_, _pp_var_vec_i[node_indexi_]);
        _pp_var_ion_na.current_density[ion_na_indexi_] = fma(10.0*_pp_var_weight[tid_], ina, _pp_var_ion_na.current_density[ion_na_indexi_]);
    }
}

} // namespace

void mechanism_NaTs_gpu_init_(arb_mechanism_ppack* p) {
    auto n = p->width;
    unsigned block_dim = 128;
    unsigned grid_dim = ::arb::gpu::impl::block_count(n, block_dim);
    ::arb::gpu::launch(grid_dim, block_dim, init, *p);
    if (!p->multiplicity) return;
    ::arb::gpu::launch({grid_dim, 2}, block_dim, multiply, *p);
}

void mechanism_NaTs_gpu_compute_currents_(arb_mechanism_ppack* p) {
    auto n = p->width;
    ::arb::gpu::launch_1d(n, 128, compute_currents, *p);
}

void mechanism_NaTs_gpu_advance_state_(arb_mechanism_ppack* p) {
    auto n = p->width;
    ::arb::gpu::launch_1d(n, 128, advance_state, *p);
}

void mechanism_NaTs_gpu_write_ions_(arb_mechanism_ppack* p) {}

void mechanism_NaTs_gpu_post_event_(arb_mechanism_ppack* p) {}
void mechanism_NaTs_gpu_apply_events_(arb_mechanism_ppack* p, arb_deliverable_event_stream* events) {}

} // namespace allen_catalogue
} // namespace arb
