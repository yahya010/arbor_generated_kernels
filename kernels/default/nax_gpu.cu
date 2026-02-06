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
auto _pp_var_tha __attribute__((unused)) = params_.globals[0];\
auto _pp_var_qa __attribute__((unused)) = params_.globals[1];\
auto _pp_var_Ra __attribute__((unused)) = params_.globals[2];\
auto _pp_var_Rb __attribute__((unused)) = params_.globals[3];\
auto _pp_var_thi1 __attribute__((unused)) = params_.globals[4];\
auto _pp_var_thi2 __attribute__((unused)) = params_.globals[5];\
auto _pp_var_qd __attribute__((unused)) = params_.globals[6];\
auto _pp_var_qg __attribute__((unused)) = params_.globals[7];\
auto _pp_var_mmin __attribute__((unused)) = params_.globals[8];\
auto _pp_var_hmin __attribute__((unused)) = params_.globals[9];\
auto _pp_var_q10 __attribute__((unused)) = params_.globals[10];\
auto _pp_var_Rg __attribute__((unused)) = params_.globals[11];\
auto _pp_var_Rd __attribute__((unused)) = params_.globals[12];\
auto _pp_var_thinf __attribute__((unused)) = params_.globals[13];\
auto _pp_var_qinf __attribute__((unused)) = params_.globals[14];\
auto const * const * _pp_var_random_numbers  __attribute__((unused)) = params_.random_numbers;\
arb_value_type * __restrict__ _pp_var_m __attribute__((unused)) = params_.state_vars[0];\
arb_value_type * __restrict__ _pp_var_h __attribute__((unused)) = params_.state_vars[1];\
arb_value_type * __restrict__ _pp_var_sh __attribute__((unused)) = params_.parameters[0];\
arb_value_type * __restrict__ _pp_var_gbar __attribute__((unused)) = params_.parameters[1];\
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
        arb_value_type v = _pp_var_vec_v[node_indexi_];
        arb_value_type u, b, a, ll0_, ll1_;
        ll1_ =  0.;
        ll0_ =  0.;
        u = _pp_var_tha+_pp_var_sh[tid_]-v;
        a = _pp_var_Ra*_pp_var_qa*exprelr(u/_pp_var_qa);
        ll0_ =  -u;
        b = _pp_var_Rb*_pp_var_qa*exprelr(ll0_/_pp_var_qa);
        _pp_var_m[tid_] = a/(a+b);
        u = _pp_var_thi1+_pp_var_sh[tid_]-v;
        a = _pp_var_Rd*_pp_var_qd*exprelr(u/_pp_var_qd);
        ll1_ =  -u;
        b = _pp_var_Rg*_pp_var_qg*exprelr(ll1_/_pp_var_qg);
        _pp_var_h[tid_] =  1.0/( 1.0+exp((v-_pp_var_thinf-_pp_var_sh[tid_])/_pp_var_qinf));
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
        arb_value_type a_1_, a_0_, u, ll3_, b_1_, ll1_, ll5_, ll4_, ll2_, ll0_, iq, a, b_0_, htau, b, hinf, minf, mtau;
        ll5_ =  0.;
        ll4_ =  0.;
        ll3_ =  0.;
        ll2_ =  0.;
        ll1_ =  0.;
        ll0_ =  0.;
        iq = exp(log(_pp_var_q10)*( -0.10000000000000001*(celsius- 24.0)));
        u = _pp_var_tha+_pp_var_sh[tid_]-v;
        a = _pp_var_Ra*_pp_var_qa*exprelr(u/_pp_var_qa);
        ll0_ =  -u;
        b = _pp_var_Rb*_pp_var_qa*exprelr(ll0_/_pp_var_qa);
        mtau = max(iq/(a+b), _pp_var_mmin);
        minf = a/(a+b);
        u = _pp_var_thi1+_pp_var_sh[tid_]-v;
        a = _pp_var_Rd*_pp_var_qd*exprelr(u/_pp_var_qd);
        ll1_ =  -u;
        b = _pp_var_Rg*_pp_var_qg*exprelr(ll1_/_pp_var_qg);
        htau = max(iq/(a+b), _pp_var_hmin);
        hinf =  1.0/( 1.0+exp((v-_pp_var_thinf-_pp_var_sh[tid_])/_pp_var_qinf));
        a_0_ = mtau;
        b_0_ = minf;
        ll2_ =  -_pp_var_dt/a_0_;
        ll3_ = ( 1.0+ 0.5*ll2_)/( 1.0- 0.5*ll2_);
        _pp_var_m[tid_] = b_0_+(_pp_var_m[tid_]-b_0_)*ll3_;
        a_1_ = htau;
        b_1_ = hinf;
        ll4_ =  -_pp_var_dt/a_1_;
        ll5_ = ( 1.0+ 0.5*ll4_)/( 1.0- 0.5*ll4_);
        _pp_var_h[tid_] = b_1_+(_pp_var_h[tid_]-b_1_)*ll5_;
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
        arb_value_type current_ = 0;
        arb_value_type ena = _pp_var_ion_na.reversal_potential[ion_na_indexi_];
        arb_value_type v = _pp_var_vec_v[node_indexi_];
        arb_value_type ina = 0;
        arb_value_type conductivity_ = 0;
        arb_value_type gna;
        gna = _pp_var_gbar[tid_]*_pp_var_m[tid_]*_pp_var_m[tid_]*_pp_var_m[tid_]*_pp_var_h[tid_];
        ina = gna*(v-ena);
        current_ = ina;
        conductivity_ = gna;
        _pp_var_vec_i[node_indexi_] = fma(10.0*_pp_var_weight[tid_], current_, _pp_var_vec_i[node_indexi_]);
        _pp_var_ion_na.current_density[ion_na_indexi_] = fma(10.0*_pp_var_weight[tid_], ina, _pp_var_ion_na.current_density[ion_na_indexi_]);
        _pp_var_vec_g[node_indexi_] = fma(10.0*_pp_var_weight[tid_], conductivity_, _pp_var_vec_g[node_indexi_]);
    }
}

} // namespace

void mechanism_nax_gpu_init_(arb_mechanism_ppack* p) {
    auto n = p->width;
    unsigned block_dim = 128;
    unsigned grid_dim = ::arb::gpu::impl::block_count(n, block_dim);
    ::arb::gpu::launch(grid_dim, block_dim, init, *p);
    if (!p->multiplicity) return;
    ::arb::gpu::launch({grid_dim, 2}, block_dim, multiply, *p);
}

void mechanism_nax_gpu_compute_currents_(arb_mechanism_ppack* p) {
    auto n = p->width;
    ::arb::gpu::launch_1d(n, 128, compute_currents, *p);
}

void mechanism_nax_gpu_advance_state_(arb_mechanism_ppack* p) {
    auto n = p->width;
    ::arb::gpu::launch_1d(n, 128, advance_state, *p);
}

void mechanism_nax_gpu_write_ions_(arb_mechanism_ppack* p) {}

void mechanism_nax_gpu_post_event_(arb_mechanism_ppack* p) {}
void mechanism_nax_gpu_apply_events_(arb_mechanism_ppack* p, arb_deliverable_event_stream* events) {}

} // namespace default_catalogue
} // namespace arb
