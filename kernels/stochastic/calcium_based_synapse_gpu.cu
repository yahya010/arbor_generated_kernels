#include <arbor/gpu/gpu_common.hpp>
#include <arbor/gpu/math_cu.hpp>
#include <arbor/gpu/reduce_by_key.hpp>
#include <arbor/mechanism_abi.h>

namespace arb {
namespace stochastic_catalogue {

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
auto _pp_var_rho_star __attribute__((unused)) = params_.globals[0];\
auto const * const * _pp_var_random_numbers  __attribute__((unused)) = params_.random_numbers;\
arb_value_type * __restrict__ _pp_var_c __attribute__((unused)) = params_.state_vars[0];\
arb_value_type * __restrict__ _pp_var_rho __attribute__((unused)) = params_.state_vars[1];\
arb_value_type * __restrict__ _pp_var_rho_0 __attribute__((unused)) = params_.parameters[0];\
arb_value_type * __restrict__ _pp_var_tau __attribute__((unused)) = params_.parameters[1];\
arb_value_type * __restrict__ _pp_var_gamma_p __attribute__((unused)) = params_.parameters[2];\
arb_value_type * __restrict__ _pp_var_theta_p __attribute__((unused)) = params_.parameters[3];\
arb_value_type * __restrict__ _pp_var_gamma_d __attribute__((unused)) = params_.parameters[4];\
arb_value_type * __restrict__ _pp_var_theta_d __attribute__((unused)) = params_.parameters[5];\
arb_value_type * __restrict__ _pp_var_sigma __attribute__((unused)) = params_.parameters[6];\
arb_value_type * __restrict__ _pp_var_C_pre __attribute__((unused)) = params_.parameters[7];\
arb_value_type * __restrict__ _pp_var_C_post __attribute__((unused)) = params_.parameters[8];\
arb_value_type * __restrict__ _pp_var_tau_Ca __attribute__((unused)) = params_.parameters[9];\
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
        _pp_var_c[tid_] =  0.;
        _pp_var_rho[tid_] = _pp_var_rho_0[tid_];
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
        arb_value_type hsp, hsd, d_w, d_rho, w_0_, s_0_;
        s_0_ = exp(log(_pp_var_dt)* 0.5);
        w_0_ = s_0_*_pp_var_random_numbers[0][tid_];
        hsp = ((arb_value_type)((_pp_var_c[tid_]-_pp_var_theta_p[tid_])>=0.));
        hsd = ((arb_value_type)((_pp_var_c[tid_]-_pp_var_theta_d[tid_])>=0.));
        d_rho = (_pp_var_rho[tid_]*(_pp_var_rho[tid_]- 1.0)*(_pp_var_rho_star-_pp_var_rho[tid_])+_pp_var_gamma_p[tid_]*( 1.0-_pp_var_rho[tid_])*hsp-_pp_var_gamma_d[tid_]*_pp_var_rho[tid_]*hsd)/_pp_var_tau[tid_];
        d_w = _pp_var_sigma[tid_]*exp(log((hsp+hsd)/_pp_var_tau[tid_])* 0.5);
        _pp_var_rho[tid_] = _pp_var_rho[tid_]+d_rho*_pp_var_dt+d_w*w_0_;
        _pp_var_c[tid_] = _pp_var_c[tid_]+ -_pp_var_c[tid_]/_pp_var_tau_Ca[tid_]*_pp_var_dt;
    }
}

__global__
void apply_events(arb_mechanism_ppack params_, const arb_deliverable_event_data* begin_,
                  const arb_deliverable_event_data* end_) {
    PPACK_IFACE_BLOCK;
    const auto ii_ = threadIdx.x + blockDim.x*blockIdx.x;
    auto n_ = end_ - begin_;
    if (ii_ < n_) {
        const auto tid_ = (begin_ + ii_)->mech_index;
        if ((ii_ > 0) && ((begin_ + (ii_ - 1))->mech_index == tid_)) return;
        for (auto i_ = begin_ + ii_; i_ < end_; ++i_) {
            if (i_->mech_index != tid_) break;
            [[maybe_unused]] auto weight = i_->weight;
            _pp_var_c[tid_] = _pp_var_c[tid_]+_pp_var_C_pre[tid_];
        }
    }
}

__global__
void post_event(arb_mechanism_ppack params_) {
    PPACK_IFACE_BLOCK;
    auto tid_ = threadIdx.x + blockDim.x*blockIdx.x;
    if (tid_<_pp_var_width) {
        auto node_index_i_ = _pp_var_node_index[tid_];
        auto cid_ = _pp_var_vec_ci[node_index_i_];
        auto offset_ = _pp_var_n_detectors * cid_;
        for (unsigned c = 0; c < _pp_var_n_detectors; c++) {
            auto time = _pp_var_time_since_spike[offset_ + c];
            if (time >= 0) {
                _pp_var_c[tid_] = _pp_var_c[tid_]+_pp_var_C_post[tid_];
            }
        }
    }
}
} // namespace

void mechanism_calcium_based_synapse_gpu_init_(arb_mechanism_ppack* p) {
    auto n = p->width;
    unsigned block_dim = 128;
    unsigned grid_dim = ::arb::gpu::impl::block_count(n, block_dim);
    ::arb::gpu::launch(grid_dim, block_dim, init, *p);
    if (!p->multiplicity) return;
    ::arb::gpu::launch({grid_dim, 2}, block_dim, multiply, *p);
}

void mechanism_calcium_based_synapse_gpu_compute_currents_(arb_mechanism_ppack* p) {}

void mechanism_calcium_based_synapse_gpu_advance_state_(arb_mechanism_ppack* p) {
    auto n = p->width;
    ::arb::gpu::launch_1d(n, 128, advance_state, *p);
}

void mechanism_calcium_based_synapse_gpu_write_ions_(arb_mechanism_ppack* p) {}

void mechanism_calcium_based_synapse_gpu_post_event_(arb_mechanism_ppack* p) {
    auto n = p->width;
    ::arb::gpu::launch_1d(n, 128, post_event, *p);
}

void mechanism_calcium_based_synapse_gpu_apply_events_(arb_mechanism_ppack* p, arb_deliverable_event_stream* stream_ptr) {
    const arb_deliverable_event_data* const begin = stream_ptr->begin;
    const arb_deliverable_event_data* const end = stream_ptr->end;
    ::arb::gpu::launch_1d(end - begin, 128, apply_events, *p, begin, end);
}

} // namespace stochastic_catalogue
} // namespace arb
