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
auto const * const * _pp_var_random_numbers  __attribute__((unused)) = params_.random_numbers;\
arb_value_type * __restrict__ _pp_var_I_ou __attribute__((unused)) = params_.state_vars[0];\
arb_value_type * __restrict__ _pp_var_active __attribute__((unused)) = params_.state_vars[1];\
arb_value_type * __restrict__ _pp_var_alpha __attribute__((unused)) = params_.state_vars[2];\
arb_value_type * __restrict__ _pp_var_beta __attribute__((unused)) = params_.state_vars[3];\
arb_value_type * __restrict__ _pp_var_mu __attribute__((unused)) = params_.parameters[0];\
arb_value_type * __restrict__ _pp_var_sigma __attribute__((unused)) = params_.parameters[1];\
arb_value_type * __restrict__ _pp_var_tau __attribute__((unused)) = params_.parameters[2];\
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
        _pp_var_I_ou[tid_] =  0.;
        _pp_var_active[tid_] =  -1.0;
        _pp_var_alpha[tid_] =  1.0/_pp_var_tau[tid_];
        _pp_var_beta[tid_] = _pp_var_sigma[tid_]*sqrt( 2.0/_pp_var_tau[tid_]);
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
        arb_value_type w_0_, s_0_;
        s_0_ = exp(log(_pp_var_dt)* 0.5);
        w_0_ = s_0_*_pp_var_random_numbers[0][tid_];
        _pp_var_I_ou[tid_] = _pp_var_I_ou[tid_]+((arb_value_type)((_pp_var_active[tid_])>=0.))*(_pp_var_alpha[tid_]*(_pp_var_mu[tid_]-_pp_var_I_ou[tid_]))*_pp_var_dt+((arb_value_type)((_pp_var_active[tid_])>=0.))*_pp_var_beta[tid_]*w_0_;
    }
}

__global__
void compute_currents(arb_mechanism_ppack params_) {
    int n_ = params_.width;
    int tid_ = threadIdx.x + blockDim.x*blockIdx.x;
    unsigned lane_mask_ = arb::gpu::ballot(0xffffffff, tid_<n_);
    PPACK_IFACE_BLOCK;
    if (tid_<n_) {
        auto node_indexi_ = _pp_var_node_index[tid_];
        arb_value_type current_ = 0;
        arb_value_type I = 0;
        I =  -_pp_var_I_ou[tid_];
        current_ = I;
        ::arb::gpu::reduce_by_key(_pp_var_weight[tid_]*current_,_pp_var_vec_i, node_indexi_, lane_mask_);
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
            if (weight>= 0.) {
                _pp_var_I_ou[tid_] = _pp_var_mu[tid_];
                _pp_var_active[tid_] =  1.0;
            }
            else {
                _pp_var_I_ou[tid_] =  0.;
                _pp_var_active[tid_] =  -1.0;
            }
        }
    }
}

} // namespace

void mechanism_ou_input_gpu_init_(arb_mechanism_ppack* p) {
    auto n = p->width;
    unsigned block_dim = 128;
    unsigned grid_dim = ::arb::gpu::impl::block_count(n, block_dim);
    ::arb::gpu::launch(grid_dim, block_dim, init, *p);
    if (!p->multiplicity) return;
    ::arb::gpu::launch({grid_dim, 2}, block_dim, multiply, *p);
}

void mechanism_ou_input_gpu_compute_currents_(arb_mechanism_ppack* p) {
    auto n = p->width;
    ::arb::gpu::launch_1d(n, 128, compute_currents, *p);
}

void mechanism_ou_input_gpu_advance_state_(arb_mechanism_ppack* p) {
    auto n = p->width;
    ::arb::gpu::launch_1d(n, 128, advance_state, *p);
}

void mechanism_ou_input_gpu_write_ions_(arb_mechanism_ppack* p) {}

void mechanism_ou_input_gpu_post_event_(arb_mechanism_ppack* p) {}
void mechanism_ou_input_gpu_apply_events_(arb_mechanism_ppack* p, arb_deliverable_event_stream* stream_ptr) {
    const arb_deliverable_event_data* const begin = stream_ptr->begin;
    const arb_deliverable_event_data* const end = stream_ptr->end;
    ::arb::gpu::launch_1d(end - begin, 128, apply_events, *p, begin, end);
}

} // namespace stochastic_catalogue
} // namespace arb
