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
auto const * const * _pp_var_random_numbers  __attribute__((unused)) = params_.random_numbers;\
arb_value_type * __restrict__ _pp_var_beta __attribute__((unused)) = params_.state_vars[0];\
arb_value_type * __restrict__ _pp_var_volume __attribute__((unused)) = params_.state_vars[1];\
arb_value_type * __restrict__ _pp_var_alpha __attribute__((unused)) = params_.parameters[0];\
auto& _pp_var_ion_x __attribute__((unused)) = params_.ion_states[0];\
arb_index_type * __restrict__ _pp_var_ion_x_index __attribute__((unused)) = params_.ion_states[0].index;\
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
        arb_value_type diam = _pp_var_diam_um[node_indexi_];
        arb_value_type area = _pp_var_area_um2[node_indexi_];
        _pp_var_beta[tid_] =  0.;
        _pp_var_volume[tid_] = area*diam* 0.25;
    }
}

__global__
void compute_currents(arb_mechanism_ppack params_) {
    int n_ = params_.width;
    int tid_ = threadIdx.x + blockDim.x*blockIdx.x;
    unsigned lane_mask_ = arb::gpu::ballot(0xffffffff, tid_<n_);
    PPACK_IFACE_BLOCK;
    if (tid_<n_) {
        auto ion_x_indexi_ = _pp_var_ion_x_index[tid_];
        auto node_indexi_ = _pp_var_node_index[tid_];
        arb_value_type area = _pp_var_area_um2[node_indexi_];
        arb_value_type xd = _pp_var_ion_x.diffusive_concentration[ion_x_indexi_];
        xd = xd+_pp_var_beta[tid_]*area* 0.001/_pp_var_volume[tid_];
        _pp_var_beta[tid_] =  0.;
        xd -= _pp_var_ion_x.diffusive_concentration[ion_x_indexi_];
        ::arb::gpu::gpu_atomic_add(_pp_var_ion_x.diffusive_concentration + ion_x_indexi_, 1.0*xd);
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
            _pp_var_beta[tid_] = _pp_var_alpha[tid_]*weight;
        }
    }
}

} // namespace

void mechanism_inject_norm_concentration_gpu_init_(arb_mechanism_ppack* p) {
    auto n = p->width;
    unsigned block_dim = 128;
    unsigned grid_dim = ::arb::gpu::impl::block_count(n, block_dim);
    ::arb::gpu::launch(grid_dim, block_dim, init, *p);
    if (!p->multiplicity) return;
}

void mechanism_inject_norm_concentration_gpu_compute_currents_(arb_mechanism_ppack* p) {
    auto n = p->width;
    ::arb::gpu::launch_1d(n, 128, compute_currents, *p);
}

void mechanism_inject_norm_concentration_gpu_advance_state_(arb_mechanism_ppack* p) {}

void mechanism_inject_norm_concentration_gpu_write_ions_(arb_mechanism_ppack* p) {}

void mechanism_inject_norm_concentration_gpu_post_event_(arb_mechanism_ppack* p) {}
void mechanism_inject_norm_concentration_gpu_apply_events_(arb_mechanism_ppack* p, arb_deliverable_event_stream* stream_ptr) {
    const arb_deliverable_event_data* const begin = stream_ptr->begin;
    const arb_deliverable_event_data* const end = stream_ptr->end;
    ::arb::gpu::launch_1d(end - begin, 128, apply_events, *p, begin, end);
}

} // namespace default_catalogue
} // namespace arb
