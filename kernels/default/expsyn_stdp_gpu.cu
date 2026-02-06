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
arb_value_type * __restrict__ _pp_var_g __attribute__((unused)) = params_.state_vars[0];\
arb_value_type * __restrict__ _pp_var_apre __attribute__((unused)) = params_.state_vars[1];\
arb_value_type * __restrict__ _pp_var_apost __attribute__((unused)) = params_.state_vars[2];\
arb_value_type * __restrict__ _pp_var_weight_plastic __attribute__((unused)) = params_.state_vars[3];\
arb_value_type * __restrict__ _pp_var_tau __attribute__((unused)) = params_.parameters[0];\
arb_value_type * __restrict__ _pp_var_taupre __attribute__((unused)) = params_.parameters[1];\
arb_value_type * __restrict__ _pp_var_taupost __attribute__((unused)) = params_.parameters[2];\
arb_value_type * __restrict__ _pp_var_Apre __attribute__((unused)) = params_.parameters[3];\
arb_value_type * __restrict__ _pp_var_Apost __attribute__((unused)) = params_.parameters[4];\
arb_value_type * __restrict__ _pp_var_e __attribute__((unused)) = params_.parameters[5];\
arb_value_type * __restrict__ _pp_var_max_weight __attribute__((unused)) = params_.parameters[6];\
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
        _pp_var_g[tid_] =  0.;
        _pp_var_apre[tid_] =  0.;
        _pp_var_apost[tid_] =  0.;
        _pp_var_weight_plastic[tid_] =  0.;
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
        arb_value_type a_2_, a_0_, ll0_, a_1_, ll2_, ll4_, ll1_, ll3_, ll5_;
        ll5_ =  0.;
        ll4_ =  0.;
        ll3_ =  0.;
        ll2_ =  0.;
        ll1_ =  0.;
        ll0_ =  0.;
        a_0_ =  -1.0/_pp_var_tau[tid_];
        ll0_ = a_0_*_pp_var_dt;
        ll1_ = ( 1.0+ 0.5*ll0_)/( 1.0- 0.5*ll0_);
        _pp_var_g[tid_] = _pp_var_g[tid_]*ll1_;
        a_1_ =  -1.0/_pp_var_taupre[tid_];
        ll2_ = a_1_*_pp_var_dt;
        ll3_ = ( 1.0+ 0.5*ll2_)/( 1.0- 0.5*ll2_);
        _pp_var_apre[tid_] = _pp_var_apre[tid_]*ll3_;
        a_2_ =  -1.0/_pp_var_taupost[tid_];
        ll4_ = a_2_*_pp_var_dt;
        ll5_ = ( 1.0+ 0.5*ll4_)/( 1.0- 0.5*ll4_);
        _pp_var_apost[tid_] = _pp_var_apost[tid_]*ll5_;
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
        arb_value_type conductivity_ = 0;
        arb_value_type current_ = 0;
        arb_value_type v = _pp_var_vec_v[node_indexi_];
        arb_value_type i = 0;
        i = _pp_var_g[tid_]*(v-_pp_var_e[tid_]);
        current_ = i;
        conductivity_ = _pp_var_g[tid_];
        ::arb::gpu::reduce_by_key(_pp_var_weight[tid_]*conductivity_,_pp_var_vec_g, node_indexi_, lane_mask_);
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
            _pp_var_g[tid_] = max( 0., min(_pp_var_g[tid_]+weight+_pp_var_weight_plastic[tid_], _pp_var_max_weight[tid_]));
            _pp_var_apre[tid_] = _pp_var_apre[tid_]+_pp_var_Apre[tid_];
            _pp_var_weight_plastic[tid_] = _pp_var_weight_plastic[tid_]+_pp_var_apost[tid_];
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
                _pp_var_apost[tid_] = _pp_var_apost[tid_]+_pp_var_Apost[tid_];
                _pp_var_weight_plastic[tid_] = _pp_var_weight_plastic[tid_]+_pp_var_apre[tid_];
            }
        }
    }
}
} // namespace

void mechanism_expsyn_stdp_gpu_init_(arb_mechanism_ppack* p) {
    auto n = p->width;
    unsigned block_dim = 128;
    unsigned grid_dim = ::arb::gpu::impl::block_count(n, block_dim);
    ::arb::gpu::launch(grid_dim, block_dim, init, *p);
    if (!p->multiplicity) return;
    ::arb::gpu::launch({grid_dim, 4}, block_dim, multiply, *p);
}

void mechanism_expsyn_stdp_gpu_compute_currents_(arb_mechanism_ppack* p) {
    auto n = p->width;
    ::arb::gpu::launch_1d(n, 128, compute_currents, *p);
}

void mechanism_expsyn_stdp_gpu_advance_state_(arb_mechanism_ppack* p) {
    auto n = p->width;
    ::arb::gpu::launch_1d(n, 128, advance_state, *p);
}

void mechanism_expsyn_stdp_gpu_write_ions_(arb_mechanism_ppack* p) {}

void mechanism_expsyn_stdp_gpu_post_event_(arb_mechanism_ppack* p) {
    auto n = p->width;
    ::arb::gpu::launch_1d(n, 128, post_event, *p);
}

void mechanism_expsyn_stdp_gpu_apply_events_(arb_mechanism_ppack* p, arb_deliverable_event_stream* stream_ptr) {
    const arb_deliverable_event_data* const begin = stream_ptr->begin;
    const arb_deliverable_event_data* const end = stream_ptr->end;
    ::arb::gpu::launch_1d(end - begin, 128, apply_events, *p, begin, end);
}

} // namespace default_catalogue
} // namespace arb
