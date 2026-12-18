// include/basalt/kernels/moe_doorbell.hpp - decode window hand-off to host CPU expert pool through mapped memory.
#pragma once

#include <cstdint>

namespace basalt::kernels {

/// Mapped host-device doorbell words: `ring` is 1 | layer << 8 | rows << 16 once a layer's rows and choices are
/// published, `ticket` its sequence number; the host sets `done` to the ticket once the off-card pairs' rows are in;
/// `abort` (non-zero) releases every wait.
struct alignas(64) MoeBell {
    uint32_t ring = 0;
    uint32_t ticket = 0;
    uint32_t pad0_[14] = {};
    uint32_t done = 0;
    uint32_t abort = 0;
    uint32_t pad1_[14] = {};
};

constexpr int kMoeDoorbellMaxRows = 32;   ///< 32-bit off_rows mask in moe_ring_kernel

/// When any pair's expert is off the card (tab[e] == 0): advances `seq` (device), publishes the choices to `ids_m` and
/// the inputs of rows with an off-card pair to `x_m` (`xr[r] * w` when `w` is non-null, else `xr[r]`, `width` floats
/// each, mapped), then writes the ticket and rings the bell. `rows <= kMoeDoorbellMaxRows`.
void moe_ring(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* xr, const float* w,
              int width, int layer, float* x_m, int32_t* ids_m, MoeBell* bell, uint32_t* seq, void* stream);

/// Pair `p` off the card (tab[ids[p]] == 0) copies row `p` of `host_rows` (mapped) into row `p` of `out` once the
/// bell's `done` matches `*seq`; on-card pairs are untouched.
void moe_merge(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* host_rows, float* out,
               int width, MoeBell* bell, const uint32_t* seq, void* stream);

}  // namespace basalt::kernels
