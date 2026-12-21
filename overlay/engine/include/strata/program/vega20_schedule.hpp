// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>
#include <cstddef>
#include <string_view>

namespace strata::program::vega20 {
// Only changes the two-stage MTP policy. Never report gfx12 to the rest of
// the engine: its WMMA, cache and PCIe defaults are not Vega defaults.
struct Split {
    bool serve, two_devices, subset_mtp, mtp_only, async_adapt, helpers;
    int batch, peer_device, windows;
};
constexpr const char* blocked(const Split& s, const char* stage0) {
    if (!s.serve || !s.two_devices) return "needs two distinct serving stages";
    if (!s.mtp_only) return "DFlash2/auto stays on the serial draft path";
    if (!s.subset_mtp) return "needs MTP with spec >= 2 and a draft vocabulary subset";
    if (s.batch || s.peer_device >= 0 || s.async_adapt || s.helpers) return "incompatible slot, peer, adaptation or cache mode";
    if (s.windows != -1 && s.windows != 2) return "explicit window count";
    if (stage0 && std::string_view(stage0) != "1") return "stage 0 not enabled";
    return nullptr;
}
constexpr bool odd_peer(bool enabled, bool first_peer, int stages, int windows) {
    return enabled && first_peer && stages == 2 && windows == 2;
}
// The speculative successor is possible only if every draft in A agrees
// with the verifier and its last output equals the first input of B.
constexpr bool possible_successor(int rows, const std::int32_t* inputs,
                                  const std::int32_t* outputs, std::int32_t next) {
    for (int i = 1; i < rows; ++i)
        if (inputs[i] != outputs[i - 1]) return false;
    return rows > 0 && outputs[rows - 1] == next;
}
} // namespace strata::program::vega20
