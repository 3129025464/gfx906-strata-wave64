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
// Fresh eager MTP only: A consumes up to width-1 draft IDs. B needs
// its bonus guess and at most width-1 more. A suffix lookup supplies
// its own continuation; a forced chain has a different bound.
constexpr int fresh_outputs(int width, int cap) {
    return width >= 2 && width <= cap / 2 ? width + (width - 1) : cap;
}
// An extra *verified* row, never a speculative commit. Only an explicitly
// lower floor can admit one; weak successors must not grow a second row.
constexpr int draft_rows(int ordinary, float first, float floor, bool fresh, float path) {
    if (ordinary < 2 || !(floor > 0.0f && floor < 0.90f)) return ordinary;
    if (!(first >= floor)) return 1;
    if (first >= 0.90f) return ordinary;
    return fresh || path >= 0.65f ? 2 : 1;
}
// A wider speculative front is more likely to outlast the real back.
// Preserve upstream gating; never turn a rejected prediction into a launch.
constexpr bool worth_front(int real_rows, int guess_rows, float path) {
    if (guess_rows <= real_rows) return true;
    return path >= (guess_rows - real_rows >= 2 ? 0.48f : 0.36f);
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
