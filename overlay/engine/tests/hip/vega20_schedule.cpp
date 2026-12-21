// SPDX-License-Identifier: MIT
// Policy regression checks, including modes that must retain the existing path.
#include "strata/program/vega20_schedule.hpp"
#include <cstdio>
namespace v = strata::program::vega20;
int main() {
    constexpr v::Split good{true, true, true, true, false, false, 0, -1, -1};
    static_assert(!v::blocked(good, nullptr) && !v::blocked(good, "1"));
    static_assert(v::blocked(good, "0") != nullptr);
    static_assert(v::blocked(good, "") != nullptr);
    for (auto flag : {&v::Split::serve, &v::Split::two_devices, &v::Split::subset_mtp,
                      &v::Split::mtp_only, &v::Split::async_adapt, &v::Split::helpers}) {
        auto s = good;
        s.*flag = !(s.*flag);
        if (!v::blocked(s, nullptr)) return 1;
    }
    auto s = good;
    s.batch = 1; if (!v::blocked(s, nullptr)) return 1;
    s = good; s.peer_device = 0; if (!v::blocked(s, nullptr)) return 1;
    for (int n : {0, 1, 2}) {
        s = good; s.windows = n;
        if ((!v::blocked(s, nullptr)) != (n == 2)) return 1;
    }
    for (bool enabled : {false, true}) for (bool peer : {false, true})
        for (int stages : {1, 2, 3}) for (int windows : {0, 1, 2})
            if (v::odd_peer(enabled, peer, stages, windows) != (enabled && peer && stages == 2 && windows == 2)) return 1;
    // Include one-row windows and a wrong bonus with otherwise perfect drafts.
    for (int n = 1; n <= 8; ++n) {
        std::int32_t in[8] = {}, out[8] = {};
        for (int i = 0; i < n; ++i) { in[i] = i; out[i] = i + 1; }
        if (!v::possible_successor(n, in, out, n)) return 1;
        for (int mismatch = 0; mismatch < n; ++mismatch) {
            ++out[mismatch];
            if (v::possible_successor(n, in, out, n)) return 1;
            --out[mismatch];
        }
    }
    std::puts("PASS Vega20 successor guard: widths 1..8, all mismatch positions");
    std::puts("PASS Vega20 dual-stage MTP policy and odd-window peer guards");
}
