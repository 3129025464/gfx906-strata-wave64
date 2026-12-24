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
    static_assert(v::fresh_outputs(3, 7) == 5 && v::fresh_outputs(4, 7) == 7);
    static_assert(v::fresh_outputs(1, 7) == 7 && v::fresh_outputs(2, 7) == 3);
    // Exhaust all possible early cuts. Each available B must retain exactly
    // the same rows, even if the original graph cap already truncated it.
    for (int cap = 1; cap <= 15; ++cap) for (int w = 2; w <= 8; ++w) {
        const int count = v::fresh_outputs(w, cap);
        if (count > cap || count < 1) return 1;
        for (int a = 1; a <= w; ++a) for (int b = 1; b <= w; ++b)
            for (int j = 0; j < a - 1 + b; ++j)
                if ((j < count) != (j < cap)) return 1;
    }
    std::puts("PASS Vega20 fresh-chain bounds: caps 1..15, widths 2..8, all cuts");
    static_assert(v::draft_rows(3, .70f, .70f, true, 0.f) == 2);
    static_assert(v::draft_rows(3, .75f, .70f, false, .64f) == 1);
    static_assert(v::draft_rows(3, .75f, .70f, false, .65f) == 2);
    static_assert(v::draft_rows(3, .90f, .70f, false, .5f) == 3);
    static_assert(v::draft_rows(1, .80f, .70f, true, .8f) == 1);
    static_assert(v::worth_front(1, 1, .20f) && !v::worth_front(1, 2, .35f));
    static_assert(v::worth_front(1, 2, .36f) && !v::worth_front(1, 3, .47f));
    static_assert(v::worth_front(1, 3, .48f) && v::worth_front(3, 2, .25f));
    for (int a = 1; a <= 8; ++a) for (int b = 1; b <= 8; ++b)
        for (int i = 0; i <= 100; ++i) {
            float p = i / 100.f;
            if (a >= b && !v::worth_front(a, b, p)) return 1;
            if (v::draft_rows(b, p, .90f, false, p) != b) return 1;
            for (bool fresh : {false,true}) {
                int rows = v::draft_rows(b, p, .70f, fresh, p);
                if (rows < 1 || rows > b || (p < .70f && rows > 1) ||
                    (p < .90f && rows > 2)) return 1;
            }
        }
    std::puts("PASS Vega20 verified-row bounds and speculative overhang policy");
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
