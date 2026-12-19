// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>

namespace strata::kernels::vega20 {
// Device pointers. No allocation, synchronization or stream changes in these launchers.
// Select the path before graph capture; environment switches are process-wide.
bool router_enabled();
bool draft_enabled();
bool greedy_enabled();
void pinned(const float* logits, int rows, int experts, int* ids, float* weights, void* stream);
void router(const float* logits, int rows, int experts, int k, int* ids, float* weights,
            void* stream, bool force_serial = false);
void draft(const float* logits, int n, const int32_t* map, int rows, uint32_t* scratch,
           float* values, int32_t* tokens, void* stream);
void greedy(const float* logits, int rows, int n, int* ids, void* stream);
} // namespace strata::kernels::vega20
