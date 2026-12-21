// SPDX-License-Identifier: MIT
#pragma once
namespace strata::kernels::vega20 {
// Device pointers in Strata's unmodified GGUF Q8_0 / Q8_1 layouts.
bool q8_enabled(int k, int rows, int cols);
void q8_mmvq(const void* w, const void* x, float* y, int k, int rows, int cols, void* stream);
} // namespace strata::kernels::vega20
