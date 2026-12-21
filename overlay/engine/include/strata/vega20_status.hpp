#pragma once
#include <cstdio>

// Only for previously unchecked, non-returning call sites. Preserve the runtime's
// own last-error state, including during stream capture and destructor cleanup.
// Do not inspect user buffers or call another GPU API to format the diagnostic.
namespace strata::gpu_status {
inline void report(int code, const char* file, int line, const char* call) noexcept {
    if (code != 0) {
        std::fprintf(stderr, "strata GPU status: %s:%d: %s returned %d\n", file, line, call, code);
    }
}
}  // namespace strata::gpu_status
#define STRATA_GPU_REPORT(...) ::strata::gpu_status::report(static_cast<int>((__VA_ARGS__)), __FILE__, __LINE__, #__VA_ARGS__)
