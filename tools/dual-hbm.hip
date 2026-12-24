// Two-card streaming calibration, not an inference throughput prediction.
// Run only on idle cards. No clock controls or changes to driver settings.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <barrier>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <thread>
#include <vector>

namespace {
constexpr size_t bytes = 512ull << 20;
constexpr unsigned count = bytes / sizeof(uint4);
constexpr unsigned rounds = 256;
std::barrier sync_point(2);
using Clock = std::chrono::steady_clock;
struct Result {
    Clock::time_point start, end;
    double local_gbps;
};
void check(hipError_t e) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIP: %s\n", hipGetErrorString(e));
        std::exit(1);
    }
}
__global__ void stream_copy(const uint4* __restrict__ x, uint4* __restrict__ y) {
    unsigned i = blockIdx.x * blockDim.x * 4 + threadIdx.x;
    uint4 a = x[i], b = x[i+256], c = x[i+512], d = x[i+768];
    y[i] = a; y[i+256] = b; y[i+512] = c; y[i+768] = d;
}
void run(int device, Result& out) {
    check(hipSetDevice(device));
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, device));
    size_t free_bytes, total;
    check(hipMemGetInfo(&free_bytes, &total));
    if (prop.warpSize != 64 || free_bytes < 4 * bytes) {
        std::fprintf(stderr, "Device %d must be idle with >=2 GiB free and wave64.\n", device);
        std::exit(2);
    }
    uint4 *x, *y;
    check(hipMalloc(&x, bytes));
    check(hipMalloc(&y, bytes));
    std::vector<unsigned> host(bytes/sizeof(unsigned));
    auto word = [device](unsigned i) { return (i + 3u + device) * 2654435761u; };
    for (unsigned i = 0; i < host.size(); ++i) host[i] = word(i);
    check(hipMemcpy(x, host.data(), bytes, hipMemcpyHostToDevice));
    check(hipMemset(y, 0, bytes));
    hipStream_t q;
    hipEvent_t a, b;
    check(hipStreamCreateWithFlags(&q, hipStreamNonBlocking));
    check(hipEventCreate(&a)); check(hipEventCreate(&b));
    auto launch = [&] {
        stream_copy<<<count/1024,256,0,q>>>(x,y);
        check(hipGetLastError());
    };
    for (unsigned i=0; i<40; ++i) launch();
    check(hipStreamSynchronize(q));
    sync_point.arrive_and_wait();
    out.start = Clock::now();
    check(hipEventRecord(a,q));
    for (unsigned i=0; i<rounds; ++i) launch();
    check(hipEventRecord(b,q));
    check(hipEventSynchronize(b));
    out.end = Clock::now();
    sync_point.arrive_and_wait();
    float ms = 0;
    check(hipEventElapsedTime(&ms,a,b));
    if (!(ms>0)) std::exit(3);
    out.local_gbps = 2.0 * bytes * rounds / (ms * 1e6);
    check(hipMemcpy(host.data(), y, bytes, hipMemcpyDeviceToHost));
    for (unsigned i=0; i<host.size(); ++i) {
        if (host[i]!=word(i)) {
            std::fprintf(stderr,"Device %d mismatch at %u\n", device, i);
            std::exit(4);
        }
    }
    check(hipEventDestroy(b)); check(hipEventDestroy(a));
    check(hipStreamDestroy(q));
    check(hipFree(y)); check(hipFree(x));
}
}

int main() {
    int n = 0;
    check(hipGetDeviceCount(&n));
    if (n != 2) {
        std::fprintf(stderr, "Select exactly two cards using HIP_VISIBLE_DEVICES.\n");
        return 2;
    }
    Result r[2]{};
    std::thread peer(run,1,std::ref(r[1]));
    run(0,r[0]);
    peer.join();
    double wall = std::chrono::duration<double>(
        std::max(r[0].end,r[1].end)-std::min(r[0].start,r[1].start)).count();
    std::printf("HBM read+write GB/s: GPU0=%.2f GPU1=%.2f concurrent_wall=%.2f verified_bytes=%zu\n",
                r[0].local_gbps, r[1].local_gbps, 4.0*bytes*rounds/(wall*1e9), 2*bytes);
}
