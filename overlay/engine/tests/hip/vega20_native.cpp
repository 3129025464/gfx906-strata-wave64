// SPDX-License-Identifier: MIT
// Exercise the same entry points used in production, on the current HIP_VISIBLE_DEVICES card.
#include "vega20_native.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/sampler.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace k = strata::kernels;
namespace w = k::vega20;
#define HIP(expr) do { const hipError_t rc = (expr); if (rc != hipSuccess) { \
    std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #expr, hipGetErrorString(rc)); std::exit(2); } } while (0)
static hipStream_t stream;
static std::mt19937 rng(906);
static int failures, comparisons;

template<class T> struct Buffer {
    T* p = nullptr;
    std::vector<T> h;
    explicit Buffer(size_t n) : h(n) { HIP(hipMalloc((void**)&p, bytes())); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { HIP(hipFree(p)); }
    size_t bytes() const { return sizeof(T) * h.size(); }
    void send() { HIP(hipMemcpy(p, h.data(), bytes(), hipMemcpyHostToDevice)); }
    void init(int x) { HIP(hipMemset(p, x, bytes())); }
    void read() { HIP(hipMemcpy(h.data(), p, bytes(), hipMemcpyDeviceToHost)); }
    void compare(Buffer& other, const char* name) {
        HIP(hipGetLastError()); HIP(hipStreamSynchronize(stream));
        read(); other.read(); ++comparisons;
        size_t bad = 0, first = 0;
        for (size_t i=0; i<h.size(); ++i) if (std::memcmp(&h[i], &other.h[i], sizeof(T))) {
            if (!bad++) first = i;
        }
        if (bad) {
            std::fprintf(stderr,"FAIL %s mismatches=%zu/%zu first=%zu ref=%.9g native=%.9g\n",
                         name,bad,h.size(),first,double(h[first]),double(other.h[first]));
            ++failures;
        }
    }
};

// Alternate order, report medians of five warm batches. This is a microbenchmark,
// not a promise about the throughput of a complete model.
template<class A, class B> void bench(const char* name, int n, int rows, A ref, B native) {
    hipEvent_t start, end; HIP(hipEventCreate(&start)); HIP(hipEventCreate(&end));
    for (int i=0; i<12; ++i) { ref(); native(); }
    HIP(hipStreamSynchronize(stream));
    auto run = [&](auto op) {
        constexpr int reps=160;
        HIP(hipEventRecord(start,stream));
        for (int i=0;i<reps;++i) op();
        HIP(hipEventRecord(end,stream)); HIP(hipEventSynchronize(end));
        float ms=0; HIP(hipEventElapsedTime(&ms,start,end)); return ms*1000/reps;
    };
    float a[5], b[5];
    for (int i=0;i<5;++i) {
        if (i&1) { b[i]=run(native); a[i]=run(ref); }
        else { a[i]=run(ref); b[i]=run(native); }
    }
    std::sort(a,a+5); std::sort(b,b+5);
    std::printf("BENCH %s n=%d rows=%d ref_us=%.3f native_us=%.3f ratio=%.3f\n", name,n,rows,a[2],b[2],a[2]/b[2]);
    HIP(hipEventDestroy(start)); HIP(hipEventDestroy(end));
}
void fill(Buffer<float>& x, int n, bool router) {
    std::normal_distribution<float> normal(0.f,2.f);
    for (size_t i=0;i<x.h.size();++i) {
        const int row=i/n, col=i%n;
        float v=normal(rng);
        switch (row < 34 ? row%17 : row%19 == 0 ? 1 : row%23 == 0 ? 3 : 0) {
        case 1: v=std::round(v*4.f)/4.f; break;
        case 2: v=1.f; break;
        case 3: v*=40.f; break;
        case 4: if (col==n-1) v=NAN; break;
        case 5: v=-INFINITY; break;
        case 6: if (col==n/2) v=INFINITY; break;
        case 7: v=col==32 || col==63 || col==64 ? 100.f : -100.f; break;
        case 8: v=col&1 ? -0.f : 0.f; break;
        case 9: if (!router && col%64) v=-INFINITY; break;
        case 10: v=std::round(v*64.f)/64.f; break;
        case 11: v=col==n-1 ? 1.f : -INFINITY; break;
        case 12: v=col<32 ? 8.f : 9.f; break;
        case 13: v=NAN; break;
        }
        x.h[i]=v;
    }
    x.send();
}
void test_router(int n,int top,int rows) {
    Buffer<float> x(size_t(rows)*n), a(rows*top), b(rows*top);
    Buffer<int> ia(rows*top), ib(rows*top); fill(x,n,true);
    a.init(0x3c); ia.init(0x11);
    if (!k::router_top10_variant(x.p,rows,n,top,ia.p,a.p,stream,0)) std::exit(3);
    HIP(hipStreamSynchronize(stream));
    for (bool serial:{false,true}) {
        b.init(0x3c); ib.init(0x11);
        w::router(x.p,rows,n,top,ib.p,b.p,stream,serial);
        ia.compare(ib,"router IDs"); a.compare(b,"router weights");
    }
    if (n==512 || n==256) for (int r:{1,4}) {
        bench("router",n,r,[&]{k::router_top10_variant(x.p,r,n,top,ia.p,a.p,stream,1);},
              [&]{w::router(x.p,r,n,top,ib.p,b.p,stream);});
    }
}
void test_pinned(int n,int top,int rows) {
    Buffer<float> x(size_t(rows)*n), a(rows*top), b(rows*top);
    Buffer<int> ia(rows*top), ib(rows*top); fill(x,n,true);
    // The pinned contract accepts finite logits. Include repeated winners
    // from the same original accumulator and ties across the 31/32 boundary.
    for (size_t i=0; i<x.h.size(); ++i) {
        if (!std::isfinite(x.h[i])) x.h[i]=-1e6f;
        if ((i/n)%997==5 && (i%n)%32==31) x.h[i]=50.f-float((i%n)/32)*0.01f;
    }
    x.send();
    auto ref=[&](int r){k::native_router_topk(x.p,ia.p,a.p,n,top,r,stream);};
    auto native=[&](int r){w::pinned(x.p,r,n,ib.p,b.p,stream);};
    ia.init(0x11); ib.init(0x22); a.init(0x11); b.init(0x22);
    ref(rows); native(rows); ia.compare(ib,"pinned IDs"); a.compare(b,"pinned weights");
    if (n==512) {
        k::native_router_top10(x.p,ia.p,a.p,stream);
        native(1); ia.compare(ib,"pinned single IDs"); a.compare(b,"pinned single weights");
    }
    for (int r:{1,4,8}) bench("pinned",n,r,[&]{ref(r);},[&]{native(r);});
}
void test_draft(int n) {
    constexpr int rows=34, kOut=rows*k::kDf2TopK;
    Buffer<float> x(size_t(rows)*n), a(kOut), b(kOut);
    Buffer<int> ia(kOut), ib(kOut), map(n);
    Buffer<uint32_t> scratch(2*kOut*k::kDf2TopBlocks);
    fill(x,n,false); std::iota(map.h.rbegin(),map.h.rend(),33); map.send();
    for (bool remap:{false,true}) {
        auto ref=[&](int r){k::df2_topk(x.p,n,remap?map.p:nullptr,r,scratch.p,a.p,ia.p,stream);};
        auto native=[&](int r){w::draft(x.p,n,remap?map.p:nullptr,r,scratch.p,b.p,ib.p,stream);};
        a.init(0x11); b.init(0x22); ia.init(0x11); ib.init(0x22);
        ref(rows); native(rows); ia.compare(ib,"draft IDs"); a.compare(b,"draft values");
        if (remap && (n==106299 || n==65536)) for (int r:{1,4,7})
            bench("draft",n,r,[&]{ref(r);},[&]{native(r);});
    }
}
void test_greedy(int n) {
    constexpr int rows=34;
    Buffer<float> x(size_t(rows)*n); Buffer<int> ia(rows),ib(rows); fill(x,n,false);
    k::SamplerParams p; p.greedy=true;
    auto ref=[&](int r){ k::sample_tokens(x.p,r,n,nullptr,0,p,ia.p,stream); };
    auto native=[&](int r){ w::greedy(x.p,r,n,ib.p,stream); };
    ia.init(0x11); ib.init(0x22); ref(rows); native(rows); ia.compare(ib,"greedy IDs");
    if (n==248320 || n==106299) for (int r:{1,4})
        bench("greedy",n,r,[&]{ref(r);},[&]{native(r);});
}
int main() {
    // Keep the ordinary API as an independent reference even in the final binary.
    if (setenv("STRATA_VEGA20_W64","0",1)) return 2;
    if (w::router_enabled() || w::draft_enabled() || w::greedy_enabled()) return 3;
    hipDeviceProp_t p{}; HIP(hipGetDeviceProperties(&p,0));
    std::printf("NATIVE arch=%s pci=%02x:%02x wave=%d\n",p.gcnArchName,p.pciBusID,p.pciDeviceID,p.warpSize);
    if (std::strncmp(p.gcnArchName,"gfx906",6) || p.warpSize!=64) return 4;
    HIP(hipStreamCreate(&stream));
    test_pinned(512,10,65539); test_pinned(256,8,8195);
    test_router(512,10,65536); test_router(256,8,8192); test_router(65,1,513);
    test_router(127,32,513); test_router(511,10,4097);
    for (int n:{1,15,64,65,4095,65536,65537,106299,131072}) test_draft(n);
    for (int n:{1,31,32,33,63,64,65,1023,1024,1025,4097,106299,248320}) test_greedy(n);
    HIP(hipStreamDestroy(stream));
    std::printf("WAVE64_RESULT comparisons=%d failures=%d\n",comparisons,failures);
    return failures ? 1 : 0;
}
