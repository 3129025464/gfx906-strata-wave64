// Standalone Linux smoke + dispatch benchmark. No GPU work or throughput claim.
#include "strata/program/vega20_adapt_worker.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <numeric>
#include <vector>

using strata::vega20::AdaptWorker;
using Clock = std::chrono::steady_clock;
static void check(bool ok) {
    if (!ok) {
        std::fprintf(stderr, "adapt worker check failed\n");
        std::abort();
    }
}

static void lifetime(bool reuse) {
    std::promise<void> enter, resume;
    auto started = enter.get_future(), go = resume.get_future();
    std::atomic<int> phase{0};
    {
        AdaptWorker worker(reuse);
        check(!worker.joinable());
        worker.join();
        worker.start([&] {
            enter.set_value();
            go.wait();
            ++phase;
        });
        started.wait();
        check(worker.joinable() && phase == 0);
        resume.set_value();
        worker.join();
        worker.join();
        check(!worker.joinable() && phase == 1);
        worker.start([&] { ++phase; });  // scope exit drains the last round
    }
    check(phase == 2);
}

static std::uint64_t run(bool reuse, std::vector<double>& times) {
    AdaptWorker worker(reuse);
    std::vector<float> snapshot(48 * 512);
    std::iota(snapshot.begin(), snapshot.end(), 0.0f);
    std::thread::id first;
    std::uint64_t digest = 0;
    std::atomic<bool> published{false};
    for (int i = 0; i < 1050; ++i) {
        auto copy = snapshot;
        copy.at(i) = static_cast<float>(i + 1);
        const auto begin = Clock::now();
        worker.start([&, i, u = std::move(copy)] {
            if (!i) first = std::this_thread::get_id();
            if (reuse) check(first == std::this_thread::get_id());
            check(u.at(i) == i + 1 && u.back() == 24575.0f);
            digest = (digest * 65537) ^ static_cast<std::uint64_t>(u.at(i));
            published.store(true);
        });
        check(worker.joinable());
        // Alternate the poll-and-join path with a direct blocking join.
        if (i & 1) while (!published.load()) std::this_thread::yield();
        worker.join();
        const auto end = Clock::now();
        check(!worker.joinable() && published.exchange(false));
        if (i >= 50) times.push_back(std::chrono::duration<double, std::micro>(end - begin).count());
    }
    return digest;
}

int main() {
    using strata::vega20::reuse_adapt_worker;
    const char* key = "STRATA_VEGA20_ADAPT_WORKER";
    check(!unsetenv(key) && !reuse_adapt_worker());
    for (const char* bad : {"", "0", "10", "1x", "yes"})
        check(!setenv(key, bad, 1) && !reuse_adapt_worker());
    check(!setenv(key, "1", 1) && reuse_adapt_worker());
    lifetime(false);
    lifetime(true);
    std::vector<double> time[2];
    auto ref = run(false, time[0]);
    for (bool mode : {true, true, false}) check(run(mode, time[mode]) == ref);
    for (int i = 0; i < 2; ++i) {
        auto& v = time[i];
        std::sort(v.begin(), v.end());
        std::printf("reuse=%d n=%zu median=%.3f us p95=%.3f us\n",
                    i, v.size(), (v[999] + v[1000])/2, v[1899]);
    }
    std::printf("PASS dispatch only, digest=%llu\n", static_cast<unsigned long long>(ref));
}
