// Linux gfx906: one owner, at most one cache-adaptation round outstanding.
// Only the orchestration thread calls start/join/joinable. Not a GPU fence:
// all device events and the slot publication protocol stay in generate.cpp.
#pragma once
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

namespace strata::vega20 {
inline bool reuse_adapt_worker() {
    const char *v = std::getenv("STRATA_VEGA20_ADAPT_WORKER");
    return v && v[0] == '1' && v[1] == 0;
}

class AdaptWorker {
    const bool reuse_;
    bool outstanding_ = false;  // owner only
    std::thread worker_;
    std::mutex lock_;
    std::condition_variable changed_;
    std::function<void()> next_;
    bool done_ = true, stop_ = false;  // protected by lock_

    void loop() {
        std::unique_lock<std::mutex> lock(lock_);
        for (;;) {
            changed_.wait(lock, [&] { return stop_ || bool(next_); });
            if (stop_) return;
            {
                std::function<void()> fn;
                fn.swap(next_);
                lock.unlock();
                fn();
            } // release the snapshot before the owner may publish the next one
            lock.lock();
            done_ = true;
            changed_.notify_one();
        }
    }

public:
    explicit AdaptWorker(bool reuse) : reuse_(reuse) {}
    AdaptWorker(const AdaptWorker&) = delete;
    AdaptWorker& operator=(const AdaptWorker&) = delete;
    bool joinable() const { return outstanding_; }

    template<class F>
    void start(F&& job) {
        if (outstanding_) std::terminate(); // same precondition as assigning std::thread
        if (!reuse_) {
            worker_ = std::thread(std::forward<F>(job));
        } else {
            if (!worker_.joinable()) worker_ = std::thread([this] { loop(); });
            {
                std::lock_guard<std::mutex> lock(lock_);
                next_ = std::forward<F>(job);
                done_ = false;
            }
            changed_.notify_one();
        }
        outstanding_ = true;
    }

    void join() {
        if (!outstanding_) return;
        if (!reuse_) {
            worker_.join();
        } else {
            std::unique_lock<std::mutex> lock(lock_);
            changed_.wait(lock, [&] { return done_; });
        }
        outstanding_ = false;
    }

    ~AdaptWorker() {
        join();
        if (!worker_.joinable()) return;
        {
            std::lock_guard<std::mutex> lock(lock_);
            stop_ = true;
        }
        changed_.notify_one();
        worker_.join();
    }
};
} // namespace strata::vega20
