#include "parallel.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__linux__)
    #include <fstream>
    #include <string>
#endif

#if defined(_MSC_VER)
    #include <intrin.h>
    #define HDBSCAN_PAUSE() _mm_pause()
#elif defined(__x86_64__) || defined(__i386__)
    #include <immintrin.h>
    #define HDBSCAN_PAUSE() _mm_pause()
#elif defined(__aarch64__) || defined(__arm__)
    #define HDBSCAN_PAUSE() __asm__ __volatile__("yield" ::: "memory")
#else
    #define HDBSCAN_PAUSE() ((void)0)
#endif

namespace duckdb_hdbscan {

namespace {

// Rounds a thread spins on the atomic before parking on the condition variable.
// The MST re-dispatches every few dozen microseconds, so workers stay inside
// the spin phase for the whole of that loop and never pay a futex round trip.
constexpr int kSpinRounds = 4000;

template <typename Pred>
bool SpinUntil(Pred pred) {
    for (int i = 0; i < kSpinRounds; ++i) {
        if (pred()) return true;
        // yield occasionally so this degrades gracefully when oversubscribed,
        // and so the loop still makes progress where PAUSE compiles to nothing.
        if ((i & 0xFF) == 0xFF) {
            std::this_thread::yield();
        } else {
            HDBSCAN_PAUSE();
        }
    }
    return pred();
}

#if defined(__linux__)
// Hardware threads sharing one physical core, read from cpu0's sibling list
// ("0,16" or "0-1" -> 2, "0" -> 1).  cpu0 is representative on every SMT design
// in practice; heterogeneous cores without SMT report 1 and change nothing.
size_t ThreadsPerCore() {
    std::ifstream f("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list");
    if (!f) return 1;
    std::string s;
    std::getline(f, s);

    size_t count = 0;
    size_t pos = 0;
    while (pos <= s.size()) {
        const size_t comma = s.find(',', pos);
        const std::string tok =
            s.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        const size_t dash = tok.find('-');
        if (tok.empty()) {
            // skip
        } else if (dash == std::string::npos) {
            count += 1;
        } else {
            const long lo = std::strtol(tok.c_str(), nullptr, 10);
            const long hi = std::strtol(tok.c_str() + dash + 1, nullptr, 10);
            if (hi >= lo) count += static_cast<size_t>(hi - lo + 1);
        }
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return count == 0 ? 1 : count;
}
#endif

} // namespace

namespace {

size_t ComputeDefaultThreadCount() {
    const unsigned hw = std::thread::hardware_concurrency();
    size_t n = (hw == 0) ? 4u : static_cast<size_t>(hw);
#if defined(__linux__)
    // The distance kernels are FP-throughput bound, so SMT siblings contend for
    // the same units instead of adding throughput -- measurably *slower* at 2x
    // oversubscription (8.5x -> 6.7x on a 16-core/32-thread part).  Prefer one
    // thread per physical core.
    const size_t per_core = ThreadsPerCore();
    if (per_core > 1) n = n / per_core;
#endif
    return std::min<size_t>(std::max<size_t>(n, 1), 64);
}

} // namespace

size_t DefaultThreadCount() {
    // Topology cannot change under us, and an iterative fit asks repeatedly.
    static const size_t cached = ComputeDefaultThreadCount();
    return cached;
}

// ---------------------------------------------------------------------------

struct ThreadPool::Impl {
    std::vector<std::thread> workers;
    size_t chunks = 1;

    std::mutex mu;
    std::condition_variable cv_start;
    std::condition_variable cv_done;

    // A dispatch publishes `task` and then bumps `epoch` with release ordering;
    // workers observe the new epoch with acquire ordering and only then read it.
    std::atomic<uint64_t> epoch{0};
    std::atomic<size_t> pending{0};
    std::atomic<bool> stop{false};
    const ChunkFn *task = nullptr;

    std::mutex err_mu;
    std::exception_ptr error;

    void Record(std::exception_ptr e) {
        std::lock_guard<std::mutex> lk(err_mu);
        if (!error) error = e;
    }

    void RunChunk(size_t k) {
        try {
            (*task)(k);
        } catch (...) {
            Record(std::current_exception());
        }
    }

    void WorkerLoop(size_t k) {
        uint64_t seen = 0;
        for (;;) {
            if (!SpinUntil([&] { return epoch.load(std::memory_order_acquire) != seen; })) {
                std::unique_lock<std::mutex> lk(mu);
                cv_start.wait(lk, [&] { return epoch.load(std::memory_order_acquire) != seen; });
            }
            seen = epoch.load(std::memory_order_acquire);
            if (stop.load(std::memory_order_acquire)) return;

            RunChunk(k);

            if (pending.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                // Take the lock so a caller that is between its predicate check
                // and its wait() cannot miss this notification.
                { std::lock_guard<std::mutex> lk(mu); }
                cv_done.notify_one();
            }
        }
    }

    void Dispatch(const ChunkFn &fn) {
        if (chunks == 1) {
            fn(0);
            return;
        }

        task = &fn;
        pending.store(chunks - 1, std::memory_order_relaxed);
        {
            // Bumping the epoch under the mutex is what makes the sleeping path
            // race-free: a worker either sees the new epoch in its predicate or
            // is already parked and gets the notify below.
            std::lock_guard<std::mutex> lk(mu);
            epoch.fetch_add(1, std::memory_order_release);
        }
        cv_start.notify_all();

        RunChunk(0); // the calling thread is chunk 0

        if (!SpinUntil([&] { return pending.load(std::memory_order_acquire) == 0; })) {
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&] { return pending.load(std::memory_order_acquire) == 0; });
        }
        task = nullptr;

        std::exception_ptr e;
        {
            std::lock_guard<std::mutex> lk(err_mu);
            e = error;
            error = nullptr;
        }
        if (e) std::rethrow_exception(e);
    }

    void Shutdown() {
        if (workers.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            stop.store(true, std::memory_order_release);
            epoch.fetch_add(1, std::memory_order_release);
        }
        cv_start.notify_all();
        for (auto &t : workers) {
            if (t.joinable()) t.join();
        }
        workers.clear();
    }
};

// ---------------------------------------------------------------------------

ThreadPool::ThreadPool(size_t threads) : size_(std::max<size_t>(threads, 1)) {
    if (size_ == 1) return;

    impl_.reset(new Impl());
    Impl *impl = impl_.get();
    impl->workers.reserve(size_ - 1);
    for (size_t k = 1; k < size_; ++k) {
        try {
            impl->workers.emplace_back([impl, k] { impl->WorkerLoop(k); });
        } catch (...) {
            break; // out of threads: run with however many we managed to start
        }
    }

    size_ = impl->workers.size() + 1;
    impl->chunks = size_;
    if (size_ == 1) impl_.reset();
}

ThreadPool::~ThreadPool() {
    if (impl_) impl_->Shutdown();
}

void ThreadPool::RunOnAll(const ChunkFn &fn) {
    if (!impl_) {
        fn(0);
        return;
    }
    impl_->Dispatch(fn);
}

void ThreadPool::ParallelFor(size_t items, const RangeFn &fn) {
    const size_t chunks = size_;
    const size_t base = items / chunks;
    const size_t rem = items % chunks;

    RunOnAll([&](size_t k) {
        const size_t begin = k * base + std::min(k, rem);
        const size_t end = begin + base + (k < rem ? 1 : 0);
        fn(begin, end, k);
    });
}

void ThreadPool::ParallelForDynamic(size_t items, const IndexFn &fn) {
    std::atomic<size_t> next{0};
    RunOnAll([&](size_t) {
        for (;;) {
            const size_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= items) return;
            fn(i);
        }
    });
}

} // namespace duckdb_hdbscan
