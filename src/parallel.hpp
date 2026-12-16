#pragma once
// A minimal fixed-size worker pool for the CPU HDBSCAN backend.
//
// The MST dispatches one parallel pass per Prim iteration -- m passes for m
// points -- so spawning std::thread per pass is not viable.  The workers here
// are persistent for the lifetime of the pool (one pool per fit) and park on a
// spin-then-block barrier, which keeps a per-iteration dispatch well under a
// microsecond.

#include <cstddef>
#include <functional>
#include <memory>

namespace duckdb_hdbscan {

// std::thread::hardware_concurrency clamped to [1, 64]; 4 if unavailable.
size_t DefaultThreadCount();

class ThreadPool {
public:
    using ChunkFn = std::function<void(size_t chunk_index)>;
    using RangeFn = std::function<void(size_t begin, size_t end, size_t chunk_index)>;
    using IndexFn = std::function<void(size_t item_index)>;

    // Spawns threads - 1 workers; the calling thread is the remaining one.  If
    // the OS refuses to create the full set the pool silently runs narrower.
    explicit ThreadPool(size_t threads);
    ~ThreadPool();

    ThreadPool(const ThreadPool &) = delete;
    ThreadPool &operator=(const ThreadPool &) = delete;

    // Workers plus the calling thread, i.e. the number of chunks a pass splits into.
    size_t Size() const noexcept { return size_; }

    // Invokes fn exactly Size() times -- once per chunk index -- and returns once
    // all have finished.  An exception escaping fn is captured and rethrown here,
    // on the calling thread (letting it escape a std::thread would terminate the
    // whole process).
    void RunOnAll(const ChunkFn &fn);

    // Splits [0, items) into Size() contiguous ranges.  fn is invoked for EVERY
    // chunk index, including ones whose range came out empty (begin == end), so
    // callers may key per-chunk output slots off chunk_index without having to
    // clear them first.
    void ParallelFor(size_t items, const RangeFn &fn);

    // Work-queue variant: every worker pulls item indices off a shared atomic
    // counter.  For passes where per-item cost varies enough that contiguous
    // chunking would leave threads idle.
    void ParallelForDynamic(size_t items, const IndexFn &fn);

private:
    struct Impl;

    std::unique_ptr<Impl> impl_; // null when size_ == 1: everything runs inline
    size_t size_;
};

} // namespace duckdb_hdbscan
