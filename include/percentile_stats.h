// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.
//
// PageANN: Disk-based Index Construction and Utilities
// Copyright (c) 2025 Dingyi Kang <dingyikangosu@gmail.com>. All rights reserved.
// Licensed under the MIT license.

#pragma once

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <functional>
#ifdef _WINDOWS
#include <numeric>
#endif
#include <string>
#include <vector>

#include "distance.h"
#include "parameters.h"

namespace diskann
{
struct QueryStats
{
    float total_us = 0; // total time to process query in micros
    float tail_io_us = 0; // blocking IO wait time — tail end of IO flight when CPU is idle
    float cpu_us = 0;   // total time spent in CPU
    float selection_us = 0; // total time spent selecting nodes to expand
    
    // Detailed timing breakdown
    float init_us = 0;              // initialization time
    float nav_us = 0;               // navigation phase time
    float gap_io_wait_us = 0;       // pure I/O wait after cached processing
    float io_submit_us = 0;         // I/O submission time
    float io_prepare_us = 0;        // SQE preparation and per-page submit bookkeeping time
    float io_submit_syscall_us = 0; // io_uring_submit syscall time
    unsigned io_prepare_attempted_pages = 0; // # pages attempted for SQE preparation
    unsigned io_prepare_pages = 0;           // # pages successfully prepared
    unsigned io_submit_batches = 0;          // # io_uring_submit batches
    
    float io_flight_us = 0; // wall-clock IO in-flight time (submit → last completion, includes CPU overlap)
    float cached_full_data_during_io_us = 0;
    float uncached_full_data_during_io_us = 0;
    float uncached_full_data_outside_IO_us = 0;
    float deferred_full_vector_during_io_us = 0;
    float remain_full_vector_outside_io_us = 0;
    float io_completion_check_us = 0;
    float rest_cached_vectors_proc_time_during_io_us = 0;
    float cached_neighbors_out_io_us = 0;
    float node_proc_us = 0;

    unsigned n_4k = 0;         // # of 4kB reads
    unsigned n_8k = 0;         // # of 8kB reads
    unsigned n_12k = 0;        // # of 12kB reads
    unsigned n_ios = 0;        // total # of IOs issued
    unsigned read_size = 0;    // total # of bytes read
    unsigned n_cmps_saved = 0; // # cmps saved
    unsigned n_cmps = 0;       // # cmps
    unsigned n_cache_hits = 0; // # cache_hits
    unsigned n_hops = 0;       // # search hops
    unsigned n_lsh_entry_points = 0;
    unsigned nnbr_explored = 0;
    unsigned n_mega_nodes_processed = 0; // # mega nodes processed (for avg nodes per hop)
    unsigned n_non_hub_requested = 0;    // # non-hub vectors requested for disk I/O
    unsigned n_useful_ios = 0;           // # IO pages whose vectors appear in the final retset

    // Cache-aware expansion statistics (LAANN only)
    unsigned n_window_cached = 0;    // # of cached expansions within candidate window
    unsigned n_window_uncached = 0;  // # of uncached expansions within candidate window (persistent + fresh uncached)
    unsigned n_outside_cached = 0;   // # of cached expansions outside candidate window
    unsigned n_outside_uncached = 0; // # of uncached expansions outside candidate window
    unsigned n_persistent_uncached = 0; // # of persistent uncached expansions (Priority 1)

    // CPU overhead breakdown (LAANN only)
    float memcpy_us = 0;           // Time spent in memcpy operations
    float hash_lookup_us = 0;      // Time spent in hash map lookups
    float classification_us = 0;   // Time spent classifying cached vs uncached
    float buffer_mgmt_us = 0;      // Time spent in buffer management (push_back, etc.)
    unsigned n_classification_lookups = 0;  // # of hash lookups for classification
    unsigned n_retrieval_lookups = 0;       // # of hash lookups for retrieval

    // NOTE: cpu_us field is reused to track actual CPU processing time
    // It accumulates time from cached_processing + uncached_processing loops

    // GCSANN two-stage profiling. Wall time is the elapsed query time in each
    // phase. CPU time is accumulated from CPU work blocks even when I/O is in
    // flight. io_flight_us is the submit-to-completion wall time per I/O batch,
    // so CPU + I/O may exceed wall time when they overlap.
    float approach_wall_us = 0;
    float approach_cpu_us = 0;
    float approach_io_us = 0;
    float approach_io_submit_us = 0;
    float approach_io_prepare_us = 0;
    float approach_io_submit_syscall_us = 0;
    float approach_io_wait_us = 0;
    float approach_io_flight_us = 0;
    float approach_tail_io_us = 0;
    float approach_overlap_est_us = 0;

    float convergence_wall_us = 0;
    float convergence_cpu_us = 0;
    float convergence_io_us = 0;
    float convergence_io_submit_us = 0;
    float convergence_io_prepare_us = 0;
    float convergence_io_submit_syscall_us = 0;
    float convergence_io_wait_us = 0;
    float convergence_io_flight_us = 0;
    float convergence_tail_io_us = 0;
    float convergence_overlap_est_us = 0;

    float cleanup_us = 0;
    unsigned approach_hops = 0;
    unsigned convergence_hops = 0;
    unsigned approach_ios = 0;
    unsigned approach_io_prepare_pages = 0;
    unsigned approach_io_submit_batches = 0;
    unsigned convergence_ios = 0;
    unsigned convergence_io_prepare_pages = 0;
    unsigned convergence_io_submit_batches = 0;
    unsigned approach_cache_hits = 0;
    unsigned convergence_cache_hits = 0;
    unsigned convergence_started = 0;
    unsigned convergence_trigger_hop = 0;

    // P3 profiling: full-precision distance computation plus result-queue
    // insertion. overlap_io means the work was executed while async disk I/O
    // was still pending; cleanup means it ran after graph traversal completed.
    float p3_total_us = 0;
    float p3_overlap_io_us = 0;
    float p3_not_overlapped_us = 0;
    float p3_no_io_in_loop_us = 0;
    float p3_cleanup_us = 0;

    unsigned p3_total_vectors = 0;
    unsigned p3_overlap_io_vectors = 0;
    unsigned p3_not_overlapped_vectors = 0;
    unsigned p3_no_io_in_loop_vectors = 0;
    unsigned p3_cleanup_vectors = 0;

    unsigned p3_total_pages = 0;
    unsigned p3_overlap_io_pages = 0;
    unsigned p3_not_overlapped_pages = 0;
    unsigned p3_no_io_in_loop_pages = 0;
    unsigned p3_cleanup_pages = 0;

    // Lab4: GCSANN priority-task profiling. P1 is mandatory graph traversal
    // work, P2 is opportunistic extra cached-page work during I/O, and P3 is
    // full-precision distance computation plus final result-queue insertion.
    float p1_total_us = 0;
    float p1_selection_us = 0;
    float p1_selected_cached_nhood_us = 0;
    float p1_post_io_nhood_us = 0;
    float p1_only_cached_nhood_us = 0;
    float p1_after_io_done_us = 0;

    float p2_total_us = 0;
    float p2_extra_cached_us = 0;
    unsigned p2_possible_pages = 0;
    unsigned p2_processed_pages = 0;
    float p2_completion_ratio = 0;

    float post_io_cpu_us = 0;
    float post_io_p1_us = 0;
    float post_io_p3_us = 0;
};

template <typename T>
inline T get_percentile_stats(QueryStats *stats, uint64_t len, float percentile,
                              const std::function<T(const QueryStats &)> &member_fn)
{
    std::vector<T> vals(len);
    for (uint64_t i = 0; i < len; i++)
    {
        vals[i] = member_fn(stats[i]);
    }

    std::sort(vals.begin(), vals.end(), [](const T &left, const T &right) { return left < right; });

    auto retval = vals[(uint64_t)(percentile * len)];
    vals.clear();
    return retval;
}

template <typename T>
inline double get_mean_stats(QueryStats *stats, uint64_t len, const std::function<T(const QueryStats &)> &member_fn)
{
    double avg = 0;
    for (uint64_t i = 0; i < len; i++)
    {
        avg += (double)member_fn(stats[i]);
    }
    return avg / len;
}
} // namespace diskann
