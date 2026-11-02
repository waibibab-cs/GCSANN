#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace diskann::gpu_laann {

// The states are shared by a CUDA kernel and the host dispatcher.  The M0
// prototype has one request per slot, but the layout already matches the
// persistent-search protocol described in Lab11.
enum class IoSlotState : uint32_t {
    EMPTY = 0,
    GPU_REQUESTED = 1,
    CPU_SUBMITTED = 2,
    SSD_DONE = 3,
    H2D_INFLIGHT = 4,
    GPU_READY = 5,
    GPU_CONSUMED = 6,
    IO_ERROR = 7,
};

struct alignas(64) GpuIoRequest {
    uint32_t state;
    uint32_t query_id;
    uint32_t page_id;
    uint32_t slot_id;
    uint64_t file_offset;
    int32_t io_result;
    uint32_t generation;
    uint32_t reserved[8];
};

enum class PersistentSearchState : uint32_t {
    INIT = 0,
    GPU_RUNNING = 1,
    GPU_DONE = 2,
    GPU_ERROR = 3,
};

struct alignas(64) PersistentSearchControl {
    uint32_t state;
    uint32_t error_code;
    uint32_t waves;
    uint32_t pages_read;
    uint32_t cached_pages_processed;
    uint32_t retset_size;
    uint32_t reranked_vectors;
    uint32_t reserved[9];
};

// Compact GPU-to-CPU notification queue. Search requests still live in the
// per-query GpuIoRequest arrays; this queue only carries their flat indices so
// the CPU dispatcher does not scan every query slot looking for new work.
struct GpuRequestQueueEntry {
    uint32_t ready;
    uint32_t ring_index;
    uint32_t request_count;
    uint32_t reserved;
};

struct alignas(64) GpuRequestQueueControl {
    unsigned long long tail;
    uint32_t reserved[14];
};

struct IoSmokeResult {
    uint32_t requested_pages = 0;
    uint32_t completed_pages = 0;
    uint32_t verified_pages = 0;
    uint32_t failed_pages = 0;
    double elapsed_ms = 0.0;
};

struct PqProbeResult {
    uint32_t candidate_count = 0;
    uint32_t topk = 0;
    float max_score_abs_error = 0.0f;
    bool topk_matches_cpu = false;
    std::vector<uint32_t> top_ids;
    std::vector<float> top_scores;
};

struct NavProbeResult {
    uint32_t nav_nodes_expanded = 0;
    uint32_t queue_size = 0;
    bool queue_matches_cpu = false;
    std::vector<uint32_t> nav_vector_ids;
    std::vector<uint32_t> seed_page_ids;
};

struct PageProbeResult {
    uint32_t page_id = 0;
    uint32_t vectors_in_page = 0;
    uint32_t neighbor_count = 0;
    bool topk_matches_cpu = false;
    bool neighbor_header_matches_cpu = false;
    std::vector<uint32_t> top_vector_ids;
    std::vector<float> top_distances;
};

// M0 neighbor-expansion primitive.  It models the nhood half of LAANN's
// process_pageNode(): the GPU parses a disk page, filters already-visited
// pages, scores retained neighbors with the real PQ codes, and inserts them
// into the GPU candidate queue.  The initial visited set contains page_id.
struct NeighborProbeResult {
    uint32_t page_id = 0;
    uint32_t neighbor_count = 0;
    uint32_t retained_candidates = 0;
    bool queue_matches_cpu = false;
    std::vector<uint32_t> candidate_ids;
    std::vector<float> candidate_scores;
};

// M0 end-to-end correctness path. GPU owns navigation, the ordered candidate
// queue and cursor, look-ahead/persistence selection, page expansion,
// deferred full-precision work, convergence and final top-k. The host only
// launches waves and services GPU-authored O_DIRECT/io_uring requests. M1 is
// reserved for replacing host wave launches with a persistent scheduler.
struct SearchM0Result {
    uint32_t waves = 0;
    uint32_t pages_read = 0;
    uint32_t cached_pages_processed = 0;
    uint32_t retset_size = 0;
    uint32_t reranked_vectors = 0;
    // Selection order before any host I/O occurs.  This mirrors
    // QueryPageExpansionTrace and is the differential-test oracle for M1.
    std::vector<std::vector<uint32_t>> selected_pages_per_wave;
    // LAANN's CPU trace records cached and disk pages in separate lists. Keep
    // the same partition so a differential checker can compare both paths.
    std::vector<std::vector<uint32_t>> cached_pages_per_wave;
    std::vector<std::vector<uint32_t>> disk_pages_per_wave;
    std::vector<std::vector<uint32_t>> extra_cached_pages_per_wave;
    std::vector<bool> look_ahead_per_wave;
    std::vector<bool> convergence_per_wave;
    std::vector<uint32_t> top_ids;
    std::vector<float> top_distances;
};

struct SearchM1BatchResult {
    uint32_t kernel_launches = 0;
    uint32_t query_begin = 0;
    uint32_t query_count = 0;
    uint32_t completed_queries = 0;
    uint64_t total_pages_read = 0;
    uint32_t request_queue_capacity = 0;
    uint32_t io_depth = 0;
    uint64_t h2d_batches = 0;
    uint64_t h2d_copy_calls = 0;
    uint32_t max_h2d_batch_pages = 0;
    double search_elapsed_ms = 0.0;
    std::vector<uint32_t> waves_per_query;
    std::vector<uint32_t> pages_read_per_query;
    std::vector<uint32_t> cached_pages_per_query;
    std::vector<uint32_t> retset_size_per_query;
    std::vector<uint32_t> reranked_vectors_per_query;
    // Query-major arrays with topk entries for every query.
    std::vector<uint32_t> top_ids;
    std::vector<float> top_distances;
};

// Uses GPU gpu_id exclusively. Requests are emitted by a CUDA kernel, while
// LinuxAsyncFileReader performs O_DIRECT/io_uring reads. Each completed page is
// copied to GPU memory and verified by another CUDA kernel.
IoSmokeResult run_gpu_led_io_smoke(const std::string& index_file, int gpu_id,
                                   const std::vector<uint32_t>& page_ids);

// M0 compute primitive: generate LAANN's query-dependent PQ lookup table on
// GPU, score a contiguous candidate range from the real compressed-code file,
// and maintain its top-k on GPU. It rejects OPQ rotation files for now.
PqProbeResult run_gpu_pq_probe(const std::string& pivots_file,
                               const std::string& compressed_codes_file,
                               const std::string& query_file, int gpu_id,
                               uint32_t query_id, uint32_t candidate_begin,
                               uint32_t candidate_count, uint32_t topk);

// M0 navigation primitive for the current SIFT100M LAANN layout where each
// page contributes one navigation sample. The traversal state and all PQ
// comparisons execute in a CUDA kernel; CPU only loads immutable files.
NavProbeResult run_gpu_nav_probe(const std::string& pivots_file,
                                 const std::string& compressed_codes_file,
                                 const std::string& nav_graph_file,
                                 const std::string& query_file, int gpu_id,
                                 uint32_t query_id, uint32_t nav_l,
                                 bool verify_against_cpu = true);

// M0 page-processing primitive: CPU only obtains one O_DIRECT page; GPU
// parses its LAANN layout, computes full-precision L2 for the vectors, keeps
// per-page top-k and reads the merged neighbor-list header.
PageProbeResult run_gpu_page_probe(const std::string& index_file,
                                   const std::string& query_file, int gpu_id,
                                   uint32_t query_id, uint32_t page_id,
                                   uint32_t topk);

NeighborProbeResult run_gpu_neighbor_probe(const std::string& index_file,
                                           const std::string& pivots_file,
                                           const std::string& compressed_codes_file,
                                           const std::string& query_file,
                                           int gpu_id, uint32_t query_id,
                                           uint32_t page_id,
                                           uint32_t retset_capacity);

SearchM0Result run_gpu_search_m0(const std::string& index_file,
                                 const std::string& pivots_file,
                                 const std::string& compressed_codes_file,
                                 const std::string& nav_graph_file,
                                 const std::string& query_file, int gpu_id,
                                 uint32_t query_id, uint32_t nav_l,
                                 uint32_t l_search, uint32_t beam_width,
                                 uint32_t max_waves, uint32_t cache_pages,
                                 uint32_t topk);

// M1 persistent path. Once launched, the GPU owns the complete main-search
// loop and its termination. The calling CPU thread is restricted to servicing
// GPU_REQUESTED slots with O_DIRECT/io_uring and staging completed cold pages
// into the requested GPU slots.
SearchM1BatchResult run_gpu_search_m1(const std::string& index_file,
                                      const std::string& pivots_file,
                                      const std::string& compressed_codes_file,
                                      const std::string& nav_graph_file,
                                      const std::string& query_file, int gpu_id,
                                      uint32_t query_begin, uint32_t query_count,
                                      uint32_t nav_l, uint32_t l_search,
                                      uint32_t beam_width, uint32_t max_waves,
                                      uint32_t cache_pages, uint32_t topk,
                                      uint32_t persistence_window_width,
                                      float beamwidth_spike_ratio,
                                      float beam_decay_ratio,
                                      uint32_t io_queue_depth);

}  // namespace diskann::gpu_laann
