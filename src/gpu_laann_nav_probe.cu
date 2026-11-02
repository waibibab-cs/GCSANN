#include "gpu_laann_io_bridge.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace diskann::gpu_laann {
namespace {
constexpr uint32_t kMaxNavL = 128;

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

struct Pivots { uint32_t dim, chunks; std::vector<float> centers, centroid; std::vector<uint32_t> offsets; };
struct NavGraph { uint32_t nodes, degree, entry_id, samples_per_page, page_capacity; std::vector<uint32_t> neighbors; };
struct Entry { uint32_t id; float distance; uint32_t expanded; };

template <typename T>
std::vector<T> read_data(std::ifstream& input, size_t count, const char* description) {
    std::vector<T> result(count);
    input.read(reinterpret_cast<char*>(result.data()), static_cast<std::streamsize>(count * sizeof(T)));
    if (!input) throw std::runtime_error(std::string("truncated ") + description);
    return result;
}

Pivots load_pivots(const std::string& file) {
    if (std::filesystem::exists(file + "_rotation_matrix.bin")) throw std::runtime_error("OPQ rotation is unsupported in M0 nav");
    std::ifstream input(file, std::ios::binary); if (!input) throw std::runtime_error("cannot open pivots");
    uint32_t rows = 0, cols = 0; input.read(reinterpret_cast<char*>(&rows), 4); input.read(reinterpret_cast<char*>(&cols), 4);
    if (!input || rows != 4 || cols != 1) throw std::runtime_error("invalid pivot offset table");
    uint64_t offsets[4]{}; input.read(reinterpret_cast<char*>(offsets), sizeof(offsets));
    input.seekg(static_cast<std::streamoff>(offsets[0])); input.read(reinterpret_cast<char*>(&rows), 4); input.read(reinterpret_cast<char*>(&cols), 4);
    if (!input || rows != 256 || cols == 0) throw std::runtime_error("invalid PQ centers");
    Pivots result{}; result.dim = cols;
    result.centers = read_data<float>(input, static_cast<size_t>(rows) * cols, "PQ centers");
    input.clear(); input.seekg(static_cast<std::streamoff>(offsets[1])); input.read(reinterpret_cast<char*>(&rows), 4); input.read(reinterpret_cast<char*>(&cols), 4);
    if (!input || rows != result.dim || cols != 1) throw std::runtime_error("invalid PQ centroid");
    result.centroid = read_data<float>(input, result.dim, "PQ centroid");
    input.clear(); input.seekg(static_cast<std::streamoff>(offsets[2])); input.read(reinterpret_cast<char*>(&rows), 4); input.read(reinterpret_cast<char*>(&cols), 4);
    if (!input || rows < 2 || cols != 1) throw std::runtime_error("invalid PQ offsets");
    result.offsets = read_data<uint32_t>(input, rows, "PQ offsets"); result.chunks = rows - 1;
    if (result.offsets.front() != 0 || result.offsets.back() != result.dim) throw std::runtime_error("bad PQ offsets");
    return result;
}

std::vector<uint8_t> load_query(const std::string& file, uint32_t id, uint32_t dim) {
    std::ifstream input(file, std::ios::binary); if (!input) throw std::runtime_error("cannot open query file");
    uint32_t count = 0, file_dim = 0; input.read(reinterpret_cast<char*>(&count), 4); input.read(reinterpret_cast<char*>(&file_dim), 4);
    if (!input || file_dim != dim || id >= count) throw std::runtime_error("invalid query");
    input.seekg(static_cast<std::streamoff>(8ULL + static_cast<uint64_t>(id) * dim)); return read_data<uint8_t>(input, dim, "query");
}

std::vector<uint8_t> load_all_codes(const std::string& file, uint32_t expected_chunks, uint32_t& points) {
    std::ifstream input(file, std::ios::binary); if (!input) throw std::runtime_error("cannot open PQ codes");
    uint32_t chunks = 0; input.read(reinterpret_cast<char*>(&points), 4); input.read(reinterpret_cast<char*>(&chunks), 4);
    if (!input || chunks != expected_chunks) throw std::runtime_error("unexpected PQ code header");
    return read_data<uint8_t>(input, static_cast<size_t>(points) * chunks, "PQ codes");
}

NavGraph load_nav(const std::string& file, uint32_t expected_pages) {
    std::ifstream input(file, std::ios::binary); if (!input) throw std::runtime_error("cannot open nav graph");
    uint64_t metadata[5]{}; input.read(reinterpret_cast<char*>(metadata), sizeof(metadata));
    if (!input || metadata[0] > UINT32_MAX || metadata[1] > UINT32_MAX || metadata[2] > UINT32_MAX || metadata[3] > UINT32_MAX || metadata[4] > UINT32_MAX) throw std::runtime_error("invalid nav metadata");
    const uint64_t edge_bytes = metadata[0] * metadata[1] * sizeof(uint32_t);
    const uint64_t legacy_size = sizeof(metadata) + edge_bytes;
    const uint64_t extended_size = legacy_size + sizeof(uint64_t);
    input.seekg(0, std::ios::end);
    const uint64_t file_size = static_cast<uint64_t>(input.tellg());
    if (file_size == extended_size) {
        // The sixth word is only relevant to page-subsampled graphs, which
        // M0 rejects below. Consume it so the edge stream remains aligned.
        uint64_t total_pages = 0;
        input.seekg(sizeof(metadata), std::ios::beg);
        input.read(reinterpret_cast<char*>(&total_pages), sizeof(total_pages));
        if (!input) throw std::runtime_error("truncated extended nav header");
    } else if (file_size != legacy_size) {
        throw std::runtime_error("nav graph size does not match its header");
    }
    input.clear();
    input.seekg(file_size == extended_size ? static_cast<std::streamoff>(extended_size - edge_bytes)
                                           : static_cast<std::streamoff>(sizeof(metadata)),
                std::ios::beg);
    NavGraph graph{static_cast<uint32_t>(metadata[0]), static_cast<uint32_t>(metadata[1]), static_cast<uint32_t>(metadata[2]), static_cast<uint32_t>(metadata[3]), static_cast<uint32_t>(metadata[4]), {}};
    // Current SIFT100M index: exactly one top-vector sample per page. Supporting
    // only this explicit layout prevents a silent incorrect original-id mapping.
    if (graph.samples_per_page != 1 || graph.page_capacity == 0 ||
        (expected_pages != 0 && graph.nodes != expected_pages)) {
        throw std::runtime_error("M0 nav supports only one sample per page");
    }
    graph.neighbors = read_data<uint32_t>(input, static_cast<size_t>(graph.nodes) * graph.degree, "nav edges");
    return graph;
}

__device__ bool less_entry(const Entry& lhs, const Entry& rhs) { return lhs.distance < rhs.distance || (lhs.distance == rhs.distance && lhs.id < rhs.id); }
__device__ void insert_entry(Entry* queue, uint32_t& size, uint32_t& cursor, uint32_t cap, uint32_t id, float distance) {
    Entry candidate{id, distance, 0};
    if (size == cap && less_entry(queue[size - 1], candidate)) return;
    uint32_t lo = 0, hi = size;
    while (lo < hi) {
        const uint32_t mid = (lo + hi) >> 1;
        if (less_entry(candidate, queue[mid])) hi = mid;
        else if (queue[mid].id == id) return;
        else lo = mid + 1;
    }
    if (lo < cap) {
        for (uint32_t i = size; i > lo; --i) queue[i] = queue[i - 1];
        queue[lo] = candidate;
        if (size < cap) ++size;
        if (lo < cursor) cursor = lo;
    }
}

__global__ void nav_search_kernel(const uint8_t* query, const float* centroid, const float* centers, const uint32_t* offsets,
                                  const uint8_t* codes, const uint32_t* edges, uint32_t chunks, uint32_t dim,
                                  uint32_t page_capacity, uint32_t degree, uint32_t entry_id, uint32_t nav_l,
                                  uint32_t* out_ids, uint32_t* out_size, uint32_t* out_expanded) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    float lookup[20 * 256];
    if (chunks > 20 || nav_l > kMaxNavL) return;
    for (uint32_t chunk = 0; chunk < chunks; ++chunk) for (uint32_t code = 0; code < 256; ++code) {
        float distance = 0.0f;
        for (uint32_t d = offsets[chunk]; d < offsets[chunk + 1]; ++d) {
            const float delta = centers[code * dim + d] - (static_cast<float>(query[d]) - centroid[d]);
            distance += delta * delta;
        }
        lookup[chunk * 256 + code] = distance;
    }
    auto score = [&](uint32_t id) {
        float distance = 0.0f; const uint8_t* code = codes + static_cast<size_t>(id) * chunks;
        for (uint32_t chunk = 0; chunk < chunks; ++chunk) distance += lookup[chunk * 256 + code[chunk]];
        return distance;
    };
    Entry queue[kMaxNavL]; uint32_t size = 0, cursor = 0, expanded = 0;
    insert_entry(queue, size, cursor, nav_l, entry_id, score(entry_id));
    while (cursor < size) {
        const uint32_t current = cursor; queue[cursor].expanded = 1;
        while (cursor < size && queue[cursor].expanded != 0) ++cursor;
        ++expanded;
        const uint32_t nav_index = queue[current].id / page_capacity;
        const uint32_t* neighbors = edges + static_cast<size_t>(nav_index) * degree;
        for (uint32_t i = 0; i < degree; ++i) insert_entry(queue, size, cursor, nav_l, neighbors[i], score(neighbors[i]));
    }
    for (uint32_t i = 0; i < size; ++i) out_ids[i] = queue[i].id;
    *out_size = size; *out_expanded = expanded;
}

float score_cpu(uint32_t id, const std::vector<float>& lookup, const std::vector<uint8_t>& codes, uint32_t chunks) {
    float result = 0.0f; for (uint32_t chunk = 0; chunk < chunks; ++chunk) result += lookup[chunk * 256 + codes[static_cast<size_t>(id) * chunks + chunk]]; return result;
}
std::vector<uint32_t> cpu_nav(const Pivots& pivots, const std::vector<uint8_t>& query, const std::vector<uint8_t>& codes,
                              const NavGraph& graph, uint32_t nav_l, uint32_t& expanded) {
    std::vector<float> lookup(static_cast<size_t>(pivots.chunks) * 256);
    for (uint32_t c = 0; c < pivots.chunks; ++c) for (uint32_t code = 0; code < 256; ++code) for (uint32_t d = pivots.offsets[c]; d < pivots.offsets[c + 1]; ++d) { const float x = pivots.centers[code * pivots.dim + d] - (static_cast<float>(query[d]) - pivots.centroid[d]); lookup[c * 256 + code] += x * x; }
    std::vector<Entry> queue; queue.reserve(nav_l); uint32_t cursor = 0; expanded = 0;
    auto insert = [&](uint32_t id, float distance) { Entry candidate{id, distance, 0}; if (queue.size() == nav_l && (queue.back().distance < distance || (queue.back().distance == distance && queue.back().id < id))) return; size_t lo = 0, hi = queue.size(); while (lo < hi) { size_t mid = (lo + hi) >> 1; if (candidate.distance < queue[mid].distance || (candidate.distance == queue[mid].distance && candidate.id < queue[mid].id)) hi = mid; else if (queue[mid].id == id) return; else lo = mid + 1; } if (lo < nav_l) { queue.insert(queue.begin() + static_cast<std::ptrdiff_t>(lo), candidate); if (queue.size() > nav_l) queue.pop_back(); if (lo < cursor) cursor = static_cast<uint32_t>(lo); } };
    insert(graph.entry_id, score_cpu(graph.entry_id, lookup, codes, pivots.chunks));
    while (cursor < queue.size()) { const uint32_t current = cursor; queue[cursor].expanded = 1; while (cursor < queue.size() && queue[cursor].expanded) ++cursor; ++expanded; const auto* edges = graph.neighbors.data() + static_cast<size_t>(queue[current].id / graph.page_capacity) * graph.degree; for (uint32_t i = 0; i < graph.degree; ++i) insert(edges[i], score_cpu(edges[i], lookup, codes, pivots.chunks)); }
    std::vector<uint32_t> ids; ids.reserve(queue.size()); for (const auto& entry : queue) ids.push_back(entry.id); return ids;
}
}  // namespace

NavProbeResult run_gpu_nav_probe(const std::string& pivots_file, const std::string& compressed_codes_file,
                                 const std::string& nav_graph_file, const std::string& query_file, int gpu_id,
                                 uint32_t query_id, uint32_t nav_l, bool verify_against_cpu) {
    if (nav_l == 0 || nav_l > kMaxNavL) throw std::invalid_argument("M0 nav_l must be in [1, 128]");
    const Pivots pivots = load_pivots(pivots_file); const auto query = load_query(query_file, query_id, pivots.dim);
    uint32_t point_count = 0; const auto codes = load_all_codes(compressed_codes_file, pivots.chunks, point_count);
    // Read metadata before deriving the expected page count so this code does
    // not silently hard-code SIFT100M's current 17-vector page capacity.
    NavGraph graph = load_nav(nav_graph_file, 0);
    const uint32_t expected_pages = (point_count + graph.page_capacity - 1) / graph.page_capacity;
    if (graph.nodes != expected_pages) throw std::runtime_error("navigation node count does not match PQ/page layout");
    uint32_t cpu_expanded = 0;
    std::vector<uint32_t> cpu_ids;
    if (verify_against_cpu) {
        cpu_ids = cpu_nav(pivots, query, codes, graph, nav_l, cpu_expanded);
    }
    check_cuda(cudaSetDevice(gpu_id), "cudaSetDevice");
    uint8_t *dq=nullptr,*dc=nullptr; float *dcent=nullptr,*dtable=nullptr; uint32_t *doff=nullptr,*dedge=nullptr,*dout=nullptr,*dsize=nullptr,*dexp=nullptr;
    auto clean=[&](){ if(dexp)cudaFree(dexp);if(dsize)cudaFree(dsize);if(dout)cudaFree(dout);if(dedge)cudaFree(dedge);if(doff)cudaFree(doff);if(dtable)cudaFree(dtable);if(dcent)cudaFree(dcent);if(dc)cudaFree(dc);if(dq)cudaFree(dq);};
    try {
        check_cuda(cudaMalloc(&dq,query.size()),"alloc query");check_cuda(cudaMalloc(&dc,codes.size()),"alloc codes");check_cuda(cudaMalloc(&dcent,pivots.centroid.size()*4),"alloc centroid");check_cuda(cudaMalloc(&dtable,pivots.centers.size()*4),"alloc centers");check_cuda(cudaMalloc(&doff,pivots.offsets.size()*4),"alloc offsets");check_cuda(cudaMalloc(&dedge,graph.neighbors.size()*4),"alloc nav edges");check_cuda(cudaMalloc(&dout,nav_l*4),"alloc output");check_cuda(cudaMalloc(&dsize,4),"alloc size");check_cuda(cudaMalloc(&dexp,4),"alloc expanded");
        check_cuda(cudaMemcpy(dq,query.data(),query.size(),cudaMemcpyHostToDevice),"copy query");check_cuda(cudaMemcpy(dc,codes.data(),codes.size(),cudaMemcpyHostToDevice),"copy codes");check_cuda(cudaMemcpy(dcent,pivots.centroid.data(),pivots.centroid.size()*4,cudaMemcpyHostToDevice),"copy centroid");check_cuda(cudaMemcpy(dtable,pivots.centers.data(),pivots.centers.size()*4,cudaMemcpyHostToDevice),"copy centers");check_cuda(cudaMemcpy(doff,pivots.offsets.data(),pivots.offsets.size()*4,cudaMemcpyHostToDevice),"copy offsets");check_cuda(cudaMemcpy(dedge,graph.neighbors.data(),graph.neighbors.size()*4,cudaMemcpyHostToDevice),"copy nav edges");
        nav_search_kernel<<<1,1>>>(dq,dcent,dtable,doff,dc,dedge,pivots.chunks,pivots.dim,graph.page_capacity,graph.degree,graph.entry_id,nav_l,dout,dsize,dexp);check_cuda(cudaGetLastError(),"nav kernel");check_cuda(cudaDeviceSynchronize(),"GPU navigation");
        NavProbeResult result{}; check_cuda(cudaMemcpy(&result.queue_size,dsize,4,cudaMemcpyDeviceToHost),"copy size");check_cuda(cudaMemcpy(&result.nav_nodes_expanded,dexp,4,cudaMemcpyDeviceToHost),"copy expanded");result.nav_vector_ids.resize(result.queue_size);check_cuda(cudaMemcpy(result.nav_vector_ids.data(),dout,result.queue_size*4,cudaMemcpyDeviceToHost),"copy nav output");result.queue_matches_cpu=!verify_against_cpu || (result.nav_nodes_expanded==cpu_expanded && result.nav_vector_ids==cpu_ids);for(const uint32_t id:result.nav_vector_ids){const uint32_t page=id/graph.page_capacity;if(std::find(result.seed_page_ids.begin(),result.seed_page_ids.end(),page)==result.seed_page_ids.end())result.seed_page_ids.push_back(page);}clean();return result;
    } catch (...) { clean(); throw; }
}
}  // namespace diskann::gpu_laann
