#include "gpu_laann_io_bridge.h"

#include "defaults.h"
#include "linux_async_file_reader.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace diskann::gpu_laann {
namespace {
constexpr uint32_t kPageBytes = static_cast<uint32_t>(defaults::SECTOR_LEN);
constexpr uint32_t kMaxVectorsPerPage = 32;

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}
struct IndexMeta { uint64_t points, dim, page_capacity, page_count, max_degree; };

IndexMeta load_index_meta(const std::string& file) {
    std::ifstream input(file, std::ios::binary); if (!input) throw std::runtime_error("cannot open index");
    uint32_t nr = 0, nc = 0; input.read(reinterpret_cast<char*>(&nr), 4); input.read(reinterpret_cast<char*>(&nc), 4);
    uint64_t values[8]{}; input.read(reinterpret_cast<char*>(values), sizeof(values));
    if (!input || nr != 8 || nc != 1 || values[1] == 0 || values[4] == 0) throw std::runtime_error("invalid LAANN index metadata");
    return {values[0], values[1], values[4], values[5], values[6]};
}

std::vector<uint8_t> load_query(const std::string& file, uint32_t id, uint32_t dim) {
    std::ifstream input(file, std::ios::binary); if (!input) throw std::runtime_error("cannot open query file");
    uint32_t count = 0, file_dim = 0; input.read(reinterpret_cast<char*>(&count), 4); input.read(reinterpret_cast<char*>(&file_dim), 4);
    if (!input || file_dim != dim || id >= count) throw std::runtime_error("invalid query ID or dimension");
    input.seekg(static_cast<std::streamoff>(8ULL + static_cast<uint64_t>(id) * dim));
    std::vector<uint8_t> query(dim); input.read(reinterpret_cast<char*>(query.data()), dim);
    if (!input) throw std::runtime_error("truncated query file"); return query;
}

__global__ void expand_page_kernel(const char* page, const uint8_t* query, uint32_t dim, uint32_t vectors,
                                   uint32_t page_id, uint32_t page_capacity, uint32_t topk, uint32_t* out_ids, float* out_distances,
                                   uint32_t* out_neighbor_count) {
    __shared__ float distances[kMaxVectorsPerPage];
    __shared__ uint32_t vector_offsets[kMaxVectorsPerPage];
    const uint32_t vector = threadIdx.x;
    if (vector < vectors) {
        const uint8_t* base = reinterpret_cast<const uint8_t*>(page) + static_cast<size_t>(vector) * dim;
        float distance = 0.0f;
        for (uint32_t d = 0; d < dim; ++d) { const float delta = static_cast<float>(query[d]) - static_cast<float>(base[d]); distance += delta * delta; }
        distances[vector] = distance;
        vector_offsets[vector] = vector;
    }
    if (vector == 0) {
        const auto* neighbor_header = reinterpret_cast<const uint32_t*>(page + static_cast<size_t>(vectors) * dim);
        *out_neighbor_count = *neighbor_header;
    }
    __syncthreads();
    if (vector == 0) {
        for (uint32_t rank = 0; rank < topk; ++rank) {
            uint32_t best = rank;
            for (uint32_t i = rank + 1; i < vectors; ++i) {
                const uint32_t lhs = page_id * page_capacity + vector_offsets[i];
                const uint32_t rhs = page_id * page_capacity + vector_offsets[best];
                if (distances[i] < distances[best] || (distances[i] == distances[best] && lhs < rhs)) best = i;
            }
            const float temp = distances[rank]; distances[rank] = distances[best]; distances[best] = temp;
            const uint32_t offset_temp = vector_offsets[rank]; vector_offsets[rank] = vector_offsets[best]; vector_offsets[best] = offset_temp;
            out_ids[rank] = page_id * page_capacity + vector_offsets[rank];
            out_distances[rank] = distances[rank];
        }
    }
}
}  // namespace

PageProbeResult run_gpu_page_probe(const std::string& index_file, const std::string& query_file, int gpu_id,
                                   uint32_t query_id, uint32_t page_id, uint32_t topk) {
    const IndexMeta meta = load_index_meta(index_file);
    if (meta.dim == 0 || meta.page_capacity == 0 || meta.page_capacity > kMaxVectorsPerPage ||
        meta.page_capacity * meta.dim + sizeof(uint32_t) > kPageBytes || page_id >= meta.page_count || topk == 0 || topk > meta.page_capacity) {
        throw std::runtime_error("unsupported page layout or page/topk range");
    }
    const uint32_t vectors = page_id + 1 == meta.page_count ? static_cast<uint32_t>(meta.points - static_cast<uint64_t>(page_id) * meta.page_capacity) : static_cast<uint32_t>(meta.page_capacity);
    const auto query = load_query(query_file, query_id, static_cast<uint32_t>(meta.dim));
    char* host_page = nullptr; uint8_t* d_query = nullptr; char* d_page = nullptr; uint32_t* d_ids = nullptr; float* d_distances = nullptr; uint32_t* d_neighbor_count = nullptr;
    auto cleanup = [&]() { if(d_neighbor_count)cudaFree(d_neighbor_count);if(d_distances)cudaFree(d_distances);if(d_ids)cudaFree(d_ids);if(d_page)cudaFree(d_page);if(d_query)cudaFree(d_query);if(host_page)std::free(host_page); };
    try {
        if (posix_memalign(reinterpret_cast<void**>(&host_page), kPageBytes, kPageBytes) != 0) throw std::bad_alloc();
        LinuxAsyncFileReader reader(index_file, 1); if (!reader.init()) throw std::runtime_error("io_uring initialization failed");
        if (!reader.prepare_read(host_page, kPageBytes, (static_cast<uint64_t>(page_id) + 1) * kPageBytes, host_page) || reader.submit_batch() != 1) throw std::runtime_error("could not submit page read");
        std::vector<void*> completed; if (reader.wait_completions(completed, 1) != 1) throw std::runtime_error("page read did not complete");
        check_cuda(cudaSetDevice(gpu_id), "cudaSetDevice"); check_cuda(cudaMalloc(&d_query, query.size()), "alloc query");check_cuda(cudaMalloc(&d_page,kPageBytes),"alloc page");check_cuda(cudaMalloc(&d_ids,topk*4),"alloc IDs");check_cuda(cudaMalloc(&d_distances,topk*4),"alloc distances");check_cuda(cudaMalloc(&d_neighbor_count,4),"alloc neighbor count");check_cuda(cudaMemcpy(d_query,query.data(),query.size(),cudaMemcpyHostToDevice),"copy query");check_cuda(cudaMemcpy(d_page,host_page,kPageBytes,cudaMemcpyHostToDevice),"copy page");
        expand_page_kernel<<<1,32>>>(d_page,d_query,static_cast<uint32_t>(meta.dim),vectors,page_id,static_cast<uint32_t>(meta.page_capacity),topk,d_ids,d_distances,d_neighbor_count);check_cuda(cudaGetLastError(),"page expansion kernel");check_cuda(cudaDeviceSynchronize(),"page expansion");
        PageProbeResult result{};result.page_id=page_id;result.vectors_in_page=vectors;result.top_vector_ids.resize(topk);result.top_distances.resize(topk);check_cuda(cudaMemcpy(result.top_vector_ids.data(),d_ids,topk*4,cudaMemcpyDeviceToHost),"copy IDs");check_cuda(cudaMemcpy(result.top_distances.data(),d_distances,topk*4,cudaMemcpyDeviceToHost),"copy distances");check_cuda(cudaMemcpy(&result.neighbor_count,d_neighbor_count,4,cudaMemcpyDeviceToHost),"copy neighbor count");
        std::vector<std::pair<float,uint32_t>> cpu;cpu.reserve(vectors);for(uint32_t v=0;v<vectors;++v){float d=0.0f;for(uint32_t x=0;x<meta.dim;++x){const float delta=static_cast<float>(query[x])-static_cast<float>(static_cast<uint8_t>(host_page[static_cast<size_t>(v)*meta.dim+x]));d+=delta*delta;}cpu.emplace_back(d,page_id*meta.page_capacity+v);}std::sort(cpu.begin(),cpu.end(),[](const auto& a,const auto& b){return a.first<b.first||(a.first==b.first&&a.second<b.second);});result.topk_matches_cpu=true;for(uint32_t i=0;i<topk;++i){if(result.top_vector_ids[i]!=cpu[i].second||result.top_distances[i]!=cpu[i].first){result.topk_matches_cpu=false;break;}}const auto cpu_neighbors=*reinterpret_cast<const uint32_t*>(host_page+static_cast<size_t>(vectors)*meta.dim);result.neighbor_header_matches_cpu=(cpu_neighbors==result.neighbor_count);cleanup();return result;
    } catch (...) { cleanup(); throw; }
}
}  // namespace diskann::gpu_laann
