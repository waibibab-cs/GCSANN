#include "gpu_laann_io_bridge.h"

#include <cuda_runtime.h>
#include <thrust/execution_policy.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace diskann::gpu_laann {
namespace {

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

template <typename T>
std::vector<T> read_matrix_at(const std::string& file, uint64_t offset, uint32_t expected_rows,
                              uint32_t expected_cols, const char* name) {
    std::ifstream input(file, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open " + file);
    input.seekg(static_cast<std::streamoff>(offset));
    uint32_t rows = 0, cols = 0;
    input.read(reinterpret_cast<char*>(&rows), sizeof(rows));
    input.read(reinterpret_cast<char*>(&cols), sizeof(cols));
    if (!input || rows != expected_rows || cols != expected_cols) {
        throw std::runtime_error(std::string("unexpected ") + name + " matrix shape");
    }
    std::vector<T> values(static_cast<size_t>(rows) * cols);
    input.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(T)));
    if (!input) throw std::runtime_error(std::string("truncated ") + name + " matrix");
    return values;
}

struct PqPivots {
    uint32_t dim = 0;
    uint32_t chunks = 0;
    std::vector<float> centers;
    std::vector<float> centroid;
    std::vector<uint32_t> offsets;
};

PqPivots load_pivots(const std::string& pivots_file) {
    if (std::filesystem::exists(pivots_file + "_rotation_matrix.bin")) {
        throw std::runtime_error("OPQ rotation is not yet implemented in the Lab11 GPU M0 primitive");
    }
    std::ifstream input(pivots_file, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open pivot file");
    uint32_t offset_rows = 0, offset_cols = 0;
    input.read(reinterpret_cast<char*>(&offset_rows), sizeof(offset_rows));
    input.read(reinterpret_cast<char*>(&offset_cols), sizeof(offset_cols));
    if (!input || offset_rows != 4 || offset_cols != 1) {
        throw std::runtime_error("unexpected PQ pivot offset table");
    }
    uint64_t offsets[4]{};
    input.read(reinterpret_cast<char*>(offsets), sizeof(offsets));
    if (!input) throw std::runtime_error("truncated PQ pivot offset table");

    uint32_t centers_rows = 0, dimension = 0;
    input.seekg(static_cast<std::streamoff>(offsets[0]));
    input.read(reinterpret_cast<char*>(&centers_rows), sizeof(centers_rows));
    input.read(reinterpret_cast<char*>(&dimension), sizeof(dimension));
    if (!input || centers_rows != 256 || dimension == 0) throw std::runtime_error("unexpected PQ centers shape");

    PqPivots pivots;
    pivots.dim = dimension;
    pivots.centers = read_matrix_at<float>(pivots_file, offsets[0], 256, dimension, "PQ centers");
    pivots.centroid = read_matrix_at<float>(pivots_file, offsets[1], dimension, 1, "PQ centroid");

    input.clear();
    input.seekg(static_cast<std::streamoff>(offsets[2]));
    uint32_t chunk_rows = 0, chunk_cols = 0;
    input.read(reinterpret_cast<char*>(&chunk_rows), sizeof(chunk_rows));
    input.read(reinterpret_cast<char*>(&chunk_cols), sizeof(chunk_cols));
    if (!input || chunk_rows < 2 || chunk_cols != 1) throw std::runtime_error("unexpected PQ chunk-offset shape");
    pivots.offsets.resize(chunk_rows);
    input.read(reinterpret_cast<char*>(pivots.offsets.data()),
               static_cast<std::streamsize>(pivots.offsets.size() * sizeof(uint32_t)));
    if (!input || pivots.offsets.front() != 0 || pivots.offsets.back() != dimension) {
        throw std::runtime_error("invalid PQ chunk offsets");
    }
    pivots.chunks = chunk_rows - 1;
    return pivots;
}

std::vector<uint8_t> load_query(const std::string& query_file, uint32_t query_id, uint32_t expected_dim) {
    std::ifstream input(query_file, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open query file");
    uint32_t count = 0, dim = 0;
    input.read(reinterpret_cast<char*>(&count), sizeof(count));
    input.read(reinterpret_cast<char*>(&dim), sizeof(dim));
    if (!input || dim != expected_dim || query_id >= count) throw std::runtime_error("invalid query ID or dimension");
    input.seekg(static_cast<std::streamoff>(sizeof(uint32_t) * 2 + static_cast<uint64_t>(query_id) * dim));
    std::vector<uint8_t> query(dim);
    input.read(reinterpret_cast<char*>(query.data()), dim);
    if (!input) throw std::runtime_error("truncated query file");
    return query;
}

std::vector<uint8_t> load_codes(const std::string& code_file, uint32_t begin, uint32_t count, uint32_t chunks) {
    std::ifstream input(code_file, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open compressed PQ file");
    uint32_t points = 0, file_chunks = 0;
    input.read(reinterpret_cast<char*>(&points), sizeof(points));
    input.read(reinterpret_cast<char*>(&file_chunks), sizeof(file_chunks));
    if (!input || file_chunks != chunks || begin > points || count > points - begin) {
        throw std::runtime_error("candidate range is outside compressed PQ file");
    }
    input.seekg(static_cast<std::streamoff>(sizeof(uint32_t) * 2 + static_cast<uint64_t>(begin) * chunks));
    std::vector<uint8_t> codes(static_cast<size_t>(count) * chunks);
    input.read(reinterpret_cast<char*>(codes.data()), static_cast<std::streamsize>(codes.size()));
    if (!input) throw std::runtime_error("truncated compressed PQ data");
    return codes;
}

__global__ void build_lookup_kernel(const uint8_t* query, const float* centroid, const float* centers,
                                    const uint32_t* offsets, uint32_t chunks, uint32_t dim, float* lookup) {
    const uint32_t chunk = blockIdx.x;
    const uint32_t code = threadIdx.x;
    if (chunk >= chunks || code >= 256) return;
    float score = 0.0f;
    for (uint32_t d = offsets[chunk]; d < offsets[chunk + 1]; ++d) {
        const float q = static_cast<float>(query[d]) - centroid[d];
        const float diff = centers[code * dim + d] - q;
        score += diff * diff;
    }
    lookup[chunk * 256 + code] = score;
}

__global__ void score_candidates_kernel(const uint8_t* codes, uint32_t count, uint32_t chunks,
                                        const float* lookup, float* scores) {
    const uint32_t candidate = blockIdx.x * blockDim.x + threadIdx.x;
    if (candidate >= count) return;
    float score = 0.0f;
    const uint8_t* code = codes + static_cast<size_t>(candidate) * chunks;
    for (uint32_t chunk = 0; chunk < chunks; ++chunk) score += lookup[chunk * 256 + code[chunk]];
    scores[candidate] = score;
}

std::vector<float> cpu_scores(const std::vector<uint8_t>& query, const PqPivots& pivots,
                              const std::vector<uint8_t>& codes, uint32_t count) {
    std::vector<float> lookup(static_cast<size_t>(pivots.chunks) * 256, 0.0f);
    for (uint32_t chunk = 0; chunk < pivots.chunks; ++chunk) {
        for (uint32_t code = 0; code < 256; ++code) {
            float score = 0.0f;
            for (uint32_t d = pivots.offsets[chunk]; d < pivots.offsets[chunk + 1]; ++d) {
                const float q = static_cast<float>(query[d]) - pivots.centroid[d];
                const float diff = pivots.centers[code * pivots.dim + d] - q;
                score += diff * diff;
            }
            lookup[chunk * 256 + code] = score;
        }
    }
    std::vector<float> scores(count, 0.0f);
    for (uint32_t i = 0; i < count; ++i) {
        for (uint32_t chunk = 0; chunk < pivots.chunks; ++chunk) {
            scores[i] += lookup[chunk * 256 + codes[static_cast<size_t>(i) * pivots.chunks + chunk]];
        }
    }
    return scores;
}

}  // namespace

PqProbeResult run_gpu_pq_probe(const std::string& pivots_file, const std::string& compressed_codes_file,
                               const std::string& query_file, int gpu_id, uint32_t query_id,
                               uint32_t candidate_begin, uint32_t candidate_count, uint32_t topk) {
    if (candidate_count == 0 || topk == 0 || topk > candidate_count) throw std::invalid_argument("invalid top-k");
    const PqPivots pivots = load_pivots(pivots_file);
    const auto query = load_query(query_file, query_id, pivots.dim);
    const auto codes = load_codes(compressed_codes_file, candidate_begin, candidate_count, pivots.chunks);
    const auto reference = cpu_scores(query, pivots, codes, candidate_count);

    check_cuda(cudaSetDevice(gpu_id), "cudaSetDevice");
    uint8_t* d_query = nullptr;
    uint8_t* d_codes = nullptr;
    float* d_centroid = nullptr;
    float* d_centers = nullptr;
    uint32_t* d_offsets = nullptr;
    float* d_scores = nullptr;
    uint32_t* d_ids = nullptr;
    auto cleanup = [&]() {
        if (d_ids) cudaFree(d_ids); if (d_scores) cudaFree(d_scores); if (d_offsets) cudaFree(d_offsets);
        if (d_centers) cudaFree(d_centers); if (d_centroid) cudaFree(d_centroid); if (d_codes) cudaFree(d_codes);
        if (d_query) cudaFree(d_query);
    };
    try {
        check_cuda(cudaMalloc(&d_query, query.size()), "cudaMalloc(query)");
        check_cuda(cudaMalloc(&d_codes, codes.size()), "cudaMalloc(codes)");
        check_cuda(cudaMalloc(&d_centroid, pivots.centroid.size() * sizeof(float)), "cudaMalloc(centroid)");
        check_cuda(cudaMalloc(&d_centers, pivots.centers.size() * sizeof(float)), "cudaMalloc(centers)");
        check_cuda(cudaMalloc(&d_offsets, pivots.offsets.size() * sizeof(uint32_t)), "cudaMalloc(offsets)");
        check_cuda(cudaMalloc(&d_scores, candidate_count * sizeof(float)), "cudaMalloc(scores)");
        check_cuda(cudaMalloc(&d_ids, candidate_count * sizeof(uint32_t)), "cudaMalloc(ids)");
        check_cuda(cudaMemcpy(d_query, query.data(), query.size(), cudaMemcpyHostToDevice), "copy query");
        check_cuda(cudaMemcpy(d_codes, codes.data(), codes.size(), cudaMemcpyHostToDevice), "copy codes");
        check_cuda(cudaMemcpy(d_centroid, pivots.centroid.data(), pivots.centroid.size() * sizeof(float), cudaMemcpyHostToDevice), "copy centroid");
        check_cuda(cudaMemcpy(d_centers, pivots.centers.data(), pivots.centers.size() * sizeof(float), cudaMemcpyHostToDevice), "copy centers");
        check_cuda(cudaMemcpy(d_offsets, pivots.offsets.data(), pivots.offsets.size() * sizeof(uint32_t), cudaMemcpyHostToDevice), "copy offsets");

        float* d_lookup = nullptr;
        check_cuda(cudaMalloc(&d_lookup, static_cast<size_t>(pivots.chunks) * 256 * sizeof(float)), "cudaMalloc(lookup)");
        build_lookup_kernel<<<pivots.chunks, 256>>>(d_query, d_centroid, d_centers, d_offsets, pivots.chunks, pivots.dim, d_lookup);
        check_cuda(cudaGetLastError(), "build_lookup_kernel");
        score_candidates_kernel<<<(candidate_count + 255) / 256, 256>>>(d_codes, candidate_count, pivots.chunks, d_lookup, d_scores);
        check_cuda(cudaGetLastError(), "score_candidates_kernel");
        check_cuda(cudaDeviceSynchronize(), "GPU PQ scoring");

        std::vector<float> gpu_scores(candidate_count);
        check_cuda(cudaMemcpy(gpu_scores.data(), d_scores, gpu_scores.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy scores");
        PqProbeResult result{};
        result.candidate_count = candidate_count;
        result.topk = topk;
        for (uint32_t i = 0; i < candidate_count; ++i) result.max_score_abs_error = std::max(result.max_score_abs_error, std::abs(gpu_scores[i] - reference[i]));

        thrust::sequence(thrust::device, d_ids, d_ids + candidate_count, candidate_begin);
        thrust::stable_sort_by_key(thrust::device, d_scores, d_scores + candidate_count, d_ids);
        result.top_ids.resize(topk); result.top_scores.resize(topk);
        check_cuda(cudaMemcpy(result.top_ids.data(), d_ids, topk * sizeof(uint32_t), cudaMemcpyDeviceToHost), "copy top IDs");
        check_cuda(cudaMemcpy(result.top_scores.data(), d_scores, topk * sizeof(float), cudaMemcpyDeviceToHost), "copy top scores");

        std::vector<uint32_t> cpu_ids(candidate_count);
        for (uint32_t i = 0; i < candidate_count; ++i) cpu_ids[i] = candidate_begin + i;
        std::stable_sort(cpu_ids.begin(), cpu_ids.end(), [&](uint32_t lhs, uint32_t rhs) {
            return reference[lhs - candidate_begin] < reference[rhs - candidate_begin];
        });
        result.topk_matches_cpu = true;
        for (uint32_t i = 0; i < topk; ++i) {
            if (result.top_ids[i] != cpu_ids[i]) { result.topk_matches_cpu = false; break; }
        }
        cudaFree(d_lookup);
        cleanup();
        return result;
    } catch (...) { cleanup(); throw; }
}

}  // namespace diskann::gpu_laann
