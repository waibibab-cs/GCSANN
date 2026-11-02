#include "gpu_laann_io_bridge.h"

#include <cuda_runtime.h>

#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <string>

namespace {

[[noreturn]] void usage(const char* message = nullptr) {
    if (message != nullptr) std::cerr << "Error: " << message << "\n";
    std::cerr << "Usage: gpu_laann_pq_probe --pivots_file PATH --pq_codes_file PATH "
                 "--query_file PATH [--gpu_id 1] [--query_id 0] "
                 "[--candidate_begin 0] [--candidate_count 4096] [--topk 60]\n";
    std::exit(2);
}

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

uint32_t parse_u32(const std::string& value, const char* option) {
    size_t consumed = 0;
    const auto parsed = std::stoul(value, &consumed, 10);
    if (consumed != value.size() || parsed > UINT32_MAX) usage(option);
    return static_cast<uint32_t>(parsed);
}

}  // namespace

int main(int argc, char** argv) {
    std::string pivots_file;
    std::string pq_codes_file;
    std::string query_file;
    int gpu_id = 1;
    uint32_t query_id = 0;
    uint32_t candidate_begin = 0;
    uint32_t candidate_count = 4096;
    uint32_t topk = 60;

    for (int i = 1; i < argc; ++i) {
        const std::string option(argv[i]);
        if (option == "--help" || option == "-h") usage();
        if (i + 1 >= argc) usage("missing argument value");
        const std::string value(argv[++i]);
        if (option == "--pivots_file") pivots_file = value;
        else if (option == "--pq_codes_file") pq_codes_file = value;
        else if (option == "--query_file") query_file = value;
        else if (option == "--gpu_id") gpu_id = static_cast<int>(parse_u32(value, "invalid --gpu_id"));
        else if (option == "--query_id") query_id = parse_u32(value, "invalid --query_id");
        else if (option == "--candidate_begin") candidate_begin = parse_u32(value, "invalid --candidate_begin");
        else if (option == "--candidate_count") candidate_count = parse_u32(value, "invalid --candidate_count");
        else if (option == "--topk") topk = parse_u32(value, "invalid --topk");
        else usage(("unknown option " + option).c_str());
    }
    if (pivots_file.empty() || pq_codes_file.empty() || query_file.empty()) usage("three file paths are required");
    if (candidate_count == 0 || topk == 0 || topk > candidate_count) usage("require 0 < topk <= candidate_count");

    try {
        int device_count = 0;
        check_cuda(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
        if (gpu_id < 0 || gpu_id >= device_count) usage("--gpu_id is not a visible CUDA device");
        cudaDeviceProp properties{};
        check_cuda(cudaGetDeviceProperties(&properties, gpu_id), "cudaGetDeviceProperties");
        std::cout << "[Lab11 M0] GPU LAANN PQ candidate primitive\n"
                  << "  gpu=" << gpu_id << " (" << properties.name << ")\n"
                  << "  query=" << query_id << ", candidate range=[" << candidate_begin << ", "
                  << candidate_begin + candidate_count << "), topk=" << topk << "\n";
        const auto result = diskann::gpu_laann::run_gpu_pq_probe(
            pivots_file, pq_codes_file, query_file, gpu_id, query_id,
            candidate_begin, candidate_count, topk);
        std::cout << std::fixed << std::setprecision(6)
                  << "  max_score_abs_error=" << result.max_score_abs_error
                  << ", topk_matches_cpu=" << std::boolalpha << result.topk_matches_cpu << "\n"
                  << "  first five GPU candidates:";
        for (size_t i = 0; i < std::min<size_t>(5, result.top_ids.size()); ++i) {
            std::cout << " (" << result.top_ids[i] << ", " << result.top_scores[i] << ")";
        }
        std::cout << "\n";
        return result.topk_matches_cpu ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "gpu_laann_pq_probe failed: " << error.what() << "\n";
        return 1;
    }
}
