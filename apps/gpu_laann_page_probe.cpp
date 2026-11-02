#include "gpu_laann_io_bridge.h"

#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <string>

namespace {
[[noreturn]] void usage(const char* message = nullptr) {
    if (message != nullptr) std::cerr << "Error: " << message << "\n";
    std::cerr << "Usage: gpu_laann_page_probe --index_file PATH --query_file PATH "
                 "[--gpu_id 1] [--query_id 0] [--page_id 0] [--topk 5]\n";
    std::exit(2);
}
uint32_t parse_u32(const std::string& value, const char* message) {
    size_t consumed = 0; const auto parsed = std::stoul(value, &consumed, 10);
    if (consumed != value.size() || parsed > UINT32_MAX) usage(message);
    return static_cast<uint32_t>(parsed);
}
}  // namespace

int main(int argc, char** argv) {
    std::string index_file, query_file; int gpu_id = 1;
    uint32_t query_id = 0, page_id = 0, topk = 5;
    for (int i = 1; i < argc; ++i) {
        const std::string option(argv[i]); if (option == "--help" || option == "-h") usage();
        if (i + 1 >= argc) usage("missing option value"); const std::string value(argv[++i]);
        if (option == "--index_file") index_file = value;
        else if (option == "--query_file") query_file = value;
        else if (option == "--gpu_id") gpu_id = static_cast<int>(parse_u32(value, "invalid --gpu_id"));
        else if (option == "--query_id") query_id = parse_u32(value, "invalid --query_id");
        else if (option == "--page_id") page_id = parse_u32(value, "invalid --page_id");
        else if (option == "--topk") topk = parse_u32(value, "invalid --topk");
        else usage(("unknown option " + option).c_str());
    }
    if (index_file.empty() || query_file.empty()) usage("--index_file and --query_file are required");
    try {
        const auto result = diskann::gpu_laann::run_gpu_page_probe(index_file, query_file, gpu_id, query_id, page_id, topk);
        std::cout << "[Lab11 M0] GPU LAANN page expansion primitive\n"
                  << "  page=" << result.page_id << ", vectors=" << result.vectors_in_page
                  << ", merged_neighbors=" << result.neighbor_count
                  << ", topk_matches_cpu=" << std::boolalpha << result.topk_matches_cpu
                  << ", neighbor_header_matches_cpu=" << result.neighbor_header_matches_cpu << "\n"
                  << "  GPU page top-k:";
        std::cout << std::fixed << std::setprecision(3);
        for (size_t i = 0; i < result.top_vector_ids.size(); ++i)
            std::cout << " (" << result.top_vector_ids[i] << ", " << result.top_distances[i] << ")";
        std::cout << "\n";
        return result.topk_matches_cpu && result.neighbor_header_matches_cpu ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "gpu_laann_page_probe failed: " << error.what() << "\n";
        return 1;
    }
}
