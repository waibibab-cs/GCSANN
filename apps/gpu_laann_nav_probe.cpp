#include "gpu_laann_io_bridge.h"

#include <cuda_runtime.h>

#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>

namespace {
[[noreturn]] void usage(const char* message = nullptr) {
    if (message != nullptr) std::cerr << "Error: " << message << "\n";
    std::cerr << "Usage: gpu_laann_nav_probe --pivots_file PATH --pq_codes_file PATH "
                 "--nav_graph_file PATH --query_file PATH [--gpu_id 1] "
                 "[--query_id 0] [--nav_l 100]\n";
    std::exit(2);
}

uint32_t parse_u32(const std::string& value, const char* option) {
    size_t consumed = 0;
    const auto parsed = std::stoul(value, &consumed, 10);
    if (consumed != value.size() || parsed > UINT32_MAX) usage(option);
    return static_cast<uint32_t>(parsed);
}
}  // namespace

int main(int argc, char** argv) {
    std::string pivots_file, pq_codes_file, nav_graph_file, query_file;
    int gpu_id = 1;
    uint32_t query_id = 0, nav_l = 100;
    for (int i = 1; i < argc; ++i) {
        const std::string option(argv[i]);
        if (option == "--help" || option == "-h") usage();
        if (i + 1 >= argc) usage("missing argument value");
        const std::string value(argv[++i]);
        if (option == "--pivots_file") pivots_file = value;
        else if (option == "--pq_codes_file") pq_codes_file = value;
        else if (option == "--nav_graph_file") nav_graph_file = value;
        else if (option == "--query_file") query_file = value;
        else if (option == "--gpu_id") gpu_id = static_cast<int>(parse_u32(value, "invalid --gpu_id"));
        else if (option == "--query_id") query_id = parse_u32(value, "invalid --query_id");
        else if (option == "--nav_l") nav_l = parse_u32(value, "invalid --nav_l");
        else usage(("unknown option " + option).c_str());
    }
    if (pivots_file.empty() || pq_codes_file.empty() || nav_graph_file.empty() || query_file.empty()) {
        usage("four file paths are required");
    }
    try {
        const auto result = diskann::gpu_laann::run_gpu_nav_probe(
            pivots_file, pq_codes_file, nav_graph_file, query_file, gpu_id, query_id, nav_l);
        std::cout << "[Lab11 M0] GPU LAANN navigation primitive\n"
                  << "  expanded_nav_nodes=" << result.nav_nodes_expanded
                  << ", final_queue=" << result.queue_size
                  << ", queue_matches_cpu=" << std::boolalpha << result.queue_matches_cpu << "\n"
                  << "  navigation vector IDs:";
        for (const uint32_t id : result.nav_vector_ids) std::cout << " " << id;
        std::cout << "\n  unique seed pages:";
        for (const uint32_t page : result.seed_page_ids) std::cout << " " << page;
        std::cout << "\n";
        return result.queue_matches_cpu ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "gpu_laann_nav_probe failed: " << error.what() << "\n";
        return 1;
    }
}
