#include "gpu_laann_io_bridge.h"

#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <string>

namespace {
[[noreturn]] void usage(const char* message = nullptr) {
    if (message) std::cerr << "Error: " << message << "\n";
    std::cerr << "Usage: gpu_laann_neighbor_probe --index_file PATH --pivots_file PATH "
                 "--codes_file PATH --query_file PATH [--gpu_id 1] [--query_id 0] "
                 "[--page_id 500000] [--retset_capacity 120]\n";
    std::exit(2);
}
uint32_t parse_u32(const std::string& value, const char* message) {
    size_t consumed = 0; const auto parsed = std::stoul(value, &consumed, 10);
    if (consumed != value.size() || parsed > UINT32_MAX) usage(message);
    return static_cast<uint32_t>(parsed);
}
}  // namespace

int main(int argc, char** argv) {
    std::string index, pivots, codes, query; int gpu_id = 1;
    uint32_t query_id = 0, page_id = 500000, capacity = 120;
    for (int i = 1; i < argc; ++i) {
        const std::string option(argv[i]); if (option == "--help" || option == "-h") usage();
        if (i + 1 >= argc) usage("missing option value"); const std::string value(argv[++i]);
        if (option == "--index_file") index = value;
        else if (option == "--pivots_file") pivots = value;
        else if (option == "--codes_file") codes = value;
        else if (option == "--query_file") query = value;
        else if (option == "--gpu_id") gpu_id = static_cast<int>(parse_u32(value, "invalid --gpu_id"));
        else if (option == "--query_id") query_id = parse_u32(value, "invalid --query_id");
        else if (option == "--page_id") page_id = parse_u32(value, "invalid --page_id");
        else if (option == "--retset_capacity") capacity = parse_u32(value, "invalid --retset_capacity");
        else usage(("unknown option " + option).c_str());
    }
    if (index.empty() || pivots.empty() || codes.empty() || query.empty()) usage("all four input files are required");
    try {
        const auto result = diskann::gpu_laann::run_gpu_neighbor_probe(index, pivots, codes, query, gpu_id,
                                                                         query_id, page_id, capacity);
        std::cout << "[Lab11 M0] GPU LAANN neighbor-expansion primitive\n"
                  << "  page=" << result.page_id << ", page_neighbors=" << result.neighbor_count
                  << ", retained=" << result.retained_candidates
                  << ", queue_matches_cpu=" << std::boolalpha << result.queue_matches_cpu << "\n"
                  << "  GPU candidate queue:" << std::fixed << std::setprecision(3);
        for (size_t i = 0; i < result.candidate_ids.size(); ++i)
            std::cout << " (" << result.candidate_ids[i] << ", " << result.candidate_scores[i] << ")";
        std::cout << "\n";
        return result.queue_matches_cpu ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "gpu_laann_neighbor_probe failed: " << error.what() << "\n";
        return 1;
    }
}
