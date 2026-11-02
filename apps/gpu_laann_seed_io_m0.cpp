#include "gpu_laann_io_bridge.h"

#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <string>

namespace {
[[noreturn]] void usage(const char* message = nullptr) {
    if (message != nullptr) std::cerr << "Error: " << message << "\n";
    std::cerr << "Usage: gpu_laann_seed_io_m0 --index_file PATH --pivots_file PATH "
                 "--pq_codes_file PATH --nav_graph_file PATH --query_file PATH "
                 "[--gpu_id 1] [--query_id 0] [--nav_l 100]\n";
    std::exit(2);
}
uint32_t parse_u32(const std::string& value, const char* message) {
    size_t consumed = 0; const auto parsed = std::stoul(value, &consumed, 10);
    if (consumed != value.size() || parsed > UINT32_MAX) usage(message);
    return static_cast<uint32_t>(parsed);
}
}  // namespace

int main(int argc, char** argv) {
    std::string index_file, pivots_file, pq_codes_file, nav_graph_file, query_file;
    int gpu_id = 1; uint32_t query_id = 0, nav_l = 100;
    for (int i = 1; i < argc; ++i) {
        const std::string option(argv[i]); if (option == "--help" || option == "-h") usage();
        if (i + 1 >= argc) usage("missing option value"); const std::string value(argv[++i]);
        if (option == "--index_file") index_file = value;
        else if (option == "--pivots_file") pivots_file = value;
        else if (option == "--pq_codes_file") pq_codes_file = value;
        else if (option == "--nav_graph_file") nav_graph_file = value;
        else if (option == "--query_file") query_file = value;
        else if (option == "--gpu_id") gpu_id = static_cast<int>(parse_u32(value, "invalid --gpu_id"));
        else if (option == "--query_id") query_id = parse_u32(value, "invalid --query_id");
        else if (option == "--nav_l") nav_l = parse_u32(value, "invalid --nav_l");
        else usage(("unknown option " + option).c_str());
    }
    if (index_file.empty() || pivots_file.empty() || pq_codes_file.empty() || nav_graph_file.empty() || query_file.empty()) usage("five file paths are required");
    try {
        const auto nav = diskann::gpu_laann::run_gpu_nav_probe(pivots_file, pq_codes_file, nav_graph_file,
                                                                 query_file, gpu_id, query_id, nav_l);
        if (!nav.queue_matches_cpu || nav.seed_page_ids.empty()) {
            std::cerr << "GPU navigation reference validation failed; refusing I/O phase\n";
            return 1;
        }
        const auto io = diskann::gpu_laann::run_gpu_led_io_smoke(index_file, gpu_id, nav.seed_page_ids);
        std::cout << "[Lab11 M0] GPU navigation -> GPU-issued I/O wave\n"
                  << "  navigation expanded=" << nav.nav_nodes_expanded
                  << ", seed_pages=" << nav.seed_page_ids.size()
                  << ", cpu_reference_match=" << std::boolalpha << nav.queue_matches_cpu << "\n"
                  << std::fixed << std::setprecision(3)
                  << "  io completed=" << io.completed_pages << "/" << io.requested_pages
                  << ", GPU-verified=" << io.verified_pages
                  << ", failed=" << io.failed_pages
                  << ", io_wave_ms=" << io.elapsed_ms << "\n";
        return io.failed_pages == 0 && io.verified_pages == io.requested_pages ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "gpu_laann_seed_io_m0 failed: " << error.what() << "\n";
        return 1;
    }
}
