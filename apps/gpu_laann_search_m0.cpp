#include "gpu_laann_io_bridge.h"

#include <cstdlib>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

namespace {
[[noreturn]] void usage(const char* message = nullptr) {
    if (message) std::cerr << "Error: " << message << "\n";
    std::cerr << "Usage: gpu_laann_search_m0 --index_file PATH --pivots_file PATH --pq_codes_file PATH "
                 "--nav_graph_file PATH --query_file PATH [--gpu_id 1] [--query_id 0] "
                 "[--nav_l 100] [--l_search 120] [--beam_width 4] [--max_waves 0] [--cache_pages 0] [--topk 10] [--trace_file PATH]\n"
                 "  --max_waves 0 follows LAANN's cursor termination; a positive value is only a diagnostic guard.\n";
    std::exit(2);
}
uint32_t parse_u32(const std::string& value, const char* message) {
    size_t n = 0; const auto result = std::stoul(value, &n, 10);
    if (n != value.size() || result > UINT32_MAX) usage(message);
    return static_cast<uint32_t>(result);
}
}  // namespace

int main(int argc, char** argv) {
    std::string index, pivots, codes, nav, query, trace_file; int gpu = 1;
    uint32_t qid = 0, nav_l = 100, l = 120, beam = 4, waves = 0, cache_pages = 0, topk = 10;
    for (int i = 1; i < argc; ++i) {
        const std::string option(argv[i]); if (option == "--help" || option == "-h") usage();
        if (i + 1 >= argc) usage("missing option value"); const std::string value(argv[++i]);
        if (option == "--index_file") index = value; else if (option == "--pivots_file") pivots = value;
        else if (option == "--pq_codes_file") codes = value; else if (option == "--nav_graph_file") nav = value;
        else if (option == "--query_file") query = value; else if (option == "--gpu_id") gpu = static_cast<int>(parse_u32(value,"invalid --gpu_id"));
        else if (option == "--query_id") qid = parse_u32(value,"invalid --query_id"); else if (option == "--nav_l") nav_l = parse_u32(value,"invalid --nav_l");
        else if (option == "--l_search") l = parse_u32(value,"invalid --l_search"); else if (option == "--beam_width") beam = parse_u32(value,"invalid --beam_width");
        else if (option == "--max_waves") waves = parse_u32(value,"invalid --max_waves"); else if (option == "--cache_pages") cache_pages = parse_u32(value,"invalid --cache_pages"); else if (option == "--topk") topk = parse_u32(value,"invalid --topk");
        else if (option == "--trace_file") trace_file = value;
        else usage(("unknown option " + option).c_str());
    }
    if (index.empty() || pivots.empty() || codes.empty() || nav.empty() || query.empty()) usage("five input files are required");
    try {
        const auto result = diskann::gpu_laann::run_gpu_search_m0(index,pivots,codes,nav,query,gpu,qid,nav_l,l,beam,waves,cache_pages,topk);
        std::cout << "[Lab11 M0] GPU-owned LAANN main-search waves\n"
                  << "  query_id=" << qid << ", waves=" << result.waves << ", pages_read=" << result.pages_read
                  << ", GPU-cache pages=" << result.cached_pages_processed << ", retset_size=" << result.retset_size << ", reranked_vectors=" << result.reranked_vectors << "\n"
                  << "  GPU full-precision top-" << result.top_ids.size() << ":" << std::fixed << std::setprecision(3);
        for (size_t i = 0; i < result.top_ids.size(); ++i) std::cout << " (" << result.top_ids[i] << ", " << result.top_distances[i] << ")";
        std::cout << "\n";
        if (!trace_file.empty()) {
            std::ofstream trace(trace_file);
            if (!trace) throw std::runtime_error("cannot create trace file");
            trace << "wave,look_ahead,convergence,source,page_id\n";
            for (size_t wave = 0; wave < result.selected_pages_per_wave.size(); ++wave) {
                // Match LAANN's QueryPageExpansionTrace convention: cached
                // pages first, then disk pages, while preserving each list's
                // candidate-queue order.
                const int look_ahead = result.look_ahead_per_wave[wave] ? 1 : 0;
                const int convergence = result.convergence_per_wave[wave] ? 1 : 0;
                for (uint32_t page_id : result.cached_pages_per_wave[wave]) trace << wave << ',' << look_ahead << ',' << convergence << ",cache," << page_id << '\n';
                for (uint32_t page_id : result.disk_pages_per_wave[wave]) trace << wave << ',' << look_ahead << ',' << convergence << ",disk," << page_id << '\n';
                if (wave < result.extra_cached_pages_per_wave.size())
                    for (uint32_t page_id : result.extra_cached_pages_per_wave[wave]) trace << wave << ',' << look_ahead << ',' << convergence << ",overflow_cache," << page_id << '\n';
            }
        }
    } catch (const std::exception& error) { std::cerr << "gpu_laann_search_m0 failed: " << error.what() << "\n"; return 1; }
}
