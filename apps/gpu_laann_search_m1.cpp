#include "gpu_laann_io_bridge.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {
[[noreturn]] void usage(const char* message = nullptr) {
    if (message) std::cerr << "Error: " << message << '\n';
    std::cerr
        << "Usage: gpu_laann_search_m1 --index_file PATH --pivots_file PATH "
           "--pq_codes_file PATH --nav_graph_file PATH --query_file PATH "
           "[--ground_truth_file PATH] "
           "[--gpu_id 0] [--query_begin 0] [--query_count 3] [--nav_l 100] "
           "[--l_search 60] [--beam_width 5] [--max_waves 0] "
           "[--cache_pages 4096] [--topk 25] [--persistence_window_width 0] "
           "[--beamwidth_spike_ratio 0.5] [--beam_decay_ratio 0.9] "
           "[--io_queue_depth 512]\n"
           "  One persistent CUDA kernel launch completes every query in the batch.\n";
    std::exit(2);
}

uint32_t parse_u32(const std::string& value, const char* message) {
    size_t parsed = 0;
    const auto result = std::stoul(value, &parsed, 10);
    if (parsed != value.size() || result > UINT32_MAX) usage(message);
    return static_cast<uint32_t>(result);
}

float parse_float(const std::string& value, const char* message) {
    size_t parsed = 0;
    const float result = std::stof(value, &parsed);
    if (parsed != value.size()) usage(message);
    return result;
}

double recall_at_10(const std::string& path, uint32_t query_begin,
                    uint32_t query_count, uint32_t topk,
                    const std::vector<uint32_t>& results) {
    if (path.empty()) return -1.0;
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open ground truth file");
    input.seekg(0, std::ios::end);
    const uint64_t file_bytes = static_cast<uint64_t>(input.tellg());
    input.seekg(0);
    uint32_t first = 0, second = 0;
    input.read(reinterpret_cast<char*>(&first), sizeof(first));
    input.read(reinterpret_cast<char*>(&second), sizeof(second));
    if (!input) throw std::runtime_error("invalid ground truth header");
    const bool diskann_bin = file_bytes == 8ULL + 2ULL * first * second * sizeof(uint32_t);
    const uint32_t width = diskann_bin ? second : first;
    const uint32_t total_queries = diskann_bin ? first :
        static_cast<uint32_t>(file_bytes /
                              (static_cast<uint64_t>(width + 1) * sizeof(uint32_t)));
    if (width < 10 || query_begin > total_queries || query_count > total_queries - query_begin)
        throw std::runtime_error("invalid ground truth dimensions");
    double hits = 0.0;
    std::vector<uint32_t> truth(width);
    for (uint32_t q = 0; q < query_count; ++q) {
        input.clear();
        if (diskann_bin) {
            input.seekg(static_cast<std::streamoff>(
                8ULL + static_cast<uint64_t>(query_begin + q) * width * sizeof(uint32_t)));
        } else {
            const uint64_t record_bytes = static_cast<uint64_t>(width + 1) * sizeof(uint32_t);
            input.seekg(static_cast<std::streamoff>(
                static_cast<uint64_t>(query_begin + q) * record_bytes + sizeof(uint32_t)));
        }
        input.read(reinterpret_cast<char*>(truth.data()),
                   static_cast<std::streamsize>(width * sizeof(uint32_t)));
        if (!input) throw std::runtime_error("truncated ground truth");
        for (uint32_t k = 0; k < std::min<uint32_t>(10, topk); ++k) {
            const uint32_t id = results[static_cast<size_t>(q) * topk + k];
            if (std::find(truth.begin(), truth.begin() + 10, id) != truth.begin() + 10)
                hits += 1.0;
        }
    }
    return hits / (static_cast<double>(query_count) * 10.0);
}
}  // namespace

int main(int argc, char** argv) {
    std::string index, pivots, codes, nav, query, ground_truth;
    int gpu = 0;
    uint32_t query_begin = 0, query_count = 3, nav_l = 100, l_search = 60;
    uint32_t beam_width = 5, max_waves = 0, cache_pages = 4096, topk = 25;
    uint32_t persistence_window_width = 0;
    uint32_t io_queue_depth = 512;
    float beamwidth_spike_ratio = 0.5f, beam_decay_ratio = 0.9f;

    for (int i = 1; i < argc; ++i) {
        const std::string option(argv[i]);
        if (option == "--help" || option == "-h") usage();
        if (i + 1 >= argc) usage("missing option value");
        const std::string value(argv[++i]);
        if (option == "--index_file") index = value;
        else if (option == "--pivots_file") pivots = value;
        else if (option == "--pq_codes_file") codes = value;
        else if (option == "--nav_graph_file") nav = value;
        else if (option == "--query_file") query = value;
        else if (option == "--ground_truth_file") ground_truth = value;
        else if (option == "--gpu_id") gpu = static_cast<int>(parse_u32(value, "invalid --gpu_id"));
        else if (option == "--query_begin") query_begin = parse_u32(value, "invalid --query_begin");
        else if (option == "--query_count") query_count = parse_u32(value, "invalid --query_count");
        else if (option == "--nav_l") nav_l = parse_u32(value, "invalid --nav_l");
        else if (option == "--l_search") l_search = parse_u32(value, "invalid --l_search");
        else if (option == "--beam_width") beam_width = parse_u32(value, "invalid --beam_width");
        else if (option == "--max_waves") max_waves = parse_u32(value, "invalid --max_waves");
        else if (option == "--cache_pages") cache_pages = parse_u32(value, "invalid --cache_pages");
        else if (option == "--topk") topk = parse_u32(value, "invalid --topk");
        else if (option == "--persistence_window_width") persistence_window_width = parse_u32(value, "invalid --persistence_window_width");
        else if (option == "--beamwidth_spike_ratio") beamwidth_spike_ratio = parse_float(value, "invalid --beamwidth_spike_ratio");
        else if (option == "--beam_decay_ratio") beam_decay_ratio = parse_float(value, "invalid --beam_decay_ratio");
        else if (option == "--io_queue_depth") io_queue_depth = parse_u32(value, "invalid --io_queue_depth");
        else usage(("unknown option " + option).c_str());
    }
    if (index.empty() || pivots.empty() || codes.empty() || nav.empty() || query.empty())
        usage("five input files are required");

    try {
        const auto start = std::chrono::steady_clock::now();
        const auto result = diskann::gpu_laann::run_gpu_search_m1(
            index, pivots, codes, nav, query, gpu, query_begin, query_count,
            nav_l, l_search, beam_width, max_waves, cache_pages, topk,
            persistence_window_width, beamwidth_spike_ratio, beam_decay_ratio,
            io_queue_depth);
        const double total_elapsed_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - start).count();
        const double search_elapsed_seconds = result.search_elapsed_ms / 1000.0;
        const double effective_ssd_gib_s = static_cast<double>(result.total_pages_read) *
            4096.0 / search_elapsed_seconds / (1024.0 * 1024.0 * 1024.0);
        const double pages_per_h2d = result.h2d_copy_calls
            ? static_cast<double>(result.total_pages_read) / result.h2d_copy_calls : 0.0;
        const double recall = recall_at_10(
            ground_truth, query_begin, query_count, topk, result.top_ids);
        std::cout << "[Lab11 M1] single-launch persistent GPU LAANN\n"
                  << "  kernel_launches=" << result.kernel_launches
                  << ", threads_per_block=32"
                  << ", cpu_worker_threads=3"
                  << ", direct_pinned_io=true"
                  << ", query_begin=" << result.query_begin
                  << ", query_count=" << result.query_count
                  << ", completed=" << result.completed_queries
                  << ", total_pages_read=" << result.total_pages_read
                  << ", request_queue_capacity=" << result.request_queue_capacity
                  << ", io_depth=" << result.io_depth
                  << ", h2d_batches=" << result.h2d_batches
                  << ", h2d_copy_calls=" << result.h2d_copy_calls
                  << ", pages_per_h2d=" << pages_per_h2d
                  << ", max_h2d_batch_pages=" << result.max_h2d_batch_pages
                  << ", effective_ssd_gib_s=" << effective_ssd_gib_s
                  << ", search_elapsed_s=" << std::fixed << std::setprecision(6) << search_elapsed_seconds
                  << ", total_elapsed_s=" << total_elapsed_seconds
                  << ", qps=" << static_cast<double>(query_count) / search_elapsed_seconds;
        if (recall >= 0.0) std::cout << ", recall@10=" << recall;
        std::cout << '\n';
        std::cout << std::fixed << std::setprecision(3);
        if (result.query_count <= 32) for (uint32_t q = 0; q < result.query_count; ++q) {
            std::cout << "  query_id=" << result.query_begin + q
                      << ", waves=" << result.waves_per_query[q]
                      << ", pages_read=" << result.pages_read_per_query[q]
                      << ", cached_pages=" << result.cached_pages_per_query[q]
                      << ", retset_size=" << result.retset_size_per_query[q]
                      << ", reranked_vectors=" << result.reranked_vectors_per_query[q]
                      << ", top-" << topk << ':';
            for (uint32_t k = 0; k < topk; ++k) {
                const size_t offset = static_cast<size_t>(q) * topk + k;
                std::cout << " (" << result.top_ids[offset] << ", "
                          << result.top_distances[offset] << ')';
            }
            std::cout << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << "gpu_laann_search_m1 failed: " << error.what() << '\n';
        return 1;
    }
}
