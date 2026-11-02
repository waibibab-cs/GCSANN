#include "gpu_laann_io_bridge.h"

#include <cuda_runtime.h>

#include <cerrno>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

[[noreturn]] void usage(const char* message = nullptr) {
    if (message != nullptr) {
        std::cerr << "Error: " << message << "\n";
    }
    std::cerr << "Usage: gpu_laann_io_smoke --index_file PATH [--gpu_id 1] "
                 "[--page_ids 0,1,2]\n"
                 "\n"
                 "The page IDs are LAANN logical pages: read offset is "
                 "(1 + page_id) * 4096. The default list exercises both the "
                 "first page and representative cold-page offsets.\n";
    std::exit(2);
}

std::vector<uint32_t> parse_page_ids(const std::string& text) {
    std::vector<uint32_t> page_ids;
    std::stringstream input(text);
    std::string item;
    while (std::getline(input, item, ',')) {
        if (item.empty()) {
            usage("empty page ID");
        }
        size_t consumed = 0;
        const unsigned long value = std::stoul(item, &consumed, 10);
        if (consumed != item.size() || value > UINT32_MAX) {
            usage("invalid page ID");
        }
        page_ids.push_back(static_cast<uint32_t>(value));
    }
    if (page_ids.empty()) {
        usage("at least one page ID is required");
    }
    return page_ids;
}

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string index_file;
    int gpu_id = 1;
    std::vector<uint32_t> page_ids{0, 1, 359170};

    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg == "--help" || arg == "-h") {
            usage();
        }
        if (i + 1 >= argc) {
            usage("missing argument value");
        }
        const std::string value(argv[++i]);
        if (arg == "--index_file") {
            index_file = value;
        } else if (arg == "--gpu_id") {
            gpu_id = std::stoi(value);
        } else if (arg == "--page_ids") {
            page_ids = parse_page_ids(value);
        } else {
            usage(("unknown option " + arg).c_str());
        }
    }

    if (index_file.empty()) {
        usage("--index_file is required");
    }

    try {
        int device_count = 0;
        check_cuda(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
        if (gpu_id < 0 || gpu_id >= device_count) {
            usage("--gpu_id is not a visible CUDA device");
        }

        cudaDeviceProp properties{};
        check_cuda(cudaGetDeviceProperties(&properties, gpu_id), "cudaGetDeviceProperties");
        std::cout << "[Lab11 M0] GPU-led LAANN I/O bridge\n"
                  << "  gpu=" << gpu_id << " (" << properties.name << ")\n"
                  << "  index=" << index_file << "\n"
                  << "  requested logical pages=" << page_ids.size() << "\n";

        const auto result = diskann::gpu_laann::run_gpu_led_io_smoke(index_file, gpu_id, page_ids);
        std::cout << std::fixed << std::setprecision(3)
                  << "  completed=" << result.completed_pages << "/" << result.requested_pages
                  << ", verified=" << result.verified_pages
                  << ", failed=" << result.failed_pages
                  << ", elapsed_ms=" << result.elapsed_ms << "\n";
        return result.failed_pages == 0 && result.verified_pages == result.requested_pages ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "gpu_laann_io_smoke failed: " << error.what() << "\n";
        return 1;
    }
}
