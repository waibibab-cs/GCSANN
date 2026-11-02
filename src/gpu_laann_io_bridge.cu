#include "gpu_laann_io_bridge.h"

#include "defaults.h"
#include "linux_async_file_reader.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace diskann::gpu_laann {
namespace {

constexpr uint32_t kBlockBytes = static_cast<uint32_t>(defaults::SECTOR_LEN);

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

uint32_t host_checksum(const char* data) {
    uint32_t value = 0;
    for (uint32_t offset = 0; offset < kBlockBytes; offset += sizeof(uint32_t)) {
        uint32_t word = 0;
        std::memcpy(&word, data + offset, sizeof(word));
        value ^= word;
    }
    return value;
}

__global__ void emit_requests_kernel(const uint32_t* page_ids, uint32_t count, GpuIoRequest* ring) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }

    GpuIoRequest* request = &ring[index];
    request->query_id = index;
    request->page_id = page_ids[index];
    request->slot_id = index;
    request->file_offset = (static_cast<uint64_t>(page_ids[index]) + 1ULL) * kBlockBytes;
    request->io_result = 0;
    request->generation = 1;
    __threadfence_system();
    request->state = static_cast<uint32_t>(IoSlotState::GPU_REQUESTED);
}

__global__ void checksum_pages_kernel(const char* pages, uint32_t count, uint32_t* checksums) {
    const uint32_t page = blockIdx.x;
    if (page >= count) {
        return;
    }
    __shared__ uint32_t partial[256];
    uint32_t local = 0;
    // d_pages is cudaMalloc-aligned and each page starts at a 4 KiB boundary,
    // so a uint32_t view is valid on both the host and the device.
    const uint32_t* words = reinterpret_cast<const uint32_t*>(pages + static_cast<size_t>(page) * kBlockBytes);
    for (uint32_t word = threadIdx.x; word < kBlockBytes / sizeof(uint32_t); word += blockDim.x) {
        local ^= words[word];
    }
    partial[threadIdx.x] = local;
    __syncthreads();
    for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            partial[threadIdx.x] ^= partial[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        checksums[page] = partial[0];
    }
}

}  // namespace

IoSmokeResult run_gpu_led_io_smoke(const std::string& index_file, int gpu_id,
                                   const std::vector<uint32_t>& page_ids) {
    if (page_ids.empty()) {
        throw std::invalid_argument("page_ids must not be empty");
    }
    if (page_ids.size() > defaults::MAX_N_SECTOR_READS) {
        throw std::invalid_argument("M0 request count exceeds the 128-page io_uring depth");
    }

    IoSmokeResult result{};
    result.requested_pages = static_cast<uint32_t>(page_ids.size());
    const uint32_t count = result.requested_pages;
    // cudaHostRegisterMapped requires this flag to be set before this process
    // creates a context for the target GPU.
    const cudaError_t map_flag_status = cudaSetDeviceFlags(cudaDeviceMapHost);
    if (map_flag_status != cudaSuccess && map_flag_status != cudaErrorSetOnActiveProcess) {
        check_cuda(map_flag_status, "cudaSetDeviceFlags(cudaDeviceMapHost)");
    }
    check_cuda(cudaSetDevice(gpu_id), "cudaSetDevice");
    const auto start = std::chrono::steady_clock::now();

    GpuIoRequest* host_ring = nullptr;
    char* host_staging = nullptr;
    uint32_t* d_page_ids = nullptr;
    char* d_pages = nullptr;
    uint32_t* d_checksums = nullptr;
    std::vector<cudaEvent_t> copy_events(count, nullptr);

    auto cleanup = [&]() {
        for (cudaEvent_t event : copy_events) {
            if (event != nullptr) cudaEventDestroy(event);
        }
        if (d_checksums != nullptr) cudaFree(d_checksums);
        if (d_pages != nullptr) cudaFree(d_pages);
        if (d_page_ids != nullptr) cudaFree(d_page_ids);
        if (host_staging != nullptr) {
            cudaHostUnregister(host_staging);
            std::free(host_staging);
        }
        if (host_ring != nullptr) {
            cudaHostUnregister(host_ring);
            std::free(host_ring);
        }
    };

    try {
        void* allocation = nullptr;
        if (posix_memalign(&allocation, kBlockBytes, sizeof(GpuIoRequest) * count) != 0) {
            throw std::bad_alloc();
        }
        host_ring = static_cast<GpuIoRequest*>(allocation);
        std::memset(host_ring, 0, sizeof(GpuIoRequest) * count);
        check_cuda(cudaHostRegister(host_ring, sizeof(GpuIoRequest) * count,
                                    cudaHostRegisterMapped | cudaHostRegisterPortable),
                   "cudaHostRegister(control ring)");

        allocation = nullptr;
        if (posix_memalign(&allocation, kBlockBytes, static_cast<size_t>(kBlockBytes) * count) != 0) {
            throw std::bad_alloc();
        }
        host_staging = static_cast<char*>(allocation);
        check_cuda(cudaHostRegister(host_staging, static_cast<size_t>(kBlockBytes) * count,
                                    cudaHostRegisterPortable),
                   "cudaHostRegister(O_DIRECT staging)");

        GpuIoRequest* d_ring = nullptr;
        check_cuda(cudaHostGetDevicePointer(&d_ring, host_ring, 0), "cudaHostGetDevicePointer(control ring)");
        check_cuda(cudaMalloc(&d_page_ids, sizeof(uint32_t) * count), "cudaMalloc(page IDs)");
        check_cuda(cudaMalloc(&d_pages, static_cast<size_t>(kBlockBytes) * count), "cudaMalloc(page slots)");
        check_cuda(cudaMalloc(&d_checksums, sizeof(uint32_t) * count), "cudaMalloc(checksums)");
        check_cuda(cudaMemcpy(d_page_ids, page_ids.data(), sizeof(uint32_t) * count, cudaMemcpyHostToDevice),
                   "cudaMemcpy(page IDs)");

        constexpr uint32_t threads = 128;
        emit_requests_kernel<<<(count + threads - 1) / threads, threads>>>(d_page_ids, count, d_ring);
        check_cuda(cudaGetLastError(), "emit_requests_kernel launch");
        check_cuda(cudaDeviceSynchronize(), "emit_requests_kernel completion");

        LinuxAsyncFileReader reader(index_file, count);
        if (!reader.init()) {
            throw std::runtime_error("LinuxAsyncFileReader initialization failed");
        }
        for (uint32_t i = 0; i < count; ++i) {
            GpuIoRequest& request = host_ring[i];
            if (__atomic_load_n(&request.state, __ATOMIC_ACQUIRE) !=
                static_cast<uint32_t>(IoSlotState::GPU_REQUESTED)) {
                throw std::runtime_error("GPU did not publish an I/O request");
            }
            __atomic_store_n(&request.state, static_cast<uint32_t>(IoSlotState::CPU_SUBMITTED), __ATOMIC_RELEASE);
            char* buffer = host_staging + static_cast<size_t>(request.slot_id) * kBlockBytes;
            if (!reader.prepare_read(buffer, kBlockBytes, request.file_offset, &request)) {
                throw std::runtime_error("io_uring could not prepare a GPU-issued request");
            }
        }
        if (reader.submit_batch() != static_cast<int>(count)) {
            throw std::runtime_error("io_uring submitted fewer requests than GPU emitted");
        }

        std::vector<void*> completed;
        while (completed.size() < count) {
            std::vector<void*> batch;
            const int received = reader.wait_completions(batch, count - completed.size());
            if (received <= 0) {
                throw std::runtime_error("io_uring completion wait failed");
            }
            for (void* user_data : batch) {
                auto* request = static_cast<GpuIoRequest*>(user_data);
                const uint32_t state = __atomic_load_n(&request->state, __ATOMIC_ACQUIRE);
                if (state != static_cast<uint32_t>(IoSlotState::CPU_SUBMITTED)) {
                    throw std::runtime_error("unexpected I/O slot state at completion");
                }
                request->io_result = static_cast<int32_t>(kBlockBytes);
                __atomic_store_n(&request->state, static_cast<uint32_t>(IoSlotState::SSD_DONE), __ATOMIC_RELEASE);
                __atomic_store_n(&request->state, static_cast<uint32_t>(IoSlotState::H2D_INFLIGHT), __ATOMIC_RELEASE);
                char* source = host_staging + static_cast<size_t>(request->slot_id) * kBlockBytes;
                char* destination = d_pages + static_cast<size_t>(request->slot_id) * kBlockBytes;
                check_cuda(cudaMemcpyAsync(destination, source, kBlockBytes, cudaMemcpyHostToDevice, 0),
                           "cudaMemcpyAsync(SSD staging to GPU page slot)");
                check_cuda(cudaEventCreateWithFlags(&copy_events[request->slot_id], cudaEventDisableTiming),
                           "cudaEventCreate");
                check_cuda(cudaEventRecord(copy_events[request->slot_id], 0), "cudaEventRecord");
                completed.push_back(user_data);
                result.completed_pages++;
            }
        }

        for (uint32_t i = 0; i < count; ++i) {
            check_cuda(cudaEventSynchronize(copy_events[i]), "H2D completion");
            __atomic_store_n(&host_ring[i].state, static_cast<uint32_t>(IoSlotState::GPU_READY), __ATOMIC_RELEASE);
        }
        checksum_pages_kernel<<<count, 256>>>(d_pages, count, d_checksums);
        check_cuda(cudaGetLastError(), "checksum_pages_kernel launch");
        check_cuda(cudaDeviceSynchronize(), "checksum_pages_kernel completion");

        std::vector<uint32_t> gpu_checksums(count);
        check_cuda(cudaMemcpy(gpu_checksums.data(), d_checksums, sizeof(uint32_t) * count, cudaMemcpyDeviceToHost),
                   "cudaMemcpy(checksums)");
        for (uint32_t i = 0; i < count; ++i) {
            const char* page = host_staging + static_cast<size_t>(i) * kBlockBytes;
            if (host_checksum(page) == gpu_checksums[i]) {
                result.verified_pages++;
                __atomic_store_n(&host_ring[i].state, static_cast<uint32_t>(IoSlotState::GPU_CONSUMED), __ATOMIC_RELEASE);
            } else {
                result.failed_pages++;
                __atomic_store_n(&host_ring[i].state, static_cast<uint32_t>(IoSlotState::IO_ERROR), __ATOMIC_RELEASE);
            }
        }
        const auto end = std::chrono::steady_clock::now();
        result.elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();
        cleanup();
        return result;
    } catch (...) {
        cleanup();
        throw;
    }
}

}  // namespace diskann::gpu_laann
