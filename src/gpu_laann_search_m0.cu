#include "gpu_laann_io_bridge.h"

#include "defaults.h"
#include "linux_async_file_reader.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace diskann::gpu_laann {
namespace {
constexpr uint32_t kPageBytes = static_cast<uint32_t>(defaults::SECTOR_LEN);
constexpr uint32_t kWarpSize = 32;
constexpr uint32_t kMaxChunks = 20, kMaxRetset = 512, kMaxTopk = 32, kMaxBeam = 128, kMaxNavL = 128;
struct IndexMeta { uint64_t points, dim, page_capacity, page_count, max_degree; };
struct Pivots { uint32_t dim, chunks; std::vector<float> centers, centroid; std::vector<uint32_t> offsets; };
struct NavGraphM1 { uint32_t nodes, degree, entry_id, samples_per_page, page_capacity; std::vector<uint32_t> neighbors; };
struct Candidate { uint32_t id; float distance; uint32_t expanded; };
struct SearchControl { uint32_t prev_rank_id, converged, beam_initialized, current_beam, first_skipped_id, look_ahead_mode, cursor; };

class SpscIndexQueue {
  public:
    explicit SpscIndexQueue(uint32_t capacity) : _slots(static_cast<size_t>(capacity) + 1) {}

    bool push(uint32_t value) {
        const size_t tail = _tail.load(std::memory_order_relaxed);
        const size_t next = (tail + 1) % _slots.size();
        if (next == _head.load(std::memory_order_acquire)) return false;
        _slots[tail] = value;
        _tail.store(next, std::memory_order_release);
        return true;
    }

    bool pop(uint32_t& value) {
        const size_t head = _head.load(std::memory_order_relaxed);
        if (head == _tail.load(std::memory_order_acquire)) return false;
        value = _slots[head];
        _head.store((head + 1) % _slots.size(), std::memory_order_release);
        return true;
    }

    bool empty() const {
        return _head.load(std::memory_order_acquire) ==
               _tail.load(std::memory_order_acquire);
    }

  private:
    std::vector<uint32_t> _slots;
    alignas(64) std::atomic<size_t> _head{0};
    alignas(64) std::atomic<size_t> _tail{0};
};

void check(cudaError_t status, const char* label) { if (status != cudaSuccess) throw std::runtime_error(std::string(label)+": "+cudaGetErrorString(status)); }
template <typename T> std::vector<T> read(std::ifstream& f,size_t n,const char* what){std::vector<T> out(n);f.read(reinterpret_cast<char*>(out.data()),static_cast<std::streamsize>(n*sizeof(T)));if(!f)throw std::runtime_error(std::string("truncated ")+what);return out;}
IndexMeta meta(const std::string& path){std::ifstream f(path,std::ios::binary);if(!f)throw std::runtime_error("cannot open index");uint32_t r=0,c=0;uint64_t v[8]{};f.read(reinterpret_cast<char*>(&r),4);f.read(reinterpret_cast<char*>(&c),4);f.read(reinterpret_cast<char*>(v),sizeof(v));if(!f||r!=8||c!=1||!v[1]||!v[4])throw std::runtime_error("invalid index metadata");return {v[0],v[1],v[4],v[5],v[6]};}
Pivots pivots(const std::string& path){if(std::filesystem::exists(path+"_rotation_matrix.bin"))throw std::runtime_error("M0 does not support OPQ rotation");std::ifstream f(path,std::ios::binary);if(!f)throw std::runtime_error("cannot open pivots");uint32_t r=0,c=0;uint64_t o[4]{};f.read(reinterpret_cast<char*>(&r),4);f.read(reinterpret_cast<char*>(&c),4);f.read(reinterpret_cast<char*>(o),sizeof(o));if(!f||r!=4||c!=1)throw std::runtime_error("invalid pivots");f.seekg(static_cast<std::streamoff>(o[0]));f.read(reinterpret_cast<char*>(&r),4);f.read(reinterpret_cast<char*>(&c),4);if(!f||r!=256||!c)throw std::runtime_error("invalid centers");Pivots p{};p.dim=c;p.centers=read<float>(f,static_cast<size_t>(r)*c,"centers");f.clear();f.seekg(static_cast<std::streamoff>(o[1]));f.read(reinterpret_cast<char*>(&r),4);f.read(reinterpret_cast<char*>(&c),4);if(!f||r!=p.dim||c!=1)throw std::runtime_error("invalid centroid");p.centroid=read<float>(f,p.dim,"centroid");f.clear();f.seekg(static_cast<std::streamoff>(o[2]));f.read(reinterpret_cast<char*>(&r),4);f.read(reinterpret_cast<char*>(&c),4);if(!f||r<2||c!=1)throw std::runtime_error("invalid offsets");p.offsets=read<uint32_t>(f,r,"offsets");p.chunks=r-1;if(p.offsets.front()!=0||p.offsets.back()!=p.dim)throw std::runtime_error("bad offsets");return p;}
std::vector<uint8_t> query(const std::string& path,uint32_t id,uint32_t dim){std::ifstream f(path,std::ios::binary);if(!f)throw std::runtime_error("cannot open query");uint32_t n=0,d=0;f.read(reinterpret_cast<char*>(&n),4);f.read(reinterpret_cast<char*>(&d),4);if(!f||d!=dim||id>=n)throw std::runtime_error("invalid query");f.seekg(static_cast<std::streamoff>(8ULL+static_cast<uint64_t>(id)*dim));return read<uint8_t>(f,dim,"query");}
std::vector<uint8_t> codes(const std::string& path,uint32_t chunks,uint32_t& points){std::ifstream f(path,std::ios::binary);if(!f)throw std::runtime_error("cannot open PQ codes");uint32_t c=0;f.read(reinterpret_cast<char*>(&points),4);f.read(reinterpret_cast<char*>(&c),4);if(!f||c!=chunks)throw std::runtime_error("invalid PQ codes");return read<uint8_t>(f,static_cast<size_t>(points)*chunks,"PQ codes");}
std::vector<uint8_t> queries(const std::string& path,uint32_t begin,uint32_t count,uint32_t dim){std::ifstream f(path,std::ios::binary);if(!f)throw std::runtime_error("cannot open query");uint32_t n=0,d=0;f.read(reinterpret_cast<char*>(&n),4);f.read(reinterpret_cast<char*>(&d),4);if(!f||d!=dim||begin>n||count>n-begin)throw std::runtime_error("invalid query range");f.seekg(static_cast<std::streamoff>(8ULL+static_cast<uint64_t>(begin)*dim));return read<uint8_t>(f,static_cast<size_t>(count)*dim,"queries");}
NavGraphM1 nav_graph(const std::string& path,uint32_t expected_pages){std::ifstream f(path,std::ios::binary);if(!f)throw std::runtime_error("cannot open nav graph");uint64_t v[5]{};f.read(reinterpret_cast<char*>(v),sizeof(v));if(!f||v[0]>UINT32_MAX||v[1]>UINT32_MAX||v[2]>UINT32_MAX||v[3]>UINT32_MAX||v[4]>UINT32_MAX)throw std::runtime_error("invalid nav metadata");const uint64_t edge_bytes=v[0]*v[1]*sizeof(uint32_t);f.seekg(0,std::ios::end);const uint64_t bytes=static_cast<uint64_t>(f.tellg());const uint64_t legacy=sizeof(v)+edge_bytes,extended=legacy+sizeof(uint64_t);if(bytes!=legacy&&bytes!=extended)throw std::runtime_error("nav graph size mismatch");f.clear();f.seekg(bytes==extended?static_cast<std::streamoff>(sizeof(v)+sizeof(uint64_t)):static_cast<std::streamoff>(sizeof(v)),std::ios::beg);NavGraphM1 g{static_cast<uint32_t>(v[0]),static_cast<uint32_t>(v[1]),static_cast<uint32_t>(v[2]),static_cast<uint32_t>(v[3]),static_cast<uint32_t>(v[4]),{}};if(g.samples_per_page!=1||g.page_capacity==0||g.nodes!=expected_pages)throw std::runtime_error("M1 requires one nav sample per page");g.neighbors=read<uint32_t>(f,static_cast<size_t>(g.nodes)*g.degree,"nav edges");return g;}
__device__ bool before(const Candidate& a, const Candidate& b) {
    return a.distance < b.distance || (a.distance == b.distance && a.id < b.id);
}

__device__ void insert(Candidate* queue, uint32_t& size, uint32_t& cursor, uint32_t capacity,
                       uint32_t id, float distance) {
    Candidate candidate{id, distance, 0};
    if (size == capacity && queue[size - 1].distance < distance) return;
    uint32_t lo = 0, hi = size;
    while (lo < hi) {
        const uint32_t mid = (lo + hi) >> 1;
        if (before(candidate, queue[mid])) hi = mid;
        else if (queue[mid].id == id) return;
        else lo = mid + 1;
    }
    if (lo < capacity) {
        // CPU NeighborPriorityQueue owns capacity + 1 entries and uses the
        // extra entry as a temporary sink when a full queue is shifted. GPU
        // query-major queues are packed without that sentinel, so shift only
        // the retained prefix. The first `capacity` entries are identical.
        const uint32_t shift_end = size < capacity ? size : capacity - 1;
        for (uint32_t i = shift_end; i > lo; --i) queue[i] = queue[i - 1];
        queue[lo] = candidate;
        if (size < capacity) ++size;
        if (lo < cursor) cursor = lo;
    }
}

__device__ void insert_without_cursor(Candidate* queue, uint32_t& size, uint32_t capacity,
                                      uint32_t id, float distance) {
    uint32_t unused_cursor = size;
    insert(queue, size, unused_cursor, capacity, id, distance);
}

__device__ float score(uint32_t id, const uint8_t* code, uint32_t chunks, const float* lookup) {
    float distance = 0;
    for (uint32_t chunk = 0; chunk < chunks; ++chunk)
        distance += lookup[chunk * 256 + code[static_cast<size_t>(id) * chunks + chunk]];
    return distance;
}

__device__ void rerank_page(const char* vectors, uint32_t page, uint32_t vector_count,
                            uint32_t page_capacity, uint32_t dim, const uint8_t* query,
                            Candidate* full, uint32_t& full_size, uint32_t topk,
                            uint32_t* reranked) {
    for (uint32_t vector = 0; vector < vector_count; ++vector) {
        float distance = 0;
        const uint8_t* values = reinterpret_cast<const uint8_t*>(vectors) +
                                static_cast<size_t>(vector) * dim;
        for (uint32_t d = 0; d < dim; ++d) {
            const float delta = static_cast<float>(query[d]) - static_cast<float>(values[d]);
            distance += delta * delta;
        }
        insert_without_cursor(full, full_size, topk, page * page_capacity + vector, distance);
        ++*reranked;
    }
}

__global__ void seed_kernel(const uint32_t* nav_ids, uint32_t nav_count, const uint8_t* query,
                            const float* centroid, const float* centers, const uint32_t* offsets,
                            const uint8_t* code, uint32_t dim, uint32_t chunks, uint32_t page_capacity,
                            uint32_t page_count, uint32_t point_count, uint8_t* seeded,
                            Candidate* retset, uint32_t* retset_size, uint32_t capacity,
                            uint32_t stable_rank, SearchControl* control) {
    if (blockIdx.x || threadIdx.x) return;
    float lookup[kMaxChunks * 256]{};
    for (uint32_t chunk = 0; chunk < chunks; ++chunk)
        for (uint32_t value = 0; value < 256; ++value)
            for (uint32_t d = offsets[chunk]; d < offsets[chunk + 1]; ++d) {
                const float delta = centers[value * dim + d] -
                                    (static_cast<float>(query[d]) - centroid[d]);
                lookup[chunk * 256 + value] += delta * delta;
            }

    uint32_t size = 0, cursor = 0, before_last = UINT32_MAX;
    for (uint32_t i = 0; i < nav_count; ++i) {
        const uint32_t page = nav_ids[i] / page_capacity;
        if (page >= page_count || seeded[page]) continue;
        before_last = size >= stable_rank ? retset[stable_rank - 1].id : UINT32_MAX;
        seeded[page] = 1;
        const uint32_t first = page * page_capacity;
        const uint32_t vectors = min(page_capacity, point_count - first);
        for (uint32_t j = 0; j < vectors; ++j)
            insert(retset, size, cursor, capacity, first + j,
                   score(first + j, code, chunks, lookup));
    }
    *retset_size = size;
    control->prev_rank_id = before_last;
    control->converged = before_last != UINT32_MAX && size >= stable_rank &&
                         retset[stable_rank - 1].id == before_last;
    control->beam_initialized = 0;
    control->current_beam = 0;
    control->first_skipped_id = UINT32_MAX;
    control->look_ahead_mode = 0;
    control->cursor = cursor;
}

__global__ void select_kernel(Candidate* retset, uint32_t* retset_size, uint8_t* visited,
                              uint32_t page_capacity, uint32_t l_search, uint32_t base_beam,
                              float spike, float decay, uint32_t cache_pages,
                              uint32_t persistence_window, uint32_t query_id, GpuIoRequest* ring,
                              uint32_t* selected, uint32_t* cold_selected,
                              SearchControl* control) {
    if (blockIdx.x || threadIdx.x) return;
    const uint32_t size = *retset_size;
    uint32_t cursor = control->cursor;
    if (cursor >= l_search || cursor >= size) {
        *selected = 0;
        *cold_selected = 0;
        return;
    }

    uint32_t beam = base_beam;
    bool look_ahead = false;
    if (control->converged) {
        if (control->beam_initialized) {
            const uint32_t decayed = static_cast<uint32_t>(control->current_beam * decay);
            beam = decayed > base_beam ? decayed : base_beam;
        } else {
            const uint32_t spiked = static_cast<uint32_t>(l_search * spike);
            beam = spiked < l_search ? spiked : l_search;
        }
        control->beam_initialized = 1;
        control->current_beam = beam;
    } else if (cache_pages) {
        if (control->first_skipped_id != UINT32_MAX && persistence_window) {
            bool found = false;
            uint32_t scanned = 0;
            for (uint32_t i = cursor; i < size && scanned < persistence_window; ++i) {
                if (retset[i].expanded || visited[retset[i].id / page_capacity]) continue;
                ++scanned;
                if (retset[i].id == control->first_skipped_id) {
                    found = true;
                    break;
                }
            }
            look_ahead = !found;
        } else {
            look_ahead = true;
        }
    }
    control->look_ahead_mode = look_ahead ? 1 : 0;

    uint32_t picked = 0, cold = 0, new_first_skipped = UINT32_MAX;
    const uint32_t limit = look_ahead ? size : min(size, l_search);
    for (uint32_t i = cursor; i < limit && picked < beam; ++i) {
        if (retset[i].expanded) continue;
        const uint32_t page = retset[i].id / page_capacity;
        if (visited[page]) {
            retset[i].expanded = 1;
            continue;
        }
        if (look_ahead && page >= cache_pages) {
            if (new_first_skipped == UINT32_MAX) new_first_skipped = retset[i].id;
            continue;
        }
        retset[i].expanded = 1;
        visited[page] = 1;
        GpuIoRequest& request = ring[picked];
        request.query_id = query_id;
        request.page_id = page;
        request.generation = 1;
        if (page < cache_pages) {
            request.slot_id = 0;
            request.file_offset = 0;
            request.io_result = -1;
            __threadfence_system();
            request.state = static_cast<uint32_t>(IoSlotState::GPU_READY);
        } else {
            request.slot_id = cold;
            request.file_offset = (static_cast<uint64_t>(page) + 1) * kPageBytes;
            request.io_result = 0;
            __threadfence_system();
            request.state = static_cast<uint32_t>(IoSlotState::GPU_REQUESTED);
            ++cold;
        }
        ++picked;
    }

    if (look_ahead) {
        control->first_skipped_id = new_first_skipped;
    } else if (cache_pages && !control->converged) {
        for (uint32_t i = cursor; i < size; ++i) {
            if (retset[i].expanded || visited[retset[i].id / page_capacity]) continue;
            if (retset[i].id / page_capacity >= cache_pages) {
                new_first_skipped = retset[i].id;
                break;
            }
        }
        control->first_skipped_id = new_first_skipped;
    }
    while (cursor < size && retset[cursor].expanded) ++cursor;
    control->cursor = cursor;
    *selected = picked;
    *cold_selected = cold;
}

__global__ void integrate_kernel(const char* pages, const char* cache, GpuIoRequest* ring,
                                 uint32_t count, const uint8_t* query, const float* centroid,
                                 const float* centers, const uint32_t* offsets, const uint8_t* code,
                                 const uint8_t* visited, uint32_t dim, uint32_t chunks,
                                 uint32_t page_capacity, uint32_t page_count,
                                 uint32_t last_page_count, uint32_t max_degree,
                                 Candidate* retset, uint32_t* retset_size, uint32_t retset_capacity,
                                 Candidate* full, uint32_t* full_size, uint32_t topk,
                                 uint32_t* reranked, uint32_t process_vectors,
                                 uint32_t process_neighbors, uint32_t stable_rank,
                                 uint32_t update_convergence, SearchControl* control) {
    if (blockIdx.x || threadIdx.x) return;
    float lookup[kMaxChunks * 256]{};
    for (uint32_t chunk = 0; chunk < chunks; ++chunk)
        for (uint32_t value = 0; value < 256; ++value)
            for (uint32_t d = offsets[chunk]; d < offsets[chunk + 1]; ++d) {
                const float delta = centers[value * dim + d] -
                                    (static_cast<float>(query[d]) - centroid[d]);
                lookup[chunk * 256 + value] += delta * delta;
            }

    uint32_t ret_size = *retset_size, result_size = *full_size, cursor = control->cursor;
    for (uint32_t slot = 0; slot < count; ++slot) {
        if (ring[slot].state != static_cast<uint32_t>(IoSlotState::GPU_READY)) continue;
        const uint32_t page = ring[slot].page_id;
        const uint32_t vectors = page + 1 == page_count ? last_page_count : page_capacity;
        const char* data = ring[slot].io_result == -1
                               ? cache + static_cast<size_t>(page) * kPageBytes
                               : pages + static_cast<size_t>(ring[slot].slot_id) * kPageBytes;
        if (process_vectors)
            rerank_page(data, page, vectors, page_capacity, dim, query,
                        full, result_size, topk, reranked);
        const uint32_t* header = reinterpret_cast<const uint32_t*>(
            data + static_cast<size_t>(page_capacity) * dim);
        const uint32_t degree = *header;
        const uint32_t* ids = header + 1;
        if (process_neighbors)
            for (uint32_t i = 0; i < degree && i < max_degree; ++i) {
                const uint32_t id = ids[i];
                if (visited[id / page_capacity]) continue;
                insert(retset, ret_size, cursor, retset_capacity, id,
                       score(id, code, chunks, lookup));
            }
        ring[slot].state = static_cast<uint32_t>(IoSlotState::GPU_CONSUMED);
    }
    *retset_size = ret_size;
    *full_size = result_size;
    control->cursor = cursor;
    if (update_convergence && !control->converged && ret_size >= stable_rank) {
        const uint32_t current = retset[stable_rank - 1].id;
        if (control->prev_rank_id != UINT32_MAX && current == control->prev_rank_id)
            control->converged = 1;
        else
            control->prev_rank_id = current;
    }
}

__global__ void integrate_extra_cached_kernel(
    const char* cache, const uint8_t* query, const float* centroid, const float* centers,
    const uint32_t* offsets, const uint8_t* code, uint8_t* visited, uint32_t dim,
    uint32_t chunks, uint32_t page_capacity, uint32_t page_count, uint32_t last_page_count,
    uint32_t cache_pages, uint32_t max_degree, Candidate* retset, uint32_t* retset_size,
    uint32_t retset_capacity, Candidate* full, uint32_t* full_size, uint32_t topk,
    uint32_t* reranked, volatile const uint32_t* io_inflight, uint32_t* extra_pages,
    uint32_t* extra_count, SearchControl* control) {
    if (blockIdx.x || threadIdx.x) return;
    float lookup[kMaxChunks * 256]{};
    for (uint32_t chunk = 0; chunk < chunks; ++chunk)
        for (uint32_t value = 0; value < 256; ++value)
            for (uint32_t d = offsets[chunk]; d < offsets[chunk + 1]; ++d) {
                const float delta = centers[value * dim + d] -
                                    (static_cast<float>(query[d]) - centroid[d]);
                lookup[chunk * 256 + value] += delta * delta;
            }

    uint32_t ret_size = *retset_size, result_size = *full_size;
    uint32_t cursor = control->cursor, processed = 0;
    const uint32_t scan_size = ret_size;
    for (uint32_t position = cursor; position < scan_size; ++position) {
        if (*io_inflight == 0) break;
        if (retset[position].expanded) continue;
        const uint32_t page = retset[position].id / page_capacity;
        if (visited[page]) {
            retset[position].expanded = 1;
            continue;
        }
        if (page >= cache_pages) continue;
        retset[position].expanded = 1;
        visited[page] = 1;
        extra_pages[processed++] = page;
        const char* data = cache + static_cast<size_t>(page) * kPageBytes;
        const uint32_t vectors = page + 1 == page_count ? last_page_count : page_capacity;
        rerank_page(data, page, vectors, page_capacity, dim, query,
                    full, result_size, topk, reranked);
        const uint32_t* header = reinterpret_cast<const uint32_t*>(
            data + static_cast<size_t>(page_capacity) * dim);
        const uint32_t degree = *header;
        const uint32_t* ids = header + 1;
        for (uint32_t i = 0; i < degree && i < max_degree; ++i) {
            const uint32_t id = ids[i];
            if (visited[id / page_capacity]) continue;
            insert(retset, ret_size, cursor, retset_capacity, id,
                   score(id, code, chunks, lookup));
        }
        if ((processed & 1U) == 0 && *io_inflight == 0) break;
    }
    while (cursor < ret_size && retset[cursor].expanded) ++cursor;
    *retset_size = ret_size;
    *full_size = result_size;
    *extra_count = processed;
    control->cursor = cursor;
}

__global__ void defer_pages_kernel(const char* pages, const char* cache, GpuIoRequest* ring,
                                   uint32_t count, uint32_t page_capacity, uint32_t dim,
                                   char* deferred_cold_vectors, uint32_t* deferred_cold_pages,
                                   uint32_t* deferred_cold_count, uint32_t* deferred_cached_pages,
                                   uint32_t* deferred_cached_count, uint32_t defer_cold,
                                   uint32_t defer_cached, uint32_t deferred_capacity,
                                   uint32_t* deferred_overflow) {
    if (blockIdx.x || threadIdx.x) return;
    const size_t vector_bytes = static_cast<size_t>(page_capacity) * dim;
    uint32_t cold_count = *deferred_cold_count;
    uint32_t cached_count = *deferred_cached_count;
    for (uint32_t slot = 0; slot < count; ++slot) {
        const uint32_t page = ring[slot].page_id;
        if (ring[slot].io_result == -1) {
            if (!defer_cached) continue;
            if (cached_count >= deferred_capacity) {
                *deferred_overflow = 1;
                continue;
            }
            deferred_cached_pages[cached_count++] = page;
        } else {
            if (!defer_cold) continue;
            if (cold_count >= deferred_capacity) {
                *deferred_overflow = 1;
                continue;
            }
            const char* source = pages + static_cast<size_t>(ring[slot].slot_id) * kPageBytes;
            char* target = deferred_cold_vectors + static_cast<size_t>(cold_count) * vector_bytes;
            for (size_t byte = 0; byte < vector_bytes; ++byte) target[byte] = source[byte];
            deferred_cold_pages[cold_count++] = page;
        }
    }
    *deferred_cold_count = cold_count;
    *deferred_cached_count = cached_count;
}

__global__ void process_deferred_kernel(
    char* deferred_cold_vectors, uint32_t* deferred_cold_pages,
    uint32_t* deferred_cold_count, const char* cache, uint32_t* deferred_cached_pages,
    uint32_t* deferred_cached_count, uint32_t page_capacity, uint32_t page_count,
    uint32_t last_page_count, uint32_t dim, const uint8_t* query, Candidate* full,
    uint32_t* full_size, uint32_t topk, uint32_t* reranked,
    volatile const uint32_t* io_inflight, uint32_t drain_all) {
    if (blockIdx.x || threadIdx.x) return;
    const size_t vector_bytes = static_cast<size_t>(page_capacity) * dim;
    uint32_t result_size = *full_size;
    uint32_t cold_count = *deferred_cold_count;
    uint32_t cold_processed = 0;
    while (cold_processed < cold_count) {
        if (!drain_all && *io_inflight == 0) break;
        const uint32_t page = deferred_cold_pages[cold_processed];
        const uint32_t vectors = page + 1 == page_count ? last_page_count : page_capacity;
        const char* data = deferred_cold_vectors + static_cast<size_t>(cold_processed) * vector_bytes;
        rerank_page(data, page, vectors, page_capacity, dim, query,
                    full, result_size, topk, reranked);
        ++cold_processed;
        if (!drain_all && cold_processed % 10 == 0 && *io_inflight == 0) break;
    }
    const uint32_t cold_remaining = cold_count - cold_processed;
    for (uint32_t i = 0; i < cold_remaining; ++i) {
        deferred_cold_pages[i] = deferred_cold_pages[cold_processed + i];
        const char* source = deferred_cold_vectors + static_cast<size_t>(cold_processed + i) * vector_bytes;
        char* target = deferred_cold_vectors + static_cast<size_t>(i) * vector_bytes;
        for (size_t byte = 0; byte < vector_bytes; ++byte) target[byte] = source[byte];
    }
    *deferred_cold_count = cold_remaining;

    uint32_t cached_count = *deferred_cached_count;
    uint32_t cached_processed = 0;
    while (cached_processed < cached_count) {
        if (!drain_all && *io_inflight == 0) break;
        const uint32_t page = deferred_cached_pages[cached_processed];
        const uint32_t vectors = page + 1 == page_count ? last_page_count : page_capacity;
        const char* data = cache + static_cast<size_t>(page) * kPageBytes;
        rerank_page(data, page, vectors, page_capacity, dim, query,
                    full, result_size, topk, reranked);
        ++cached_processed;
        if (!drain_all && cached_processed % 10 == 0 && *io_inflight == 0) break;
    }
    const uint32_t cached_remaining = cached_count - cached_processed;
    for (uint32_t i = 0; i < cached_remaining; ++i)
        deferred_cached_pages[i] = deferred_cached_pages[cached_processed + i];
    *deferred_cached_count = cached_remaining;
    *full_size = result_size;
}

__device__ bool sparse_contains(const uint32_t* pages, uint32_t count, uint32_t page) {
    for (uint32_t i = 0; i < count; ++i)
        if (pages[i] == page) return true;
    return false;
}

__device__ bool sparse_add(uint32_t* pages, uint32_t& count, uint32_t capacity, uint32_t page) {
    if (sparse_contains(pages, count, page)) return true;
    if (count == capacity) return false;
    pages[count++] = page;
    return true;
}

__device__ bool any_cold_pending(GpuIoRequest* ring, uint32_t selected) {
    for (uint32_t i = 0; i < selected; ++i) {
        if (ring[i].io_result == -1) continue;
        const volatile uint32_t* state = &ring[i].state;
        if (*state != static_cast<uint32_t>(IoSlotState::GPU_READY) &&
            *state != static_cast<uint32_t>(IoSlotState::IO_ERROR)) return true;
    }
    return false;
}

__device__ void notify_cpu_request(
    uint32_t ring_index, uint32_t request_count, GpuRequestQueueEntry* queue,
    GpuRequestQueueControl* control, uint32_t capacity) {
    const unsigned long long ticket = atomicAdd_system(&control->tail, 1ULL);
    GpuRequestQueueEntry* entry = &queue[ticket % capacity];
    while (atomicAdd_system(&entry->ready, 0U) != 0U) { }
    entry->ring_index = ring_index;
    entry->request_count = request_count;
    __threadfence_system();
    atomicExch_system(&entry->ready, 1U);
}

__device__ void process_page_m1(
    const char* data, uint32_t page, uint32_t page_capacity, uint32_t page_count,
    uint32_t last_page_count, uint32_t dim, uint32_t max_degree, const uint8_t* query,
    const uint8_t* codes, uint32_t chunks, const float* lookup, uint32_t* visited_pages,
    uint32_t visited_count, Candidate* retset, uint32_t& retset_size, uint32_t& cursor,
    uint32_t retset_capacity, Candidate* full, uint32_t& full_size, uint32_t topk,
    uint32_t& reranked, bool process_vectors) {
    const uint32_t vectors = page + 1 == page_count ? last_page_count : page_capacity;
    if (process_vectors)
        rerank_page(data, page, vectors, page_capacity, dim, query,
                    full, full_size, topk, &reranked);
    const uint32_t* header = reinterpret_cast<const uint32_t*>(
        data + static_cast<size_t>(page_capacity) * dim);
    const uint32_t degree = *header;
    const uint32_t* ids = header + 1;
    for (uint32_t i = 0; i < degree && i < max_degree; ++i) {
        const uint32_t id = ids[i];
        if (sparse_contains(visited_pages, visited_count, id / page_capacity)) continue;
        insert(retset, retset_size, cursor, retset_capacity, id,
               score(id, codes, chunks, lookup));
    }
}

__device__ void process_deferred_m1(
    char* cold_vectors, uint32_t* cold_pages, uint32_t& cold_count,
    const char* cache, uint32_t* cached_pages, uint32_t& cached_count,
    uint32_t page_capacity, uint32_t page_count, uint32_t last_page_count,
    uint32_t dim, const uint8_t* query, Candidate* full, uint32_t& full_size,
    uint32_t topk, uint32_t& reranked, GpuIoRequest* ring,
    uint32_t selected, bool drain_all) {
    const size_t vector_bytes = static_cast<size_t>(page_capacity) * dim;
    uint32_t cold_processed = 0;
    while (cold_processed < cold_count) {
        if (!drain_all && !any_cold_pending(ring, selected)) break;
        const uint32_t page = cold_pages[cold_processed];
        const uint32_t vectors = page + 1 == page_count ? last_page_count : page_capacity;
        rerank_page(cold_vectors + static_cast<size_t>(cold_processed) * vector_bytes,
                    page, vectors, page_capacity, dim, query,
                    full, full_size, topk, &reranked);
        ++cold_processed;
        if (!drain_all && cold_processed % 10 == 0 &&
            !any_cold_pending(ring, selected)) break;
    }
    const uint32_t cold_remaining = cold_count - cold_processed;
    for (uint32_t i = 0; i < cold_remaining; ++i) {
        cold_pages[i] = cold_pages[cold_processed + i];
        const char* source = cold_vectors +
                             static_cast<size_t>(cold_processed + i) * vector_bytes;
        char* target = cold_vectors + static_cast<size_t>(i) * vector_bytes;
        for (size_t byte = 0; byte < vector_bytes; ++byte) target[byte] = source[byte];
    }
    cold_count = cold_remaining;

    uint32_t cached_processed = 0;
    while (cached_processed < cached_count) {
        if (!drain_all && !any_cold_pending(ring, selected)) break;
        const uint32_t page = cached_pages[cached_processed];
        const uint32_t vectors = page + 1 == page_count ? last_page_count : page_capacity;
        rerank_page(cache + static_cast<size_t>(page) * kPageBytes,
                    page, vectors, page_capacity, dim, query,
                    full, full_size, topk, &reranked);
        ++cached_processed;
        if (!drain_all && cached_processed % 10 == 0 &&
            !any_cold_pending(ring, selected)) break;
    }
    const uint32_t cached_remaining = cached_count - cached_processed;
    for (uint32_t i = 0; i < cached_remaining; ++i)
        cached_pages[i] = cached_pages[cached_processed + i];
    cached_count = cached_remaining;
}

struct WarpSearchState {
    uint32_t nav_size;
    uint32_t nav_cursor;
    uint32_t retset_size;
    uint32_t cursor;
    uint32_t before_last;
    uint32_t converged;
    uint32_t beam_initialized;
    uint32_t current_beam;
    uint32_t first_skipped_id;
    uint32_t visited_count;
    uint32_t full_size;
    uint32_t reranked;
    uint32_t deferred_cold_count;
    uint32_t deferred_cached_count;
    uint32_t selected;
    uint32_t cold;
    uint32_t beam;
    uint32_t look_ahead;
    uint32_t work;
    uint32_t work_page;
    uint32_t work_slot;
    uint32_t scan_position;
    uint32_t processed;
    uint32_t seed_count;
    uint32_t error;
};

__device__ float warp_score_one(uint32_t id, const uint8_t* codes, uint32_t chunks,
                                const float* lookup, float* scratch_distances) {
    const uint32_t lane = threadIdx.x;
    scratch_distances[lane] = lane < chunks
        ? lookup[lane * 256 + codes[static_cast<size_t>(id) * chunks + lane]]
        : 0.0f;
    __syncwarp();
    if (lane == 0) {
        float distance = 0.0f;
        for (uint32_t chunk = 0; chunk < chunks; ++chunk)
            distance += scratch_distances[chunk];
        scratch_distances[0] = distance;
    }
    __syncwarp();
    return scratch_distances[0];
}

__device__ void warp_insert_id_batch(
    const uint32_t* ids, uint32_t count, const uint8_t* codes, uint32_t chunks,
    const float* lookup, const uint32_t* visited_pages, uint32_t visited_count,
    uint32_t page_capacity, Candidate* queue, uint32_t& queue_size,
    uint32_t& cursor, uint32_t capacity, uint32_t* scratch_ids,
    float* scratch_distances, uint32_t* scratch_valid) {
    const uint32_t lane = threadIdx.x;
    for (uint32_t base = 0; base < count; base += kWarpSize) {
        const uint32_t index = base + lane;
        uint32_t valid = index < count;
        uint32_t id = valid ? ids[index] : 0;
        if (valid && visited_pages != nullptr &&
            sparse_contains(visited_pages, visited_count, id / page_capacity))
            valid = 0;
        float distance = 0.0f;
        if (valid) distance = score(id, codes, chunks, lookup);
        scratch_ids[lane] = id;
        scratch_distances[lane] = distance;
        scratch_valid[lane] = valid;
        __syncwarp();
        if (lane == 0) {
            const uint32_t batch = min(kWarpSize, count - base);
            for (uint32_t i = 0; i < batch; ++i)
                if (scratch_valid[i])
                    insert(queue, queue_size, cursor, capacity,
                           scratch_ids[i], scratch_distances[i]);
        }
        __syncwarp();
    }
}

__device__ void warp_insert_page_vectors(
    uint32_t first, uint32_t count, const uint8_t* codes, uint32_t chunks,
    const float* lookup, Candidate* queue, uint32_t& queue_size,
    uint32_t& cursor, uint32_t capacity, uint32_t* scratch_ids,
    float* scratch_distances, uint32_t* scratch_valid) {
    const uint32_t lane = threadIdx.x;
    for (uint32_t base = 0; base < count; base += kWarpSize) {
        const uint32_t vector = base + lane;
        const uint32_t valid = vector < count;
        const uint32_t id = valid ? first + vector : 0;
        scratch_ids[lane] = id;
        scratch_distances[lane] = valid ? score(id, codes, chunks, lookup) : 0.0f;
        scratch_valid[lane] = valid;
        __syncwarp();
        if (lane == 0) {
            const uint32_t batch = min(kWarpSize, count - base);
            for (uint32_t i = 0; i < batch; ++i)
                insert(queue, queue_size, cursor, capacity,
                       scratch_ids[i], scratch_distances[i]);
        }
        __syncwarp();
    }
}

__device__ void warp_rerank_page(
    const char* vectors, uint32_t page, uint32_t vector_count,
    uint32_t page_capacity, uint32_t dim, const uint8_t* query,
    Candidate* full, uint32_t& full_size, uint32_t topk,
    uint32_t& reranked, float* scratch_distances) {
    const uint32_t lane = threadIdx.x;
    for (uint32_t vector = 0; vector < vector_count; ++vector) {
        const uint8_t* values = reinterpret_cast<const uint8_t*>(vectors) +
                                static_cast<size_t>(vector) * dim;
        float partial = 0.0f;
        for (uint32_t d = lane; d < dim; d += kWarpSize) {
            const float delta = static_cast<float>(query[d]) -
                                static_cast<float>(values[d]);
            partial += delta * delta;
        }
        scratch_distances[lane] = partial;
        __syncwarp();
        if (lane == 0) {
            float distance = 0.0f;
            for (uint32_t i = 0; i < kWarpSize; ++i)
                distance += scratch_distances[i];
            insert_without_cursor(full, full_size, topk,
                                  page * page_capacity + vector, distance);
            ++reranked;
        }
        __syncwarp();
    }
}

__device__ void warp_process_page_m1(
    const char* data, uint32_t page, uint32_t page_capacity, uint32_t page_count,
    uint32_t last_page_count, uint32_t dim, uint32_t max_degree,
    const uint8_t* query, const uint8_t* codes, uint32_t chunks,
    const float* lookup, uint32_t* visited_pages, uint32_t visited_count,
    Candidate* retset, uint32_t& retset_size, uint32_t& cursor,
    uint32_t retset_capacity, Candidate* full, uint32_t& full_size,
    uint32_t topk, uint32_t& reranked, bool process_vectors,
    uint32_t* scratch_ids, float* scratch_distances, uint32_t* scratch_valid) {
    const uint32_t vectors = page + 1 == page_count ? last_page_count : page_capacity;
    if (process_vectors)
        warp_rerank_page(data, page, vectors, page_capacity, dim, query,
                         full, full_size, topk, reranked, scratch_distances);
    const uint32_t* header = reinterpret_cast<const uint32_t*>(
        data + static_cast<size_t>(page_capacity) * dim);
    const uint32_t degree = min(*header, max_degree);
    warp_insert_id_batch(header + 1, degree, codes, chunks, lookup,
                         visited_pages, visited_count, page_capacity,
                         retset, retset_size, cursor, retset_capacity,
                         scratch_ids, scratch_distances, scratch_valid);
}

__device__ void warp_process_deferred_m1(
    char* cold_vectors, uint32_t* cold_pages, uint32_t& cold_count,
    const char* cache, uint32_t* cached_pages, uint32_t& cached_count,
    uint32_t page_capacity, uint32_t page_count, uint32_t last_page_count,
    uint32_t dim, const uint8_t* query, Candidate* full, uint32_t& full_size,
    uint32_t topk, uint32_t& reranked, GpuIoRequest* ring,
    uint32_t selected, bool drain_all, WarpSearchState* state,
    float* scratch_distances) {
    const uint32_t lane = threadIdx.x;
    const size_t vector_bytes = static_cast<size_t>(page_capacity) * dim;

    if (lane == 0) state->processed = 0;
    __syncwarp();
    while (true) {
        if (lane == 0) {
            state->work = state->processed < cold_count &&
                          (drain_all || any_cold_pending(ring, selected));
            if (state->work) state->work_page = cold_pages[state->processed];
        }
        __syncwarp();
        if (!state->work) break;
        const uint32_t page = state->work_page;
        const uint32_t vectors = page + 1 == page_count ? last_page_count : page_capacity;
        warp_rerank_page(cold_vectors + static_cast<size_t>(state->processed) * vector_bytes,
                         page, vectors, page_capacity, dim, query,
                         full, full_size, topk, reranked, scratch_distances);
        if (lane == 0) ++state->processed;
        __syncwarp();
    }
    const uint32_t cold_processed = state->processed;
    const uint32_t cold_remaining = cold_count - cold_processed;
    for (uint32_t i = 0; i < cold_remaining; ++i) {
        if (lane == 0) cold_pages[i] = cold_pages[cold_processed + i];
        const char* source = cold_vectors +
                             static_cast<size_t>(cold_processed + i) * vector_bytes;
        char* target = cold_vectors + static_cast<size_t>(i) * vector_bytes;
        for (size_t byte = lane; byte < vector_bytes; byte += kWarpSize)
            target[byte] = source[byte];
        __syncwarp();
    }
    if (lane == 0) {
        cold_count = cold_remaining;
        state->processed = 0;
    }
    __syncwarp();

    while (true) {
        if (lane == 0) {
            state->work = state->processed < cached_count &&
                          (drain_all || any_cold_pending(ring, selected));
            if (state->work) state->work_page = cached_pages[state->processed];
        }
        __syncwarp();
        if (!state->work) break;
        const uint32_t page = state->work_page;
        const uint32_t vectors = page + 1 == page_count ? last_page_count : page_capacity;
        warp_rerank_page(cache + static_cast<size_t>(page) * kPageBytes,
                         page, vectors, page_capacity, dim, query,
                         full, full_size, topk, reranked, scratch_distances);
        if (lane == 0) ++state->processed;
        __syncwarp();
    }
    const uint32_t cached_processed = state->processed;
    const uint32_t cached_remaining = cached_count - cached_processed;
    for (uint32_t i = lane; i < cached_remaining; i += kWarpSize)
        cached_pages[i] = cached_pages[cached_processed + i];
    __syncwarp();
    if (lane == 0) cached_count = cached_remaining;
    __syncwarp();
}

__global__ void persistent_batch_search_kernel(
    const uint8_t* queries, uint32_t query_begin, uint32_t query_count,
    const float* centroid, const float* centers, const uint32_t* offsets,
    const uint8_t* codes, const uint32_t* nav_edges, uint32_t nav_degree,
    uint32_t nav_entry, uint32_t nav_l, uint32_t dim, uint32_t chunks,
    uint32_t point_count, uint32_t page_capacity, uint32_t page_count,
    uint32_t last_page_count, uint32_t max_degree, const char* cache,
    uint32_t cache_pages, uint32_t l_search, uint32_t base_beam,
    uint32_t max_waves, uint32_t topk, uint32_t persistence_window_width,
    float beamwidth_spike_ratio, float beam_decay_ratio, uint32_t retset_capacity,
    uint32_t visited_capacity, uint32_t ring_capacity, Candidate* nav_queues,
    Candidate* retsets, Candidate* full_results, uint32_t* visited_storage,
    GpuIoRequest* ring, char* page_slots, PersistentSearchControl* controls,
    char* deferred_cold_vectors, uint32_t* deferred_cold_pages,
    uint32_t* deferred_cached_pages, uint32_t deferred_capacity,
    uint32_t* output_ids, float* output_distances) {
    const uint32_t local_query = blockIdx.x;
    if (local_query >= query_count) return;
    const uint8_t* query = queries + static_cast<size_t>(local_query) * dim;
    __shared__ float lookup[kMaxChunks * 256];
    for (uint32_t index = threadIdx.x; index < chunks * 256; index += blockDim.x) {
        const uint32_t chunk = index / 256;
        const uint32_t value = index % 256;
        float distance = 0.0f;
        for (uint32_t d = offsets[chunk]; d < offsets[chunk + 1]; ++d) {
            const float delta = centers[value * dim + d] -
                                (static_cast<float>(query[d]) - centroid[d]);
            distance += delta * delta;
        }
        lookup[index] = distance;
    }
    __syncthreads();
    if (threadIdx.x != 0) return;

    PersistentSearchControl& output = controls[local_query];
    output.state = static_cast<uint32_t>(PersistentSearchState::GPU_RUNNING);
    output.error_code = 0;
    output.waves = 0;
    output.pages_read = 0;
    output.cached_pages_processed = 0;
    output.retset_size = 0;
    output.reranked_vectors = 0;
    __threadfence_system();

    Candidate* nav_queue = nav_queues + static_cast<size_t>(local_query) * nav_l;
    Candidate* retset = retsets + static_cast<size_t>(local_query) * retset_capacity;
    Candidate* full = full_results + static_cast<size_t>(local_query) * topk;
    uint32_t* visited = visited_storage + static_cast<size_t>(local_query) * visited_capacity;
    GpuIoRequest* query_ring = ring + static_cast<size_t>(local_query) * ring_capacity;
    const size_t vector_bytes = static_cast<size_t>(page_capacity) * dim;
    char* query_deferred_vectors = deferred_cold_vectors +
        static_cast<size_t>(local_query) * deferred_capacity * vector_bytes;
    uint32_t* query_deferred_cold_pages = deferred_cold_pages +
        static_cast<size_t>(local_query) * deferred_capacity;
    uint32_t* query_deferred_cached_pages = deferred_cached_pages +
        static_cast<size_t>(local_query) * deferred_capacity;

    uint32_t nav_size = 0, nav_cursor = 0;
    insert(nav_queue, nav_size, nav_cursor, nav_l, nav_entry,
           score(nav_entry, codes, chunks, lookup));
    while (nav_cursor < nav_size) {
        const uint32_t current = nav_cursor;
        nav_queue[current].expanded = 1;
        while (nav_cursor < nav_size && nav_queue[nav_cursor].expanded) ++nav_cursor;
        const uint32_t nav_page = nav_queue[current].id / page_capacity;
        const uint32_t* neighbors = nav_edges + static_cast<size_t>(nav_page) * nav_degree;
        for (uint32_t i = 0; i < nav_degree; ++i)
            insert(nav_queue, nav_size, nav_cursor, nav_l, neighbors[i],
                   score(neighbors[i], codes, chunks, lookup));
    }

    uint32_t retset_size = 0, cursor = 0, before_last = UINT32_MAX;
    uint32_t seed_pages[kMaxNavL];
    uint32_t seed_count = 0;
    constexpr uint32_t stable_rank = 10;
    for (uint32_t i = 0; i < nav_size; ++i) {
        const uint32_t page = nav_queue[i].id / page_capacity;
        if (sparse_contains(seed_pages, seed_count, page)) continue;
        seed_pages[seed_count++] = page;
        before_last = retset_size >= stable_rank ? retset[stable_rank - 1].id : UINT32_MAX;
        const uint32_t first = page * page_capacity;
        const uint32_t vectors = min(page_capacity, point_count - first);
        for (uint32_t i = 0; i < vectors; ++i)
            insert(retset, retset_size, cursor, retset_capacity, first + i,
                   score(first + i, codes, chunks, lookup));
    }

    bool converged = before_last != UINT32_MAX && retset_size >= stable_rank &&
                     retset[stable_rank - 1].id == before_last;
    bool beam_initialized = false;
    uint32_t current_beam = base_beam;
    uint32_t first_skipped_id = UINT32_MAX;
    uint32_t visited_count = 0, full_size = 0, reranked = 0;
    uint32_t deferred_cold_count = 0, deferred_cached_count = 0;

    while (cursor < l_search && cursor < retset_size) {
        if (max_waves && output.waves >= max_waves) {
            output.error_code = 1;
            output.state = static_cast<uint32_t>(PersistentSearchState::GPU_ERROR);
            __threadfence_system();
            return;
        }
        uint32_t beam = base_beam;
        bool look_ahead = false;
        if (converged) {
            if (beam_initialized) {
                const uint32_t decayed = static_cast<uint32_t>(current_beam * beam_decay_ratio);
                beam = decayed > base_beam ? decayed : base_beam;
            } else {
                beam = min(static_cast<uint32_t>(l_search * beamwidth_spike_ratio), l_search);
            }
            beam_initialized = true;
            current_beam = beam;
        } else if (cache_pages) {
            if (first_skipped_id != UINT32_MAX && persistence_window_width) {
                bool found = false;
                uint32_t scanned = 0;
                for (uint32_t i = cursor;
                     i < retset_size && scanned < persistence_window_width; ++i) {
                    if (retset[i].expanded ||
                        sparse_contains(visited, visited_count, retset[i].id / page_capacity)) continue;
                    ++scanned;
                    if (retset[i].id == first_skipped_id) { found = true; break; }
                }
                look_ahead = !found;
            } else {
                look_ahead = true;
            }
        }

        for (uint32_t i = 0; i < ring_capacity; ++i) {
            // A cold request owns a shared transfer slot until the host has
            // observed GPU_CONSUMED and acknowledged reclamation with EMPTY.
            // Without this handshake a fast query can erase GPU_CONSUMED at
            // the start of its next wave and leak the shared slot forever.
            if (query_ring[i].io_result != -1) {
                volatile uint32_t* state = &query_ring[i].state;
                while (*state == static_cast<uint32_t>(IoSlotState::GPU_CONSUMED)) { }
            }
            query_ring[i].state = static_cast<uint32_t>(IoSlotState::EMPTY);
        }
        uint32_t selected = 0, cold = 0, new_first_skipped = UINT32_MAX;
        const uint32_t limit = look_ahead ? retset_size : min(retset_size, l_search);
        for (uint32_t i = cursor; i < limit && selected < beam; ++i) {
            if (retset[i].expanded) continue;
            const uint32_t page = retset[i].id / page_capacity;
            if (sparse_contains(visited, visited_count, page)) {
                retset[i].expanded = 1;
                continue;
            }
            if (look_ahead && page >= cache_pages) {
                if (new_first_skipped == UINT32_MAX) new_first_skipped = retset[i].id;
                continue;
            }
            if (!sparse_add(visited, visited_count, visited_capacity, page)) {
                output.error_code = 2;
                output.state = static_cast<uint32_t>(PersistentSearchState::GPU_ERROR);
                __threadfence_system();
                return;
            }
            retset[i].expanded = 1;
            GpuIoRequest& request = query_ring[selected];
            request.query_id = query_begin + local_query;
            request.page_id = page;
            request.slot_id = UINT32_MAX;
            request.generation = output.waves + 1;
            if (page < cache_pages) {
                request.file_offset = 0;
                request.io_result = -1;
                request.state = static_cast<uint32_t>(IoSlotState::GPU_READY);
            } else {
                request.file_offset = (static_cast<uint64_t>(page) + 1) * kPageBytes;
                request.io_result = 0;
                ++cold;
            }
            ++selected;
        }
        while (cursor < retset_size && retset[cursor].expanded) ++cursor;
        if (look_ahead) {
            first_skipped_id = new_first_skipped;
        } else if (cache_pages && !converged) {
            first_skipped_id = UINT32_MAX;
            for (uint32_t i = cursor; i < retset_size; ++i) {
                if (retset[i].expanded ||
                    sparse_contains(visited, visited_count, retset[i].id / page_capacity)) continue;
                if (retset[i].id / page_capacity >= cache_pages) {
                    first_skipped_id = retset[i].id;
                    break;
                }
            }
        } else {
            first_skipped_id = UINT32_MAX;
        }

        for (uint32_t i = 0; i < selected; ++i) {
            if (query_ring[i].io_result == -1) continue;
            __threadfence_system();
            query_ring[i].state = static_cast<uint32_t>(IoSlotState::GPU_REQUESTED);
        }
        __threadfence_system();

        for (uint32_t i = 0; i < selected; ++i) {
            if (query_ring[i].io_result != -1) continue;
            const uint32_t page = query_ring[i].page_id;
            process_page_m1(cache + static_cast<size_t>(page) * kPageBytes, page,
                            page_capacity, page_count, last_page_count, dim, max_degree,
                            query, codes, chunks, lookup, visited, visited_count, retset,
                            retset_size, cursor, retset_capacity, full, full_size, topk,
                            reranked, cold != 0);
            if (!cold) {
                if (deferred_cached_count == deferred_capacity) {
                    output.error_code = 4;
                    output.state = static_cast<uint32_t>(PersistentSearchState::GPU_ERROR);
                    __threadfence_system();
                    return;
                }
                query_deferred_cached_pages[deferred_cached_count++] = page;
            }
            query_ring[i].state = static_cast<uint32_t>(IoSlotState::GPU_CONSUMED);
            ++output.cached_pages_processed;
        }

        if (cold) {
            uint32_t extra_processed = 0;
            for (uint32_t position = cursor; position < retset_size; ++position) {
                if (!any_cold_pending(query_ring, selected)) break;
                if (retset[position].expanded) continue;
                const uint32_t page = retset[position].id / page_capacity;
                if (sparse_contains(visited, visited_count, page)) {
                    retset[position].expanded = 1;
                    continue;
                }
                if (page >= cache_pages) continue;
                if (!sparse_add(visited, visited_count, visited_capacity, page)) {
                    output.error_code = 2;
                    output.state = static_cast<uint32_t>(PersistentSearchState::GPU_ERROR);
                    __threadfence_system();
                    return;
                }
                retset[position].expanded = 1;
                process_page_m1(cache + static_cast<size_t>(page) * kPageBytes, page,
                                page_capacity, page_count, last_page_count, dim, max_degree,
                                query, codes, chunks, lookup, visited, visited_count, retset,
                                retset_size, cursor, retset_capacity, full, full_size, topk,
                                reranked, true);
                ++extra_processed;
                ++output.cached_pages_processed;
                if ((extra_processed & 1U) == 0 && !any_cold_pending(query_ring, selected)) break;
            }
            process_deferred_m1(
                query_deferred_vectors, query_deferred_cold_pages, deferred_cold_count,
                cache, query_deferred_cached_pages, deferred_cached_count,
                page_capacity, page_count, last_page_count, dim, query,
                full, full_size, topk, reranked, query_ring, selected, false);
            while (any_cold_pending(query_ring, selected)) { }
            __threadfence_system();
            for (uint32_t i = 0; i < selected; ++i) {
                if (query_ring[i].io_result == -1) continue;
                if (query_ring[i].state == static_cast<uint32_t>(IoSlotState::IO_ERROR)) {
                    output.error_code = 3;
                    output.state = static_cast<uint32_t>(PersistentSearchState::GPU_ERROR);
                    __threadfence_system();
                    return;
                }
                const uint32_t page = query_ring[i].page_id;
                const char* cold_page = page_slots +
                                        static_cast<size_t>(query_ring[i].slot_id) * kPageBytes;
                process_page_m1(cold_page, page,
                                page_capacity, page_count, last_page_count, dim, max_degree,
                                query, codes, chunks, lookup, visited, visited_count, retset,
                                retset_size, cursor, retset_capacity, full, full_size, topk,
                                reranked, false);
                if (deferred_cold_count == deferred_capacity) {
                    output.error_code = 4;
                    output.state = static_cast<uint32_t>(PersistentSearchState::GPU_ERROR);
                    __threadfence_system();
                    return;
                }
                char* target = query_deferred_vectors +
                               static_cast<size_t>(deferred_cold_count) * vector_bytes;
                const char* source = cold_page;
                for (size_t byte = 0; byte < vector_bytes; ++byte) target[byte] = source[byte];
                query_deferred_cold_pages[deferred_cold_count++] = page;
                query_ring[i].state = static_cast<uint32_t>(IoSlotState::GPU_CONSUMED);
                ++output.pages_read;
            }
        }

        if (!converged && retset_size >= stable_rank) {
            const uint32_t current = retset[stable_rank - 1].id;
            if (before_last != UINT32_MAX && current == before_last) converged = true;
            else before_last = current;
        }
        ++output.waves;
    }

    process_deferred_m1(
        query_deferred_vectors, query_deferred_cold_pages, deferred_cold_count,
        cache, query_deferred_cached_pages, deferred_cached_count,
        page_capacity, page_count, last_page_count, dim, query,
        full, full_size, topk, reranked, query_ring, 0, true);

    output.retset_size = retset_size;
    output.reranked_vectors = reranked;
    for (uint32_t i = 0; i < topk; ++i) {
        const size_t out = static_cast<size_t>(local_query) * topk + i;
        output_ids[out] = i < full_size ? full[i].id : UINT32_MAX;
        output_distances[out] = i < full_size ? full[i].distance : __int_as_float(0x7f800000);
    }
    __threadfence_system();
    output.state = static_cast<uint32_t>(PersistentSearchState::GPU_DONE);
    __threadfence_system();
}

__global__ void warp_persistent_batch_search_kernel(
    const uint8_t* queries, uint32_t query_begin, uint32_t query_count,
    const float* centroid, const float* centers, const uint32_t* offsets,
    const uint8_t* codes, const uint32_t* nav_edges, uint32_t nav_degree,
    uint32_t nav_entry, uint32_t nav_l, uint32_t dim, uint32_t chunks,
    uint32_t point_count, uint32_t page_capacity, uint32_t page_count,
    uint32_t last_page_count, uint32_t max_degree, const char* cache,
    uint32_t cache_pages, uint32_t l_search, uint32_t base_beam,
    uint32_t max_waves, uint32_t topk, uint32_t persistence_window_width,
    float beamwidth_spike_ratio, float beam_decay_ratio, uint32_t retset_capacity,
    uint32_t visited_capacity, uint32_t ring_capacity, Candidate* nav_queues,
    Candidate* retsets, Candidate* full_results, uint32_t* visited_storage,
    GpuIoRequest* ring, char* page_slots, PersistentSearchControl* controls,
    GpuRequestQueueEntry* request_queue,
    GpuRequestQueueControl* request_queue_control,
    uint32_t request_queue_capacity,
    char* deferred_cold_vectors, uint32_t* deferred_cold_pages,
    uint32_t* deferred_cached_pages, uint32_t deferred_capacity,
    uint32_t* output_ids, float* output_distances) {
    const uint32_t local_query = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (local_query >= query_count) return;

    const uint8_t* query = queries + static_cast<size_t>(local_query) * dim;
    __shared__ float lookup[kMaxChunks * 256];
    __shared__ uint32_t scratch_ids[kWarpSize];
    __shared__ float scratch_distances[kWarpSize];
    __shared__ uint32_t scratch_valid[kWarpSize];
    __shared__ uint32_t seed_pages[kMaxNavL];
    __shared__ WarpSearchState state;

    for (uint32_t index = lane; index < chunks * 256; index += kWarpSize) {
        const uint32_t chunk = index / 256;
        const uint32_t value = index % 256;
        float distance = 0.0f;
        for (uint32_t d = offsets[chunk]; d < offsets[chunk + 1]; ++d) {
            const float delta = centers[value * dim + d] -
                                (static_cast<float>(query[d]) - centroid[d]);
            distance += delta * delta;
        }
        lookup[index] = distance;
    }
    __syncwarp();

    PersistentSearchControl& output = controls[local_query];
    Candidate* nav_queue = nav_queues + static_cast<size_t>(local_query) * nav_l;
    Candidate* retset = retsets + static_cast<size_t>(local_query) * retset_capacity;
    Candidate* full = full_results + static_cast<size_t>(local_query) * topk;
    uint32_t* visited = visited_storage + static_cast<size_t>(local_query) * visited_capacity;
    GpuIoRequest* query_ring = ring + static_cast<size_t>(local_query) * ring_capacity;
    const size_t vector_bytes = static_cast<size_t>(page_capacity) * dim;
    char* query_deferred_vectors = deferred_cold_vectors +
        static_cast<size_t>(local_query) * deferred_capacity * vector_bytes;
    uint32_t* query_deferred_cold_pages = deferred_cold_pages +
        static_cast<size_t>(local_query) * deferred_capacity;
    uint32_t* query_deferred_cached_pages = deferred_cached_pages +
        static_cast<size_t>(local_query) * deferred_capacity;

    if (lane == 0) {
        output.state = static_cast<uint32_t>(PersistentSearchState::GPU_RUNNING);
        output.error_code = 0;
        output.waves = 0;
        output.pages_read = 0;
        output.cached_pages_processed = 0;
        output.retset_size = 0;
        output.reranked_vectors = 0;
        state = {};
        state.before_last = UINT32_MAX;
        state.current_beam = base_beam;
        state.first_skipped_id = UINT32_MAX;
        __threadfence_system();
    }
    __syncwarp();

    const float entry_distance = warp_score_one(
        nav_entry, codes, chunks, lookup, scratch_distances);
    if (lane == 0)
        insert(nav_queue, state.nav_size, state.nav_cursor,
               nav_l, nav_entry, entry_distance);
    __syncwarp();

    while (state.nav_cursor < state.nav_size) {
        if (lane == 0) {
            const uint32_t current = state.nav_cursor;
            nav_queue[current].expanded = 1;
            while (state.nav_cursor < state.nav_size &&
                   nav_queue[state.nav_cursor].expanded)
                ++state.nav_cursor;
            state.work_page = nav_queue[current].id / page_capacity;
        }
        __syncwarp();
        const uint32_t* neighbors = nav_edges +
            static_cast<size_t>(state.work_page) * nav_degree;
        warp_insert_id_batch(
            neighbors, nav_degree, codes, chunks, lookup, nullptr, 0,
            page_capacity, nav_queue, state.nav_size, state.nav_cursor, nav_l,
            scratch_ids, scratch_distances, scratch_valid);
    }

    constexpr uint32_t stable_rank = 10;
    for (uint32_t i = 0; i < state.nav_size; ++i) {
        if (lane == 0) {
            const uint32_t page = nav_queue[i].id / page_capacity;
            state.work = !sparse_contains(seed_pages, state.seed_count, page);
            if (state.work) {
                seed_pages[state.seed_count++] = page;
                state.before_last = state.retset_size >= stable_rank
                    ? retset[stable_rank - 1].id : UINT32_MAX;
                state.work_page = page;
            }
        }
        __syncwarp();
        if (state.work) {
            const uint32_t first = state.work_page * page_capacity;
            const uint32_t vectors = min(page_capacity, point_count - first);
            warp_insert_page_vectors(
                first, vectors, codes, chunks, lookup, retset,
                state.retset_size, state.cursor, retset_capacity,
                scratch_ids, scratch_distances, scratch_valid);
        }
        __syncwarp();
    }
    if (lane == 0)
        state.converged = state.before_last != UINT32_MAX &&
                          state.retset_size >= stable_rank &&
                          retset[stable_rank - 1].id == state.before_last;
    __syncwarp();

    while (state.cursor < l_search && state.cursor < state.retset_size) {
        if (lane == 0) {
            state.error = 0;
            if (max_waves && output.waves >= max_waves) {
                output.error_code = 1;
                output.state = static_cast<uint32_t>(PersistentSearchState::GPU_ERROR);
                __threadfence_system();
                state.error = 1;
            }
        }
        __syncwarp();
        if (state.error) return;

        if (lane == 0) {
            state.beam = base_beam;
            state.look_ahead = 0;
            if (state.converged) {
                if (state.beam_initialized) {
                    const uint32_t decayed = static_cast<uint32_t>(
                        state.current_beam * beam_decay_ratio);
                    state.beam = decayed > base_beam ? decayed : base_beam;
                } else {
                    state.beam = min(static_cast<uint32_t>(
                        l_search * beamwidth_spike_ratio), l_search);
                }
                state.beam_initialized = 1;
                state.current_beam = state.beam;
            } else if (cache_pages) {
                if (state.first_skipped_id != UINT32_MAX &&
                    persistence_window_width) {
                    bool found = false;
                    uint32_t scanned = 0;
                    for (uint32_t i = state.cursor;
                         i < state.retset_size && scanned < persistence_window_width; ++i) {
                        if (retset[i].expanded || sparse_contains(
                                visited, state.visited_count,
                                retset[i].id / page_capacity))
                            continue;
                        ++scanned;
                        if (retset[i].id == state.first_skipped_id) {
                            found = true;
                            break;
                        }
                    }
                    state.look_ahead = !found;
                } else {
                    state.look_ahead = 1;
                }
            }
        }
        __syncwarp();

        for (uint32_t i = lane; i < ring_capacity; i += kWarpSize) {
            if (query_ring[i].io_result != -1) {
                volatile uint32_t* io_state = &query_ring[i].state;
                while (*io_state == static_cast<uint32_t>(IoSlotState::GPU_CONSUMED)) { }
            }
            query_ring[i].state = static_cast<uint32_t>(IoSlotState::EMPTY);
        }
        __syncwarp();

        if (lane == 0) {
            state.selected = 0;
            state.cold = 0;
            uint32_t new_first_skipped = UINT32_MAX;
            const uint32_t limit = state.look_ahead
                ? state.retset_size : min(state.retset_size, l_search);
            for (uint32_t i = state.cursor;
                 i < limit && state.selected < state.beam; ++i) {
                if (retset[i].expanded) continue;
                const uint32_t page = retset[i].id / page_capacity;
                if (sparse_contains(visited, state.visited_count, page)) {
                    retset[i].expanded = 1;
                    continue;
                }
                if (state.look_ahead && page >= cache_pages) {
                    if (new_first_skipped == UINT32_MAX)
                        new_first_skipped = retset[i].id;
                    continue;
                }
                if (!sparse_add(visited, state.visited_count,
                                visited_capacity, page)) {
                    output.error_code = 2;
                    output.state = static_cast<uint32_t>(PersistentSearchState::GPU_ERROR);
                    __threadfence_system();
                    state.error = 1;
                    break;
                }
                retset[i].expanded = 1;
                GpuIoRequest& request = query_ring[state.selected];
                request.query_id = query_begin + local_query;
                request.page_id = page;
                request.slot_id = UINT32_MAX;
                request.generation = output.waves + 1;
                if (page < cache_pages) {
                    request.file_offset = 0;
                    request.io_result = -1;
                    request.state = static_cast<uint32_t>(IoSlotState::GPU_READY);
                } else {
                    request.file_offset = (static_cast<uint64_t>(page) + 1) * kPageBytes;
                    request.io_result = 0;
                    ++state.cold;
                }
                ++state.selected;
            }
            while (state.cursor < state.retset_size && retset[state.cursor].expanded)
                ++state.cursor;
            if (state.look_ahead) {
                state.first_skipped_id = new_first_skipped;
            } else if (cache_pages && !state.converged) {
                state.first_skipped_id = UINT32_MAX;
                for (uint32_t i = state.cursor; i < state.retset_size; ++i) {
                    if (retset[i].expanded || sparse_contains(
                            visited, state.visited_count,
                            retset[i].id / page_capacity))
                        continue;
                    if (retset[i].id / page_capacity >= cache_pages) {
                        state.first_skipped_id = retset[i].id;
                        break;
                    }
                }
            } else {
                state.first_skipped_id = UINT32_MAX;
            }
        }
        __syncwarp();
        if (state.error) return;

        if (lane == 0) {
            uint32_t cold_requests = 0;
            for (uint32_t i = 0; i < state.selected; ++i) {
                if (query_ring[i].io_result == -1) continue;
                __threadfence_system();
                query_ring[i].state = static_cast<uint32_t>(IoSlotState::GPU_REQUESTED);
                ++cold_requests;
            }
            if (cold_requests)
                notify_cpu_request(local_query * ring_capacity, state.selected,
                                   request_queue, request_queue_control,
                                   request_queue_capacity);
            __threadfence_system();
        }
        __syncwarp();

        for (uint32_t i = 0; i < state.selected; ++i) {
            if (lane == 0) {
                state.work = query_ring[i].io_result == -1;
                if (state.work) state.work_page = query_ring[i].page_id;
            }
            __syncwarp();
            if (state.work) {
                warp_process_page_m1(
                    cache + static_cast<size_t>(state.work_page) * kPageBytes,
                    state.work_page, page_capacity, page_count, last_page_count,
                    dim, max_degree, query, codes, chunks, lookup,
                    visited, state.visited_count, retset, state.retset_size,
                    state.cursor, retset_capacity, full, state.full_size, topk,
                    state.reranked, state.cold != 0,
                    scratch_ids, scratch_distances, scratch_valid);
                if (lane == 0) {
                    if (!state.cold) {
                        if (state.deferred_cached_count == deferred_capacity) {
                            output.error_code = 4;
                            output.state = static_cast<uint32_t>(
                                PersistentSearchState::GPU_ERROR);
                            __threadfence_system();
                            state.error = 1;
                        } else {
                            query_deferred_cached_pages[
                                state.deferred_cached_count++] = state.work_page;
                        }
                    }
                    query_ring[i].state = static_cast<uint32_t>(
                        IoSlotState::GPU_CONSUMED);
                    ++output.cached_pages_processed;
                }
            }
            __syncwarp();
            if (state.error) return;
        }

        if (state.cold) {
            if (lane == 0) {
                state.scan_position = state.cursor;
                state.processed = 0;
            }
            __syncwarp();
            while (true) {
                if (lane == 0) {
                    state.work = 0;
                    if (any_cold_pending(query_ring, state.selected)) {
                        while (state.scan_position < state.retset_size) {
                            const uint32_t position = state.scan_position++;
                            if (retset[position].expanded) continue;
                            const uint32_t page = retset[position].id / page_capacity;
                            if (sparse_contains(visited, state.visited_count, page)) {
                                retset[position].expanded = 1;
                                continue;
                            }
                            if (page >= cache_pages) continue;
                            if (!sparse_add(visited, state.visited_count,
                                            visited_capacity, page)) {
                                output.error_code = 2;
                                output.state = static_cast<uint32_t>(
                                    PersistentSearchState::GPU_ERROR);
                                __threadfence_system();
                                state.error = 1;
                                break;
                            }
                            retset[position].expanded = 1;
                            state.work_page = page;
                            state.work = 1;
                            break;
                        }
                    }
                }
                __syncwarp();
                if (state.error) return;
                if (!state.work) break;
                warp_process_page_m1(
                    cache + static_cast<size_t>(state.work_page) * kPageBytes,
                    state.work_page, page_capacity, page_count, last_page_count,
                    dim, max_degree, query, codes, chunks, lookup,
                    visited, state.visited_count, retset, state.retset_size,
                    state.cursor, retset_capacity, full, state.full_size, topk,
                    state.reranked, true,
                    scratch_ids, scratch_distances, scratch_valid);
                if (lane == 0) {
                    ++state.processed;
                    ++output.cached_pages_processed;
                }
                __syncwarp();
            }

            warp_process_deferred_m1(
                query_deferred_vectors, query_deferred_cold_pages,
                state.deferred_cold_count, cache, query_deferred_cached_pages,
                state.deferred_cached_count, page_capacity, page_count,
                last_page_count, dim, query, full, state.full_size, topk,
                state.reranked, query_ring, state.selected, false,
                &state, scratch_distances);

            while (true) {
                if (lane == 0)
                    state.work = any_cold_pending(query_ring, state.selected);
                __syncwarp();
                if (!state.work) break;
#if __CUDA_ARCH__ >= 700
                __nanosleep(256);
#endif
            }
            if (lane == 0) __threadfence_system();
            __syncwarp();

            for (uint32_t i = 0; i < state.selected; ++i) {
                if (lane == 0) {
                    state.work = query_ring[i].io_result != -1;
                    if (state.work) {
                        if (query_ring[i].state == static_cast<uint32_t>(
                                IoSlotState::IO_ERROR)) {
                            output.error_code = 3;
                            output.state = static_cast<uint32_t>(
                                PersistentSearchState::GPU_ERROR);
                            __threadfence_system();
                            state.error = 1;
                        } else if (state.deferred_cold_count == deferred_capacity) {
                            output.error_code = 4;
                            output.state = static_cast<uint32_t>(
                                PersistentSearchState::GPU_ERROR);
                            __threadfence_system();
                            state.error = 1;
                        } else {
                            state.work_page = query_ring[i].page_id;
                            state.work_slot = query_ring[i].slot_id;
                        }
                    }
                }
                __syncwarp();
                if (state.error) return;
                if (state.work) {
                    const char* cold_page = page_slots +
                        static_cast<size_t>(state.work_slot) * kPageBytes;
                    warp_process_page_m1(
                        cold_page, state.work_page, page_capacity, page_count,
                        last_page_count, dim, max_degree, query, codes, chunks,
                        lookup, visited, state.visited_count, retset,
                        state.retset_size, state.cursor, retset_capacity,
                        full, state.full_size, topk, state.reranked, false,
                        scratch_ids, scratch_distances, scratch_valid);
                    char* target = query_deferred_vectors +
                        static_cast<size_t>(state.deferred_cold_count) * vector_bytes;
                    for (size_t byte = lane; byte < vector_bytes; byte += kWarpSize)
                        target[byte] = cold_page[byte];
                    __syncwarp();
                    if (lane == 0) {
                        query_deferred_cold_pages[state.deferred_cold_count++] =
                            state.work_page;
                        query_ring[i].state = static_cast<uint32_t>(
                            IoSlotState::GPU_CONSUMED);
                        ++output.pages_read;
                    }
                }
                __syncwarp();
            }
        }

        if (lane == 0) {
            if (!state.converged && state.retset_size >= stable_rank) {
                const uint32_t current = retset[stable_rank - 1].id;
                if (state.before_last != UINT32_MAX && current == state.before_last)
                    state.converged = 1;
                else
                    state.before_last = current;
            }
            ++output.waves;
        }
        __syncwarp();
    }

    warp_process_deferred_m1(
        query_deferred_vectors, query_deferred_cold_pages,
        state.deferred_cold_count, cache, query_deferred_cached_pages,
        state.deferred_cached_count, page_capacity, page_count,
        last_page_count, dim, query, full, state.full_size, topk,
        state.reranked, query_ring, 0, true, &state, scratch_distances);

    for (uint32_t i = lane; i < topk; i += kWarpSize) {
        const size_t out = static_cast<size_t>(local_query) * topk + i;
        output_ids[out] = i < state.full_size ? full[i].id : UINT32_MAX;
        output_distances[out] = i < state.full_size
            ? full[i].distance : __int_as_float(0x7f800000);
    }
    __syncwarp();
    if (lane == 0) {
        output.retset_size = state.retset_size;
        output.reranked_vectors = state.reranked;
        __threadfence_system();
        output.state = static_cast<uint32_t>(PersistentSearchState::GPU_DONE);
        __threadfence_system();
    }
}
}  // namespace

SearchM0Result run_gpu_search_m0(const std::string& index_file,const std::string& pivots_file,const std::string& codes_file,const std::string& nav_file,const std::string& query_file,int gpu_id,uint32_t query_id,uint32_t nav_l,uint32_t l,uint32_t beam,uint32_t max_waves,uint32_t cache_pages,uint32_t topk){
    const uint32_t ring_capacity=std::max<uint32_t>(beam,std::min<uint32_t>(static_cast<uint32_t>(l*0.5f),l));
    if(!nav_l||nav_l>128||!l||l>kMaxRetset||!beam||ring_capacity>kMaxBeam||!topk||topk>kMaxTopk)throw std::invalid_argument("unsupported M0 search capacity");
    const cudaError_t map_flag=cudaSetDeviceFlags(cudaDeviceMapHost);if(map_flag!=cudaSuccess&&map_flag!=cudaErrorSetOnActiveProcess)check(map_flag,"cudaDeviceMapHost");
    // The search path executes navigation only on GPU.  The standalone probe
    // requests CPU comparison explicitly when validating this kernel.
    auto nav=run_gpu_nav_probe(pivots_file,codes_file,nav_file,query_file,gpu_id,query_id,nav_l,false);if(nav.nav_vector_ids.empty())throw std::runtime_error("GPU navigation produced no seeds");
    const IndexMeta m=meta(index_file);const uint32_t last_page_count=static_cast<uint32_t>(m.points-(m.page_count-1)*m.page_capacity);cache_pages=std::min<uint32_t>(cache_pages,static_cast<uint32_t>(m.page_count));Pivots p=pivots(pivots_file);if(m.dim!=p.dim||p.chunks>kMaxChunks||last_page_count==0||last_page_count>m.page_capacity)throw std::runtime_error("unsupported index/PQ layout");uint32_t points=0;auto c=codes(codes_file,p.chunks,points);if(points!=m.points)throw std::runtime_error("PQ/index mismatch");auto q=query(query_file,query_id,p.dim);
    std::vector<char> host_cache(static_cast<size_t>(cache_pages)*kPageBytes);if(cache_pages){std::ifstream f(index_file,std::ios::binary);if(!f)throw std::runtime_error("cannot open index for GPU cache");f.seekg(kPageBytes);f.read(host_cache.data(),static_cast<std::streamsize>(host_cache.size()));if(!f)throw std::runtime_error("truncated GPU cache");}
    check(cudaSetDevice(gpu_id),"cudaSetDevice");uint8_t *dq=nullptr,*dc=nullptr,*dseeded=nullptr,*dvisited=nullptr;float *dcent=nullptr,*dtable=nullptr;uint32_t *doff=nullptr,*dnav=nullptr,*drn=nullptr,*dfn=nullptr,*dselected=nullptr,*dcold=nullptr,*dreranked=nullptr,*dextra_pages=nullptr,*dextra_count=nullptr,*h_inflight=nullptr,*d_inflight=nullptr,*ddeferred_cold_pages=nullptr,*ddeferred_cold_count=nullptr,*ddeferred_cached_pages=nullptr,*ddeferred_cached_count=nullptr,*ddeferred_overflow=nullptr;Candidate *dret=nullptr,*dfull=nullptr;SearchControl* dctl=nullptr;char *dpages=nullptr,*dcache=nullptr,*ddeferred_cold_vectors=nullptr;GpuIoRequest* ring=nullptr;char* staging=nullptr;
    auto clean=[&](){if(ddeferred_overflow)cudaFree(ddeferred_overflow);if(ddeferred_cached_count)cudaFree(ddeferred_cached_count);if(ddeferred_cached_pages)cudaFree(ddeferred_cached_pages);if(ddeferred_cold_count)cudaFree(ddeferred_cold_count);if(ddeferred_cold_pages)cudaFree(ddeferred_cold_pages);if(ddeferred_cold_vectors)cudaFree(ddeferred_cold_vectors);if(h_inflight)cudaFreeHost(h_inflight);if(dextra_count)cudaFree(dextra_count);if(dextra_pages)cudaFree(dextra_pages);if(dctl)cudaFree(dctl);if(dcache)cudaFree(dcache);if(dpages)cudaFree(dpages);if(dfull)cudaFree(dfull);if(dret)cudaFree(dret);if(dreranked)cudaFree(dreranked);if(dcold)cudaFree(dcold);if(dselected)cudaFree(dselected);if(dfn)cudaFree(dfn);if(drn)cudaFree(drn);if(dnav)cudaFree(dnav);if(doff)cudaFree(doff);if(dtable)cudaFree(dtable);if(dcent)cudaFree(dcent);if(dvisited)cudaFree(dvisited);if(dseeded)cudaFree(dseeded);if(dc)cudaFree(dc);if(dq)cudaFree(dq);if(staging){cudaHostUnregister(staging);std::free(staging);}if(ring){cudaHostUnregister(ring);std::free(ring);}};
    try {
        void* ptr=nullptr;if(posix_memalign(&ptr,kPageBytes,sizeof(GpuIoRequest)*ring_capacity))throw std::bad_alloc();ring=static_cast<GpuIoRequest*>(ptr);std::memset(ring,0,sizeof(GpuIoRequest)*ring_capacity);check(cudaHostRegister(ring,sizeof(GpuIoRequest)*ring_capacity,cudaHostRegisterMapped|cudaHostRegisterPortable),"register ring");ptr=nullptr;if(posix_memalign(&ptr,kPageBytes,static_cast<size_t>(ring_capacity)*kPageBytes))throw std::bad_alloc();staging=static_cast<char*>(ptr);check(cudaHostRegister(staging,static_cast<size_t>(ring_capacity)*kPageBytes,cudaHostRegisterPortable),"register staging");GpuIoRequest* dring=nullptr;check(cudaHostGetDevicePointer(&dring,ring,0),"map ring");
        const uint32_t ret_cap=cache_pages?std::min<uint32_t>(2*l,kMaxRetset):l;const size_t deferred_vector_bytes=static_cast<size_t>(ret_cap)*m.page_capacity*m.dim;check(cudaHostAlloc(&h_inflight,sizeof(uint32_t),cudaHostAllocMapped|cudaHostAllocPortable),"alloc inflight flag");check(cudaHostGetDevicePointer(&d_inflight,h_inflight,0),"map inflight flag");check(cudaMalloc(&dextra_pages,ret_cap*4),"alloc extra pages");check(cudaMalloc(&dextra_count,4),"alloc extra count");check(cudaMalloc(&ddeferred_cold_vectors,deferred_vector_bytes),"alloc deferred cold vectors");check(cudaMalloc(&ddeferred_cold_pages,ret_cap*4),"alloc deferred cold pages");check(cudaMalloc(&ddeferred_cold_count,4),"alloc deferred cold count");check(cudaMalloc(&ddeferred_cached_pages,ret_cap*4),"alloc deferred cached pages");check(cudaMalloc(&ddeferred_cached_count,4),"alloc deferred cached count");check(cudaMalloc(&ddeferred_overflow,4),"alloc deferred overflow flag");
        check(cudaMalloc(&dq,q.size()),"alloc query");check(cudaMalloc(&dc,c.size()),"alloc codes");check(cudaMalloc(&dcent,p.centroid.size()*4),"alloc centroid");check(cudaMalloc(&dtable,p.centers.size()*4),"alloc centers");check(cudaMalloc(&doff,p.offsets.size()*4),"alloc offsets");check(cudaMalloc(&dnav,nav.nav_vector_ids.size()*4),"alloc nav");check(cudaMalloc(&dseeded,m.page_count),"alloc seeded");check(cudaMalloc(&dvisited,m.page_count),"alloc visited");check(cudaMalloc(&dret,ret_cap*sizeof(Candidate)),"alloc retset");check(cudaMalloc(&drn,4),"alloc ret size");check(cudaMalloc(&dfull,topk*sizeof(Candidate)),"alloc full queue");check(cudaMalloc(&dfn,4),"alloc full size");check(cudaMalloc(&dselected,4),"alloc selected");check(cudaMalloc(&dcold,4),"alloc cold count");check(cudaMalloc(&dreranked,4),"alloc reranked");check(cudaMalloc(&dctl,sizeof(SearchControl)),"alloc search control");check(cudaMalloc(&dpages,static_cast<size_t>(ring_capacity)*kPageBytes),"alloc pages");if(cache_pages)check(cudaMalloc(&dcache,host_cache.size()),"alloc GPU cache");
        const uint32_t nav_count=static_cast<uint32_t>(nav.nav_vector_ids.size());const uint32_t dim=p.dim;const uint32_t chunks=p.chunks;check(cudaMemcpy(dq,q.data(),q.size(),cudaMemcpyHostToDevice),"copy query");check(cudaMemcpy(dc,c.data(),c.size(),cudaMemcpyHostToDevice),"copy codes");check(cudaMemcpy(dcent,p.centroid.data(),p.centroid.size()*4,cudaMemcpyHostToDevice),"copy centroid");check(cudaMemcpy(dtable,p.centers.data(),p.centers.size()*4,cudaMemcpyHostToDevice),"copy centers");check(cudaMemcpy(doff,p.offsets.data(),p.offsets.size()*4,cudaMemcpyHostToDevice),"copy offsets");check(cudaMemcpy(dnav,nav.nav_vector_ids.data(),nav.nav_vector_ids.size()*4,cudaMemcpyHostToDevice),"copy nav IDs");if(cache_pages)check(cudaMemcpy(dcache,host_cache.data(),host_cache.size(),cudaMemcpyHostToDevice),"copy GPU cache");std::vector<uint8_t>().swap(c);std::vector<uint8_t>().swap(q);std::vector<uint32_t>().swap(nav.nav_vector_ids);std::vector<float>().swap(p.centers);std::vector<float>().swap(p.centroid);std::vector<uint32_t>().swap(p.offsets);std::vector<char>().swap(host_cache);check(cudaMemset(dseeded,0,m.page_count),"clear seeded");check(cudaMemset(dvisited,0,m.page_count),"clear visited");check(cudaMemset(drn,0,4),"clear ret size");check(cudaMemset(dfn,0,4),"clear full size");check(cudaMemset(dreranked,0,4),"clear reranked");check(cudaMemset(ddeferred_cold_count,0,4),"clear deferred cold count");check(cudaMemset(ddeferred_cached_count,0,4),"clear deferred cached count");check(cudaMemset(ddeferred_overflow,0,4),"clear deferred overflow flag");
        seed_kernel<<<1,1>>>(dnav,nav_count,dq,dcent,dtable,doff,dc,dim,chunks,m.page_capacity,m.page_count,static_cast<uint32_t>(m.points),dseeded,dret,drn,ret_cap,10,dctl);check(cudaGetLastError(),"seed kernel");check(cudaDeviceSynchronize(),"seed");SearchM0Result out{};
        for(uint32_t wave=0;max_waves==0||wave<max_waves;++wave){std::memset(ring,0,sizeof(GpuIoRequest)*ring_capacity);check(cudaMemset(dselected,0,4),"clear selected");check(cudaMemset(dcold,0,4),"clear cold count");select_kernel<<<1,1>>>(dret,drn,dvisited,m.page_capacity,l,beam,0.5f,0.9f,cache_pages,20,query_id,dring,dselected,dcold,dctl);check(cudaGetLastError(),"select kernel");check(cudaDeviceSynchronize(),"select");uint32_t count=0,cold=0;SearchControl host_ctl{};check(cudaMemcpy(&count,dselected,4,cudaMemcpyDeviceToHost),"copy selected");check(cudaMemcpy(&cold,dcold,4,cudaMemcpyDeviceToHost),"copy cold count");check(cudaMemcpy(&host_ctl,dctl,sizeof(host_ctl),cudaMemcpyDeviceToHost),"copy search control");if(!count&&host_ctl.cursor>=l)break;std::vector<uint32_t> selected_pages,cached_pages,disk_pages;selected_pages.reserve(count);cached_pages.reserve(count-cold);disk_pages.reserve(cold);for(uint32_t i=0;i<count;++i){selected_pages.push_back(ring[i].page_id);if(ring[i].io_result==-1)cached_pages.push_back(ring[i].page_id);else disk_pages.push_back(ring[i].page_id);}out.selected_pages_per_wave.push_back(std::move(selected_pages));out.cached_pages_per_wave.push_back(std::move(cached_pages));out.disk_pages_per_wave.push_back(std::move(disk_pages));out.extra_cached_pages_per_wave.emplace_back();out.look_ahead_per_wave.push_back(host_ctl.look_ahead_mode!=0);out.convergence_per_wave.push_back(host_ctl.converged!=0);
            std::exception_ptr io_error;
            std::thread io_thread;
            if(cold){
                __atomic_store_n(h_inflight,1U,__ATOMIC_RELEASE);
                // This thread is the same thin I/O role as LAANN's reader:
                // it never looks at the candidate queue or cache policy.
                io_thread=std::thread([&](){try{LinuxAsyncFileReader reader(index_file,cold);if(!reader.init())throw std::runtime_error("io_uring init failed");for(uint32_t i=0;i<count;++i){if(__atomic_load_n(&ring[i].state,__ATOMIC_ACQUIRE)!=static_cast<uint32_t>(IoSlotState::GPU_REQUESTED))continue;__atomic_store_n(&ring[i].state,static_cast<uint32_t>(IoSlotState::CPU_SUBMITTED),__ATOMIC_RELEASE);if(!reader.prepare_read(staging+static_cast<size_t>(ring[i].slot_id)*kPageBytes,kPageBytes,ring[i].file_offset,&ring[i]))throw std::runtime_error("prepare read failed");}if(reader.submit_batch()!=static_cast<int>(cold))throw std::runtime_error("short I/O submission");std::vector<void*> done;while(done.size()<cold){std::vector<void*> batch;const int got=reader.wait_completions(batch,cold-done.size());if(got<=0)throw std::runtime_error("I/O completion failure");done.insert(done.end(),batch.begin(),batch.end());}}catch(...){io_error=std::current_exception();}__atomic_store_n(h_inflight,0U,__ATOMIC_RELEASE);});
                // CPU LAANN processes the selected hot pages after submission
                // and before waiting for cold completion.  Do the same on GPU.
                integrate_kernel<<<1,1>>>(dpages,dcache,dring,count,dq,dcent,dtable,doff,dc,dvisited,p.dim,p.chunks,m.page_capacity,m.page_count,last_page_count,m.max_degree,dret,drn,ret_cap,dfull,dfn,topk,dreranked,1,1,10,0,dctl);check(cudaGetLastError(),"integrate selected cache");check(cudaDeviceSynchronize(),"integrate selected cache");
                check(cudaMemset(dextra_count,0,4),"clear extra count");integrate_extra_cached_kernel<<<1,1>>>(dcache,dq,dcent,dtable,doff,dc,dvisited,p.dim,p.chunks,m.page_capacity,m.page_count,last_page_count,cache_pages,m.max_degree,dret,drn,ret_cap,dfull,dfn,topk,dreranked,d_inflight,dextra_pages,dextra_count,dctl);check(cudaGetLastError(),"integrate overflow cache");check(cudaDeviceSynchronize(),"integrate overflow cache");uint32_t extra_count=0;check(cudaMemcpy(&extra_count,dextra_count,4,cudaMemcpyDeviceToHost),"copy extra count");std::vector<uint32_t> extra_pages(extra_count);if(extra_count)check(cudaMemcpy(extra_pages.data(),dextra_pages,extra_count*4,cudaMemcpyDeviceToHost),"copy extra pages");out.extra_cached_pages_per_wave.back()=std::move(extra_pages);
                process_deferred_kernel<<<1,1>>>(ddeferred_cold_vectors,ddeferred_cold_pages,ddeferred_cold_count,dcache,ddeferred_cached_pages,ddeferred_cached_count,m.page_capacity,m.page_count,last_page_count,p.dim,dq,dfull,dfn,topk,dreranked,d_inflight,0);check(cudaGetLastError(),"process deferred during I/O");check(cudaDeviceSynchronize(),"process deferred during I/O");
                io_thread.join();if(io_error)std::rethrow_exception(io_error);
                for(uint32_t i=0;i<count;++i)if(ring[i].io_result!=-1){__atomic_store_n(&ring[i].state,static_cast<uint32_t>(IoSlotState::H2D_INFLIGHT),__ATOMIC_RELEASE);check(cudaMemcpyAsync(dpages+static_cast<size_t>(ring[i].slot_id)*kPageBytes,staging+static_cast<size_t>(ring[i].slot_id)*kPageBytes,kPageBytes,cudaMemcpyHostToDevice),"copy page");}check(cudaStreamSynchronize(0),"page H2D");for(uint32_t i=0;i<count;++i)if(ring[i].io_result!=-1)__atomic_store_n(&ring[i].state,static_cast<uint32_t>(IoSlotState::GPU_READY),__ATOMIC_RELEASE);
                defer_pages_kernel<<<1,1>>>(dpages,dcache,dring,count,m.page_capacity,p.dim,ddeferred_cold_vectors,ddeferred_cold_pages,ddeferred_cold_count,ddeferred_cached_pages,ddeferred_cached_count,1,0,ret_cap,ddeferred_overflow);check(cudaGetLastError(),"defer cold vectors");check(cudaDeviceSynchronize(),"defer cold vectors");
            }
            integrate_kernel<<<1,1>>>(dpages,dcache,dring,count,dq,dcent,dtable,doff,dc,dvisited,p.dim,p.chunks,m.page_capacity,m.page_count,last_page_count,m.max_degree,dret,drn,ret_cap,dfull,dfn,topk,dreranked,0,1,10,1,dctl);check(cudaGetLastError(),"integrate completed neighbors");check(cudaDeviceSynchronize(),"integrate completed neighbors");if(!cold){defer_pages_kernel<<<1,1>>>(dpages,dcache,dring,count,m.page_capacity,p.dim,ddeferred_cold_vectors,ddeferred_cold_pages,ddeferred_cold_count,ddeferred_cached_pages,ddeferred_cached_count,0,1,ret_cap,ddeferred_overflow);check(cudaGetLastError(),"defer cached vectors");check(cudaDeviceSynchronize(),"defer cached vectors");}out.waves++;out.pages_read+=cold;out.cached_pages_processed+=count-cold;}
        uint32_t deferred_overflow=0;check(cudaMemcpy(&deferred_overflow,ddeferred_overflow,4,cudaMemcpyDeviceToHost),"copy deferred overflow flag");if(deferred_overflow)throw std::runtime_error("GPU deferred queue capacity exceeded");
        process_deferred_kernel<<<1,1>>>(ddeferred_cold_vectors,ddeferred_cold_pages,ddeferred_cold_count,dcache,ddeferred_cached_pages,ddeferred_cached_count,m.page_capacity,m.page_count,last_page_count,p.dim,dq,dfull,dfn,topk,dreranked,d_inflight,1);check(cudaGetLastError(),"final deferred cleanup");check(cudaDeviceSynchronize(),"final deferred cleanup");
        check(cudaMemcpy(&out.retset_size,drn,4,cudaMemcpyDeviceToHost),"copy ret size");check(cudaMemcpy(&out.reranked_vectors,dreranked,4,cudaMemcpyDeviceToHost),"copy reranked");uint32_t fn=0;check(cudaMemcpy(&fn,dfn,4,cudaMemcpyDeviceToHost),"copy full size");std::vector<Candidate> host(fn);check(cudaMemcpy(host.data(),dfull,fn*sizeof(Candidate),cudaMemcpyDeviceToHost),"copy full queue");for(const auto& x:host){out.top_ids.push_back(x.id);out.top_distances.push_back(x.distance);}clean();return out;
    } catch (...) {clean();throw;}
}

SearchM1BatchResult run_gpu_search_m1(const std::string& index_file,const std::string& pivots_file,const std::string& codes_file,const std::string& nav_file,const std::string& query_file,int gpu_id,uint32_t query_begin,uint32_t query_count,uint32_t nav_l,uint32_t l,uint32_t beam,uint32_t max_waves,uint32_t cache_pages,uint32_t topk,uint32_t persistence_window_width,float beamwidth_spike_ratio,float beam_decay_ratio,uint32_t io_queue_depth){
    if(!query_count||!nav_l||nav_l>kMaxNavL||!l||l>kMaxRetset||!beam||!topk||topk>kMaxTopk||!io_queue_depth||io_queue_depth>1024||beamwidth_spike_ratio<=0.0f||beamwidth_spike_ratio>1.0f||beam_decay_ratio<=0.0f||beam_decay_ratio>1.0f)throw std::invalid_argument("unsupported M1 batch capacity, I/O depth, or search ratio");
    const uint32_t ring_capacity=std::max<uint32_t>(beam,std::min<uint32_t>(static_cast<uint32_t>(l*0.5f),l));
    if(ring_capacity>kMaxBeam)throw std::invalid_argument("M1 ring capacity exceeds GPU limit");
    const cudaError_t map_flag=cudaSetDeviceFlags(cudaDeviceMapHost);if(map_flag!=cudaSuccess&&map_flag!=cudaErrorSetOnActiveProcess)check(map_flag,"cudaDeviceMapHost");
    check(cudaSetDevice(gpu_id),"cudaSetDevice");
    const IndexMeta m=meta(index_file);const uint32_t last_page_count=static_cast<uint32_t>(m.points-(m.page_count-1)*m.page_capacity);cache_pages=std::min<uint32_t>(cache_pages,static_cast<uint32_t>(m.page_count));Pivots p=pivots(pivots_file);if(m.dim!=p.dim||p.chunks>kMaxChunks||last_page_count==0||last_page_count>m.page_capacity)throw std::runtime_error("unsupported M1 index/PQ layout");uint32_t points=0;auto c=codes(codes_file,p.chunks,points);if(points!=m.points)throw std::runtime_error("M1 PQ/index mismatch");auto qs=queries(query_file,query_begin,query_count,p.dim);NavGraphM1 nav=nav_graph(nav_file,static_cast<uint32_t>(m.page_count));if(nav.page_capacity!=m.page_capacity)throw std::runtime_error("M1 nav/index page capacity mismatch");
    std::vector<char> host_cache(static_cast<size_t>(cache_pages)*kPageBytes);if(cache_pages){std::ifstream f(index_file,std::ios::binary);if(!f)throw std::runtime_error("cannot open M1 cache source");f.seekg(kPageBytes);f.read(host_cache.data(),static_cast<std::streamsize>(host_cache.size()));if(!f)throw std::runtime_error("truncated M1 cache");}

    const uint32_t retset_capacity=cache_pages?std::min<uint32_t>(2*l,kMaxRetset):l;
    const uint32_t visited_capacity=kMaxRetset;
    const size_t total_slots=static_cast<size_t>(query_count)*ring_capacity;
    if(total_slots>UINT32_MAX)throw std::invalid_argument("M1 request ring exceeds 32-bit queue indexing");
    const uint32_t io_depth=static_cast<uint32_t>(std::min<size_t>(io_queue_depth,total_slots));
    // Reserve one compact GPU batch per potentially active I/O wave. A batch
    // belongs to exactly one query wave, so it cannot be held hostage by a
    // partially completed wave from another query.
    const uint32_t copy_batch_capacity=ring_capacity;
    const uint32_t copy_batch_count=io_depth;
    const uint32_t gpu_page_slots=copy_batch_count*copy_batch_capacity;
    // A query cannot publish its next wave before consuming the current one,
    // so one compact queue entry per query is sufficient.
    const uint32_t request_queue_capacity=query_count;
    const size_t ring_bytes=total_slots*sizeof(GpuIoRequest);
    const size_t gpu_page_bytes=static_cast<size_t>(gpu_page_slots)*kPageBytes;
    GpuIoRequest* host_ring=nullptr;char* host_copy_staging=nullptr;PersistentSearchControl* host_controls=nullptr;GpuRequestQueueEntry* host_request_queue=nullptr;GpuRequestQueueControl* host_request_queue_control=nullptr;
    const size_t deferred_vector_bytes=static_cast<size_t>(query_count)*retset_capacity*m.page_capacity*m.dim;
    const size_t deferred_page_entries=static_cast<size_t>(query_count)*retset_capacity;
    uint8_t *dq=nullptr,*dc=nullptr;float *dcent=nullptr,*dtable=nullptr,*dout_dist=nullptr;uint32_t *doff=nullptr,*dnav_edges=nullptr,*dvisited=nullptr,*dout_ids=nullptr,*ddeferred_cold_pages=nullptr,*ddeferred_cached_pages=nullptr;Candidate *dnav_queues=nullptr,*dretsets=nullptr,*dfull=nullptr;char *dcache=nullptr,*dpages=nullptr,*ddeferred_cold_vectors=nullptr;cudaStream_t compute_stream=nullptr,copy_stream=nullptr;std::vector<cudaEvent_t> copy_events;
    auto clean=[&](){for(cudaEvent_t event:copy_events)if(event)cudaEventDestroy(event);if(compute_stream)cudaStreamDestroy(compute_stream);if(copy_stream)cudaStreamDestroy(copy_stream);if(dout_dist)cudaFree(dout_dist);if(dout_ids)cudaFree(dout_ids);if(ddeferred_cached_pages)cudaFree(ddeferred_cached_pages);if(ddeferred_cold_pages)cudaFree(ddeferred_cold_pages);if(ddeferred_cold_vectors)cudaFree(ddeferred_cold_vectors);if(dpages)cudaFree(dpages);if(dcache)cudaFree(dcache);if(dvisited)cudaFree(dvisited);if(dfull)cudaFree(dfull);if(dretsets)cudaFree(dretsets);if(dnav_queues)cudaFree(dnav_queues);if(dnav_edges)cudaFree(dnav_edges);if(doff)cudaFree(doff);if(dtable)cudaFree(dtable);if(dcent)cudaFree(dcent);if(dc)cudaFree(dc);if(dq)cudaFree(dq);if(host_request_queue_control){cudaHostUnregister(host_request_queue_control);std::free(host_request_queue_control);}if(host_request_queue){cudaHostUnregister(host_request_queue);std::free(host_request_queue);}if(host_controls){cudaHostUnregister(host_controls);std::free(host_controls);}if(host_copy_staging){cudaHostUnregister(host_copy_staging);std::free(host_copy_staging);}if(host_ring){cudaHostUnregister(host_ring);std::free(host_ring);}};
    try{
        void* allocation=nullptr;if(posix_memalign(&allocation,kPageBytes,ring_bytes))throw std::bad_alloc();host_ring=static_cast<GpuIoRequest*>(allocation);std::memset(host_ring,0,ring_bytes);check(cudaHostRegister(host_ring,ring_bytes,cudaHostRegisterMapped|cudaHostRegisterPortable),"register M1 ring");allocation=nullptr;if(posix_memalign(&allocation,kPageBytes,gpu_page_bytes))throw std::bad_alloc();host_copy_staging=static_cast<char*>(allocation);check(cudaHostRegister(host_copy_staging,gpu_page_bytes,cudaHostRegisterPortable),"register M1 direct I/O and compact copy staging");allocation=nullptr;if(posix_memalign(&allocation,64,static_cast<size_t>(query_count)*sizeof(PersistentSearchControl)))throw std::bad_alloc();host_controls=static_cast<PersistentSearchControl*>(allocation);std::memset(host_controls,0,static_cast<size_t>(query_count)*sizeof(PersistentSearchControl));check(cudaHostRegister(host_controls,static_cast<size_t>(query_count)*sizeof(PersistentSearchControl),cudaHostRegisterMapped|cudaHostRegisterPortable),"register M1 controls");allocation=nullptr;if(posix_memalign(&allocation,64,static_cast<size_t>(request_queue_capacity)*sizeof(GpuRequestQueueEntry)))throw std::bad_alloc();host_request_queue=static_cast<GpuRequestQueueEntry*>(allocation);std::memset(host_request_queue,0,static_cast<size_t>(request_queue_capacity)*sizeof(GpuRequestQueueEntry));check(cudaHostRegister(host_request_queue,static_cast<size_t>(request_queue_capacity)*sizeof(GpuRequestQueueEntry),cudaHostRegisterMapped|cudaHostRegisterPortable),"register M1 request queue");allocation=nullptr;if(posix_memalign(&allocation,64,sizeof(GpuRequestQueueControl)))throw std::bad_alloc();host_request_queue_control=static_cast<GpuRequestQueueControl*>(allocation);std::memset(host_request_queue_control,0,sizeof(GpuRequestQueueControl));check(cudaHostRegister(host_request_queue_control,sizeof(GpuRequestQueueControl),cudaHostRegisterMapped|cudaHostRegisterPortable),"register M1 request queue control");
        GpuIoRequest* dring=nullptr;PersistentSearchControl* dcontrols=nullptr;GpuRequestQueueEntry* drequest_queue=nullptr;GpuRequestQueueControl* drequest_queue_control=nullptr;check(cudaHostGetDevicePointer(&dring,host_ring,0),"map M1 ring");check(cudaHostGetDevicePointer(&dcontrols,host_controls,0),"map M1 controls");check(cudaHostGetDevicePointer(&drequest_queue,host_request_queue,0),"map M1 request queue");check(cudaHostGetDevicePointer(&drequest_queue_control,host_request_queue_control,0),"map M1 request queue control");
        check(cudaMalloc(&dq,qs.size()),"alloc M1 queries");check(cudaMalloc(&dc,c.size()),"alloc M1 codes");check(cudaMalloc(&dcent,p.centroid.size()*4),"alloc M1 centroid");check(cudaMalloc(&dtable,p.centers.size()*4),"alloc M1 centers");check(cudaMalloc(&doff,p.offsets.size()*4),"alloc M1 offsets");check(cudaMalloc(&dnav_edges,nav.neighbors.size()*4),"alloc M1 nav graph");check(cudaMalloc(&dnav_queues,static_cast<size_t>(query_count)*nav_l*sizeof(Candidate)),"alloc M1 nav queues");check(cudaMalloc(&dretsets,static_cast<size_t>(query_count)*retset_capacity*sizeof(Candidate)),"alloc M1 retsets");check(cudaMalloc(&dfull,static_cast<size_t>(query_count)*topk*sizeof(Candidate)),"alloc M1 result queues");check(cudaMalloc(&dvisited,static_cast<size_t>(query_count)*visited_capacity*4),"alloc M1 visited sets");check(cudaMalloc(&dpages,gpu_page_bytes),"alloc M1 compact GPU page slots");check(cudaMalloc(&ddeferred_cold_vectors,deferred_vector_bytes),"alloc M1 deferred vectors");check(cudaMalloc(&ddeferred_cold_pages,deferred_page_entries*4),"alloc M1 deferred cold pages");check(cudaMalloc(&ddeferred_cached_pages,deferred_page_entries*4),"alloc M1 deferred cached pages");if(cache_pages)check(cudaMalloc(&dcache,host_cache.size()),"alloc M1 cache");check(cudaMalloc(&dout_ids,static_cast<size_t>(query_count)*topk*4),"alloc M1 output IDs");check(cudaMalloc(&dout_dist,static_cast<size_t>(query_count)*topk*4),"alloc M1 output distances");
        check(cudaMemcpy(dq,qs.data(),qs.size(),cudaMemcpyHostToDevice),"copy M1 queries");check(cudaMemcpy(dc,c.data(),c.size(),cudaMemcpyHostToDevice),"copy M1 codes");check(cudaMemcpy(dcent,p.centroid.data(),p.centroid.size()*4,cudaMemcpyHostToDevice),"copy M1 centroid");check(cudaMemcpy(dtable,p.centers.data(),p.centers.size()*4,cudaMemcpyHostToDevice),"copy M1 centers");check(cudaMemcpy(doff,p.offsets.data(),p.offsets.size()*4,cudaMemcpyHostToDevice),"copy M1 offsets");check(cudaMemcpy(dnav_edges,nav.neighbors.data(),nav.neighbors.size()*4,cudaMemcpyHostToDevice),"copy M1 nav graph");if(cache_pages)check(cudaMemcpy(dcache,host_cache.data(),host_cache.size(),cudaMemcpyHostToDevice),"copy M1 cache");
        std::vector<uint8_t>().swap(qs);std::vector<uint8_t>().swap(c);std::vector<float>().swap(p.centers);std::vector<float>().swap(p.centroid);std::vector<uint32_t>().swap(p.offsets);std::vector<uint32_t>().swap(nav.neighbors);std::vector<char>().swap(host_cache);
        check(cudaStreamCreateWithFlags(&compute_stream,cudaStreamNonBlocking),"create M1 compute stream");check(cudaStreamCreateWithFlags(&copy_stream,cudaStreamNonBlocking),"create M1 copy stream");copy_events.resize(copy_batch_count,nullptr);for(cudaEvent_t& event:copy_events)check(cudaEventCreateWithFlags(&event,cudaEventDisableTiming),"create M1 copy event");
        const auto search_start=std::chrono::steady_clock::now();
        warp_persistent_batch_search_kernel<<<query_count,kWarpSize,0,compute_stream>>>(dq,query_begin,query_count,dcent,dtable,doff,dc,dnav_edges,nav.degree,nav.entry_id,nav_l,p.dim,p.chunks,static_cast<uint32_t>(m.points),static_cast<uint32_t>(m.page_capacity),static_cast<uint32_t>(m.page_count),last_page_count,static_cast<uint32_t>(m.max_degree),dcache,cache_pages,l,beam,max_waves,topk,persistence_window_width,beamwidth_spike_ratio,beam_decay_ratio,retset_capacity,visited_capacity,ring_capacity,dnav_queues,dretsets,dfull,dvisited,dring,dpages,dcontrols,drequest_queue,drequest_queue_control,request_queue_capacity,ddeferred_cold_vectors,ddeferred_cold_pages,ddeferred_cached_pages,retset_capacity,dout_ids,dout_dist);check(cudaGetLastError(),"launch M1 warp-persistent batch kernel");

        struct IoContext { GpuIoRequest* request=nullptr;uint32_t batch=0; };
        std::vector<std::array<GpuIoRequest*,kMaxBeam>> batch_requests(copy_batch_count);
        std::vector<uint32_t> batch_counts(copy_batch_count,0);
        std::vector<uint32_t> batch_completed(copy_batch_count,0);
        SpscIndexQueue free_batches(copy_batch_count);
        SpscIndexQueue request_to_io(copy_batch_count);
        SpscIndexQueue io_to_copy(copy_batch_count);
        for(uint32_t batch=0;batch<copy_batch_count;++batch)free_batches.push(batch);

        std::atomic<bool> request_done{false},io_done{false},worker_failed{false};
        std::mutex worker_error_mutex;std::exception_ptr worker_error;
        auto record_worker_error=[&](){std::lock_guard<std::mutex> lock(worker_error_mutex);if(!worker_error)worker_error=std::current_exception();worker_failed.store(true,std::memory_order_release);request_done.store(true,std::memory_order_release);};
        auto signal_request=[&](GpuIoRequest* request,IoSlotState state){__atomic_store_n(&request->state,static_cast<uint32_t>(state),__ATOMIC_RELEASE);};
        uint64_t h2d_batches=0,h2d_copy_calls=0;uint32_t max_h2d_batch_pages=0;

        // Worker 2 owns io_uring and reads each wave directly into its final
        // contiguous pinned transfer slot.
        std::thread io_thread([&](){
            try{
                LinuxAsyncFileReader reader(index_file,io_depth);if(!reader.init())throw std::runtime_error("M1 io_uring init failed");
                std::vector<IoContext> contexts(io_depth);std::vector<uint32_t> free_contexts;free_contexts.reserve(io_depth);for(uint32_t slot=0;slot<io_depth;++slot)free_contexts.push_back(io_depth-1-slot);
                std::deque<uint32_t> pending_batches;uint32_t outstanding=0;
                while(true){
                    bool progressed=false;uint32_t batch=0;
                    while(request_to_io.pop(batch)){pending_batches.push_back(batch);progressed=true;}
                    uint32_t prepared=0;
                    while(!pending_batches.empty()&&free_contexts.size()>=batch_counts[pending_batches.front()]){
                        batch=pending_batches.front();pending_batches.pop_front();const uint32_t count=batch_counts[batch];const size_t batch_base=static_cast<size_t>(batch)*copy_batch_capacity;
                        for(uint32_t i=0;i<count;++i){
                            const uint32_t context_id=free_contexts.back();free_contexts.pop_back();IoContext& context=contexts[context_id];context.request=batch_requests[batch][i];context.batch=batch;
                            signal_request(context.request,IoSlotState::CPU_SUBMITTED);
                            if(!reader.prepare_read(host_copy_staging+(batch_base+i)*kPageBytes,kPageBytes,context.request->file_offset,&context))throw std::runtime_error("M1 direct prepare_read failed");
                            ++prepared;
                        }
                        progressed=true;
                    }
                    if(prepared){const int submitted=reader.submit_batch();if(submitted!=static_cast<int>(prepared))throw std::runtime_error("M1 short io_uring submission");outstanding+=prepared;}
                    std::vector<void*> completed;if(outstanding){const int got=reader.poll_completions(completed,outstanding);if(got<0)throw std::runtime_error("M1 completion polling failed");if(got>0){outstanding-=static_cast<uint32_t>(got);progressed=true;}}
                    for(void* item:completed){
                        auto* context=static_cast<IoContext*>(item);const uint32_t completed_batch=context->batch;signal_request(context->request,IoSlotState::SSD_DONE);context->request=nullptr;free_contexts.push_back(static_cast<uint32_t>(context-contexts.data()));
                        if(++batch_completed[completed_batch]==batch_counts[completed_batch]){while(!io_to_copy.push(completed_batch)){if(worker_failed.load(std::memory_order_acquire))return;std::this_thread::yield();}}
                    }
                    if(request_done.load(std::memory_order_acquire)&&request_to_io.empty()&&pending_batches.empty()&&outstanding==0)break;
                    if(!progressed)std::this_thread::yield();
                }
                io_done.store(true,std::memory_order_release);
            }catch(...){record_worker_error();io_done.store(true,std::memory_order_release);}
        });

        // Worker 3 exclusively owns H2D submission and CUDA event polling.
        std::thread copy_thread([&](){
            try{
                check(cudaSetDevice(gpu_id),"select M1 copy-thread GPU");std::vector<uint8_t> copy_state(copy_batch_count,0);
                while(true){
                    bool progressed=false;uint32_t batch=0;
                    while(io_to_copy.pop(batch)){
                        const uint32_t pages=batch_counts[batch];const size_t batch_base=static_cast<size_t>(batch)*copy_batch_capacity;
                        for(uint32_t i=0;i<pages;++i)signal_request(batch_requests[batch][i],IoSlotState::H2D_INFLIGHT);
                        check(cudaMemcpyAsync(dpages+batch_base*kPageBytes,host_copy_staging+batch_base*kPageBytes,static_cast<size_t>(pages)*kPageBytes,cudaMemcpyHostToDevice,copy_stream),"M1 direct compact wave H2D");
                        check(cudaEventRecord(copy_events[batch],copy_stream),"record M1 direct copy event");copy_state[batch]=2;++h2d_batches;++h2d_copy_calls;max_h2d_batch_pages=std::max(max_h2d_batch_pages,pages);progressed=true;
                    }
                    bool active=false;
                    for(uint32_t current=0;current<copy_batch_count;++current){
                        if(copy_state[current]==2){active=true;const cudaError_t status=cudaEventQuery(copy_events[current]);if(status==cudaErrorNotReady)continue;check(status,"query M1 direct copy event");for(uint32_t i=0;i<batch_counts[current];++i)signal_request(batch_requests[current][i],IoSlotState::GPU_READY);copy_state[current]=3;progressed=true;}
                        if(copy_state[current]==3){active=true;bool consumed=true;for(uint32_t i=0;i<batch_counts[current];++i){GpuIoRequest* request=batch_requests[current][i];if(__atomic_load_n(&request->state,__ATOMIC_ACQUIRE)!=static_cast<uint32_t>(IoSlotState::GPU_CONSUMED)){consumed=false;break;}}
                            if(consumed){for(uint32_t i=0;i<batch_counts[current];++i){signal_request(batch_requests[current][i],IoSlotState::EMPTY);batch_requests[current][i]=nullptr;}batch_counts[current]=0;batch_completed[current]=0;copy_state[current]=0;while(!free_batches.push(current)){if(worker_failed.load(std::memory_order_acquire))return;std::this_thread::yield();}progressed=true;}
                        }
                    }
                    if(io_done.load(std::memory_order_acquire)&&io_to_copy.empty()&&!active)break;
                    if(worker_failed.load(std::memory_order_acquire))break;
                    if(!progressed)std::this_thread::yield();
                }
            }catch(...){record_worker_error();}
        });

        // The calling thread is worker 1 and only dispatches GPU-authored waves.
        uint64_t request_queue_head=0;bool all_terminal=false;auto next_terminal_check=std::chrono::steady_clock::now();
        try{
            while(!all_terminal&&!worker_failed.load(std::memory_order_acquire)){
                bool progressed=false;const auto now=std::chrono::steady_clock::now();
                if(now>=next_terminal_check){all_terminal=true;for(uint32_t qid=0;qid<query_count;++qid){const uint32_t state=__atomic_load_n(&host_controls[qid].state,__ATOMIC_ACQUIRE);if(state!=static_cast<uint32_t>(PersistentSearchState::GPU_DONE)&&state!=static_cast<uint32_t>(PersistentSearchState::GPU_ERROR)){all_terminal=false;break;}}next_terminal_check=now+std::chrono::milliseconds(1);}
                while(!all_terminal){
                    GpuRequestQueueEntry& entry=host_request_queue[request_queue_head%request_queue_capacity];if(__atomic_load_n(&entry.ready,__ATOMIC_ACQUIRE)==0)break;
                    uint32_t batch=0;if(!free_batches.pop(batch))break;const uint32_t wave_begin=entry.ring_index,wave_count=entry.request_count;
                    if(!wave_count||wave_begin>=total_slots||wave_count>ring_capacity||wave_begin+wave_count>total_slots)throw std::runtime_error("M1 request queue wave out of range");
                    uint32_t cold_count=0;for(uint32_t i=0;i<wave_count;++i){GpuIoRequest& request=host_ring[wave_begin+i];if(__atomic_load_n(&request.state,__ATOMIC_ACQUIRE)==static_cast<uint32_t>(IoSlotState::GPU_REQUESTED)){request.slot_id=batch*copy_batch_capacity+cold_count;batch_requests[batch][cold_count++]=&request;}}
                    if(!cold_count)throw std::runtime_error("M1 notified wave contains no cold request");batch_counts[batch]=cold_count;batch_completed[batch]=0;
                    while(!request_to_io.push(batch)){if(worker_failed.load(std::memory_order_acquire))break;std::this_thread::yield();}
                    __atomic_store_n(&entry.ready,0U,__ATOMIC_RELEASE);++request_queue_head;progressed=true;
                }
                if(!progressed)std::this_thread::yield();
            }
        }catch(...){record_worker_error();}
        request_done.store(true,std::memory_order_release);io_thread.join();copy_thread.join();
        if(worker_error)std::rethrow_exception(worker_error);
        check(cudaStreamSynchronize(compute_stream),"M1 persistent completion");
        const auto search_end=std::chrono::steady_clock::now();
        SearchM1BatchResult out{};out.kernel_launches=1;out.request_queue_capacity=request_queue_capacity;out.io_depth=io_depth;out.h2d_batches=h2d_batches;out.h2d_copy_calls=h2d_copy_calls;out.max_h2d_batch_pages=max_h2d_batch_pages;out.search_elapsed_ms=std::chrono::duration<double,std::milli>(search_end-search_start).count();out.query_begin=query_begin;out.query_count=query_count;out.waves_per_query.resize(query_count);out.pages_read_per_query.resize(query_count);out.cached_pages_per_query.resize(query_count);out.retset_size_per_query.resize(query_count);out.reranked_vectors_per_query.resize(query_count);for(uint32_t qid=0;qid<query_count;++qid){if(host_controls[qid].state==static_cast<uint32_t>(PersistentSearchState::GPU_DONE))++out.completed_queries;out.waves_per_query[qid]=host_controls[qid].waves;out.pages_read_per_query[qid]=host_controls[qid].pages_read;out.cached_pages_per_query[qid]=host_controls[qid].cached_pages_processed;out.total_pages_read+=host_controls[qid].pages_read;out.retset_size_per_query[qid]=host_controls[qid].retset_size;out.reranked_vectors_per_query[qid]=host_controls[qid].reranked_vectors;if(host_controls[qid].state==static_cast<uint32_t>(PersistentSearchState::GPU_ERROR))throw std::runtime_error("M1 GPU query failed with code "+std::to_string(host_controls[qid].error_code));}out.top_ids.resize(static_cast<size_t>(query_count)*topk);out.top_distances.resize(static_cast<size_t>(query_count)*topk);check(cudaMemcpy(out.top_ids.data(),dout_ids,out.top_ids.size()*4,cudaMemcpyDeviceToHost),"copy M1 top IDs");check(cudaMemcpy(out.top_distances.data(),dout_dist,out.top_distances.size()*4,cudaMemcpyDeviceToHost),"copy M1 output distances");clean();return out;
    }catch(...){if(compute_stream)cudaStreamSynchronize(compute_stream);clean();throw;}
}
}  // namespace diskann::gpu_laann
