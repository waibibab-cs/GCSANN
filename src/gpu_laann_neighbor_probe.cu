#include "gpu_laann_io_bridge.h"

#include "defaults.h"
#include "linux_async_file_reader.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace diskann::gpu_laann {
namespace {
constexpr uint32_t kPageBytes = static_cast<uint32_t>(defaults::SECTOR_LEN);
constexpr uint32_t kMaxChunks = 20;
constexpr uint32_t kMaxRetset = 512;

struct IndexMeta { uint64_t points, dim, page_capacity, page_count, max_degree; };
struct Pivots { uint32_t dim, chunks; std::vector<float> centers, centroid; std::vector<uint32_t> offsets; };
struct Entry { uint32_t id; float distance; };

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}
template <typename T> std::vector<T> read_data(std::ifstream& input, size_t count, const char* what) {
    std::vector<T> out(count); input.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(count * sizeof(T)));
    if (!input) throw std::runtime_error(std::string("truncated ") + what); return out;
}
IndexMeta load_index_meta(const std::string& file) {
    std::ifstream input(file, std::ios::binary); if (!input) throw std::runtime_error("cannot open index");
    uint32_t rows=0, cols=0; uint64_t values[8]{}; input.read(reinterpret_cast<char*>(&rows),4); input.read(reinterpret_cast<char*>(&cols),4); input.read(reinterpret_cast<char*>(values),sizeof(values));
    if (!input || rows != 8 || cols != 1 || values[1] == 0 || values[4] == 0) throw std::runtime_error("invalid LAANN index metadata");
    return {values[0],values[1],values[4],values[5],values[6]};
}
Pivots load_pivots(const std::string& file) {
    if (std::filesystem::exists(file + "_rotation_matrix.bin")) throw std::runtime_error("OPQ rotation is unsupported in M0 neighbor probe");
    std::ifstream input(file,std::ios::binary); if(!input) throw std::runtime_error("cannot open pivots");
    uint32_t rows=0, cols=0; uint64_t locations[4]{}; input.read(reinterpret_cast<char*>(&rows),4);input.read(reinterpret_cast<char*>(&cols),4);input.read(reinterpret_cast<char*>(locations),sizeof(locations));
    if(!input||rows!=4||cols!=1) throw std::runtime_error("invalid pivot table");
    input.seekg(static_cast<std::streamoff>(locations[0]));input.read(reinterpret_cast<char*>(&rows),4);input.read(reinterpret_cast<char*>(&cols),4);if(!input||rows!=256||cols==0)throw std::runtime_error("invalid centers");
    Pivots p{};p.dim=cols;p.centers=read_data<float>(input,static_cast<size_t>(rows)*cols,"centers");
    input.clear();input.seekg(static_cast<std::streamoff>(locations[1]));input.read(reinterpret_cast<char*>(&rows),4);input.read(reinterpret_cast<char*>(&cols),4);if(!input||rows!=p.dim||cols!=1)throw std::runtime_error("invalid centroid");p.centroid=read_data<float>(input,p.dim,"centroid");
    input.clear();input.seekg(static_cast<std::streamoff>(locations[2]));input.read(reinterpret_cast<char*>(&rows),4);input.read(reinterpret_cast<char*>(&cols),4);if(!input||rows<2||cols!=1)throw std::runtime_error("invalid offsets");p.offsets=read_data<uint32_t>(input,rows,"offsets");p.chunks=rows-1;
    if(p.offsets.front()!=0||p.offsets.back()!=p.dim)throw std::runtime_error("bad PQ offsets");return p;
}
std::vector<uint8_t> load_query(const std::string& file,uint32_t id,uint32_t dim){std::ifstream input(file,std::ios::binary);if(!input)throw std::runtime_error("cannot open query");uint32_t count=0,file_dim=0;input.read(reinterpret_cast<char*>(&count),4);input.read(reinterpret_cast<char*>(&file_dim),4);if(!input||file_dim!=dim||id>=count)throw std::runtime_error("invalid query");input.seekg(static_cast<std::streamoff>(8ULL+static_cast<uint64_t>(id)*dim));return read_data<uint8_t>(input,dim,"query");}
std::vector<uint8_t> load_codes(const std::string& file,uint32_t chunks,uint32_t& points){std::ifstream input(file,std::ios::binary);if(!input)throw std::runtime_error("cannot open PQ codes");uint32_t file_chunks=0;input.read(reinterpret_cast<char*>(&points),4);input.read(reinterpret_cast<char*>(&file_chunks),4);if(!input||file_chunks!=chunks)throw std::runtime_error("unexpected PQ codes");return read_data<uint8_t>(input,static_cast<size_t>(points)*chunks,"PQ codes");}

__device__ bool less(const Entry& lhs,const Entry& rhs){return lhs.distance<rhs.distance||(lhs.distance==rhs.distance&&lhs.id<rhs.id);}
__device__ void insert(Entry* queue,uint32_t& size,uint32_t cap,uint32_t id,float distance){
    Entry item{id,distance};if(size==cap&&!less(item,queue[size-1]))return;
    uint32_t pos=0;while(pos<size&&less(queue[pos],item))++pos;
    if(pos<size&&queue[pos].id==id)return;
    if(pos>=cap)return;for(uint32_t j=size;j>pos;--j)queue[j]=queue[j-1];queue[pos]=item;if(size<cap)++size;
}
__global__ void expand_neighbors_kernel(const char* page,const uint8_t* query,const float* centroid,const float* centers,const uint32_t* offsets,const uint8_t* codes,const uint8_t* visited,uint32_t dim,uint32_t chunks,uint32_t page_capacity,uint32_t max_degree,uint32_t cap,uint32_t* out_ids,float* out_scores,uint32_t* out_size,uint32_t* out_nbrs,uint32_t* out_retained){
    if(blockIdx.x||threadIdx.x)return; if(chunks>kMaxChunks||cap>kMaxRetset)return;
    float lookup[kMaxChunks*256]{};for(uint32_t c=0;c<chunks;++c)for(uint32_t v=0;v<256;++v)for(uint32_t d=offsets[c];d<offsets[c+1];++d){const float delta=centers[v*dim+d]-(static_cast<float>(query[d])-centroid[d]);lookup[c*256+v]+=delta*delta;}
    const uint32_t* header=reinterpret_cast<const uint32_t*>(page+static_cast<size_t>(page_capacity)*dim);const uint32_t count=*header;const uint32_t* ids=header+1;const uint32_t bounded=count<max_degree?count:max_degree;Entry queue[kMaxRetset];uint32_t size=0,retained=0;
    for(uint32_t i=0;i<bounded;++i){const uint32_t id=ids[i];if(visited[id/page_capacity])continue;++retained;float score=0.0f;const uint8_t* code=codes+static_cast<size_t>(id)*chunks;for(uint32_t c=0;c<chunks;++c)score+=lookup[c*256+code[c]];insert(queue,size,cap,id,score);}
    for(uint32_t i=0;i<size;++i){out_ids[i]=queue[i].id;out_scores[i]=queue[i].distance;}*out_size=size;*out_nbrs=count;*out_retained=retained;
}
float score_cpu(uint32_t id,const std::vector<float>& table,const std::vector<uint8_t>& codes,uint32_t chunks){float score=0;for(uint32_t c=0;c<chunks;++c)score+=table[c*256+codes[static_cast<size_t>(id)*chunks+c]];return score;}
void insert_cpu(std::vector<Entry>& queue,uint32_t cap,uint32_t id,float distance){Entry item{id,distance};if(queue.size()==cap&&!(item.distance<queue.back().distance||(item.distance==queue.back().distance&&item.id<queue.back().id)))return;size_t pos=0;while(pos<queue.size()&&(queue[pos].distance<item.distance||(queue[pos].distance==item.distance&&queue[pos].id<item.id)))++pos;if(pos<queue.size()&&queue[pos].id==id)return;if(pos<cap){queue.insert(queue.begin()+static_cast<std::ptrdiff_t>(pos),item);if(queue.size()>cap)queue.pop_back();}}
}  // namespace

NeighborProbeResult run_gpu_neighbor_probe(const std::string& index_file,const std::string& pivots_file,const std::string& codes_file,const std::string& query_file,int gpu_id,uint32_t query_id,uint32_t page_id,uint32_t cap){
    const IndexMeta meta=load_index_meta(index_file);const Pivots pivots=load_pivots(pivots_file);if(meta.dim!=pivots.dim||pivots.chunks>kMaxChunks||cap==0||cap>kMaxRetset||page_id>=meta.page_count)throw std::runtime_error("unsupported M0 neighbor layout");uint32_t points=0;const auto codes=load_codes(codes_file,pivots.chunks,points);if(points!=meta.points)throw std::runtime_error("PQ/index point count mismatch");const auto query=load_query(query_file,query_id,pivots.dim);
    char* host=nullptr;char* dpage=nullptr;uint8_t *dq=nullptr,*dc=nullptr,*dv=nullptr;float *dcent=nullptr,*dtable=nullptr,*dscores=nullptr;uint32_t *doff=nullptr,*dids=nullptr,*dsize=nullptr,*dnbrs=nullptr,*dretained=nullptr;auto clean=[&](){if(dretained)cudaFree(dretained);if(dnbrs)cudaFree(dnbrs);if(dsize)cudaFree(dsize);if(dids)cudaFree(dids);if(dscores)cudaFree(dscores);if(doff)cudaFree(doff);if(dtable)cudaFree(dtable);if(dcent)cudaFree(dcent);if(dv)cudaFree(dv);if(dc)cudaFree(dc);if(dq)cudaFree(dq);if(dpage)cudaFree(dpage);if(host)std::free(host);};
    try{if(posix_memalign(reinterpret_cast<void**>(&host),kPageBytes,kPageBytes)!=0)throw std::bad_alloc();LinuxAsyncFileReader reader(index_file,1);if(!reader.init()||!reader.prepare_read(host,kPageBytes,(static_cast<uint64_t>(page_id)+1)*kPageBytes,host)||reader.submit_batch()!=1)throw std::runtime_error("could not submit O_DIRECT page read");std::vector<void*> completed;if(reader.wait_completions(completed,1)!=1)throw std::runtime_error("page read did not complete");
        std::vector<float> lookup(static_cast<size_t>(pivots.chunks)*256);for(uint32_t c=0;c<pivots.chunks;++c)for(uint32_t v=0;v<256;++v)for(uint32_t d=pivots.offsets[c];d<pivots.offsets[c+1];++d){const float delta=pivots.centers[v*pivots.dim+d]-(static_cast<float>(query[d])-pivots.centroid[d]);lookup[c*256+v]+=delta*delta;}const auto* header=reinterpret_cast<const uint32_t*>(host+static_cast<size_t>(meta.page_capacity)*meta.dim);const uint32_t total=*header;const auto* neighbor_ids=header+1;std::vector<Entry> cpu;uint32_t cpu_retained=0;for(uint32_t i=0;i<std::min<uint32_t>(total,meta.max_degree);++i){const uint32_t id=neighbor_ids[i];if(id/meta.page_capacity==page_id)continue;++cpu_retained;insert_cpu(cpu,cap,id,score_cpu(id,lookup,codes,pivots.chunks));}
        check_cuda(cudaSetDevice(gpu_id),"cudaSetDevice");const size_t visited_bytes=static_cast<size_t>(meta.page_count);check_cuda(cudaMalloc(&dq,query.size()),"alloc query");check_cuda(cudaMalloc(&dc,codes.size()),"alloc codes");check_cuda(cudaMalloc(&dcent,pivots.centroid.size()*sizeof(float)),"alloc centroid");check_cuda(cudaMalloc(&dtable,pivots.centers.size()*sizeof(float)),"alloc centers");check_cuda(cudaMalloc(&doff,pivots.offsets.size()*sizeof(uint32_t)),"alloc offsets");check_cuda(cudaMalloc(&dv,visited_bytes),"alloc visited pages");check_cuda(cudaMalloc(&dids,cap*4),"alloc candidates");check_cuda(cudaMalloc(&dscores,cap*4),"alloc scores");check_cuda(cudaMalloc(&dsize,4),"alloc size");check_cuda(cudaMalloc(&dnbrs,4),"alloc count");check_cuda(cudaMalloc(&dretained,4),"alloc retained");check_cuda(cudaMalloc(&dpage,kPageBytes),"alloc page");
        check_cuda(cudaMemcpy(dq,query.data(),query.size(),cudaMemcpyHostToDevice),"copy query");check_cuda(cudaMemcpy(dc,codes.data(),codes.size(),cudaMemcpyHostToDevice),"copy codes");check_cuda(cudaMemcpy(dcent,pivots.centroid.data(),pivots.centroid.size()*4,cudaMemcpyHostToDevice),"copy centroid");check_cuda(cudaMemcpy(dtable,pivots.centers.data(),pivots.centers.size()*4,cudaMemcpyHostToDevice),"copy centers");check_cuda(cudaMemcpy(doff,pivots.offsets.data(),pivots.offsets.size()*4,cudaMemcpyHostToDevice),"copy offsets");check_cuda(cudaMemset(dv,0,visited_bytes),"clear visited");const uint8_t visited=1;check_cuda(cudaMemcpy(dv+page_id,&visited,1,cudaMemcpyHostToDevice),"mark current page");check_cuda(cudaMemcpy(dpage,host,kPageBytes,cudaMemcpyHostToDevice),"copy page");
        expand_neighbors_kernel<<<1,1>>>(dpage,dq,dcent,dtable,doff,dc,dv,static_cast<uint32_t>(meta.dim),pivots.chunks,static_cast<uint32_t>(meta.page_capacity),static_cast<uint32_t>(meta.max_degree),cap,dids,dscores,dsize,dnbrs,dretained);check_cuda(cudaGetLastError(),"neighbor kernel");check_cuda(cudaDeviceSynchronize(),"neighbor expansion");NeighborProbeResult result{};result.page_id=page_id;check_cuda(cudaMemcpy(&result.neighbor_count,dnbrs,4,cudaMemcpyDeviceToHost),"copy count");check_cuda(cudaMemcpy(&result.retained_candidates,dretained,4,cudaMemcpyDeviceToHost),"copy retained");uint32_t size=0;check_cuda(cudaMemcpy(&size,dsize,4,cudaMemcpyDeviceToHost),"copy size");result.candidate_ids.resize(size);result.candidate_scores.resize(size);check_cuda(cudaMemcpy(result.candidate_ids.data(),dids,size*4,cudaMemcpyDeviceToHost),"copy IDs");check_cuda(cudaMemcpy(result.candidate_scores.data(),dscores,size*4,cudaMemcpyDeviceToHost),"copy scores");result.queue_matches_cpu=(result.neighbor_count==total&&result.retained_candidates==cpu_retained&&size==cpu.size());for(uint32_t i=0;result.queue_matches_cpu&&i<size;++i)if(result.candidate_ids[i]!=cpu[i].id||std::abs(result.candidate_scores[i]-cpu[i].distance)>0.1f)result.queue_matches_cpu=false;clean();return result;
    }catch(...){clean();throw;}
}
}  // namespace diskann::gpu_laann
