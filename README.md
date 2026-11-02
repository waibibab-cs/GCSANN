# GCSANN: GPU-Driven LAANN Baseline

> This branch freezes the engineering baseline used before adding new research
> optimizations. Branch: `baseline/laann-gpu-driven-search`.

## 当前版本是什么

该分支将原始CPU主导的LAANN在线检索迁移为**GPU主导检索**，目标是提供后续创新实验的稳定baseline，而不是引入新的检索策略。

- CPU对整批查询只启动一次persistent CUDA kernel。
- 一个32线程CTA（一个warp）固定负责一个查询。
- PQ距离、导航、候选维护、冷热页判断、邻居扩展、全精度重排和终止判断均在GPU执行。
- PQ code、导航图和热页面常驻GPU显存。
- GPU通过mapped pinned request queue发布冷页请求。
- 三个主要CPU worker只负责请求转发、`O_DIRECT + io_uring`和批量H2D/event完成通知。
- SSD页面先DMA到连续pinned host staging，再通过`cudaMemcpyAsync`批量进入GPU；当前不是GDS或SSD直达GPU。
- 查询等待冷页时保留LAANN原有的热页提前扩展和deferred full-precision pass。
- 该baseline不包含跨查询CTA接管、查询配对、预测预取、自适应调度或新的缓存策略。

核心实现位于：

```text
apps/gpu_laann_search_m1.cpp
src/gpu_laann_search_m0.cu
include/gpu_laann_io_bridge.h
lab11/CMakeLists.txt
```

## 构建

```bash
cmake -S lab11 -B build-lab11 -DCMAKE_BUILD_TYPE=Release
cmake --build build-lab11 --target gpu_laann_search_m1 -j 8
```

本机完整运行入口为：

```bash
NUMA_NODE=0 QUERY_COUNT=10000 IO_QUEUE_DEPTH=512 \
  /home/dongmingzhe/anns_project/scripts/run_lab11_gpu_search_m1.sh
```

默认实验使用物理GPU1、PCI地址`0000:02:00.0`对应的PCIe 3.0 x4 SSD、SIFT100M/PQ20，并以`numactl --cpunodebind=0 --membind=0`绑定SSD和GPU所在的NUMA node 0。

## 冻结baseline测试结果

测试配置：SIFT100M public 10K queries、`L=60`、`W=5`、`nav_L=100`、`topk=25`、4096个GPU热页、io_uring QD=512、3个主要CPU worker。每组均为一次persistent kernel launch。

| Run | QPS | Recall@10 | Search time | Effective SSD bandwidth | Pages read |
|---|---:|---:|---:|---:|---:|
| 1 | 5552.772 | 90.340% | 1.800902 s | 1.32406 GiB/s | 625083 |
| 2 | 5524.960 | 90.340% | 1.809968 s | 1.31743 GiB/s | 625083 |
| 3 | 5621.665 | 90.340% | 1.778832 s | 1.34049 GiB/s | 625083 |
| Mean | **5566.466** | **90.340%** | **1.796567 s** | **1.32733 GiB/s** | **625083** |

三次运行的Recall、读取页数和H2D批次数完全一致；QPS总体标准差为40.650。平均每查询读取62.5083个4 KiB页；共执行33919次H2D，每批平均18.4287页、最大30页。

该结果是后续创新版本的固定对照点。创新开发应从`main`继续，并同时报告相对于本分支的Recall、QPS、页面读取量和访问路径变化。

## Original LAANN

An I/O-aware disk-based approximate nearest neighbor search system that co-optimizes CPU computation and I/O access for high-throughput vector search on SSDs.

## About

LAANN extends [PageANN](https://github.com/Dingyi-Kang/PageANN) with three complementary techniques that make graph search explicitly I/O-aware:

- **Look-ahead search**: Adapts the search strategy across query phases — prioritizing in-memory neighbors in the approach phase to reduce wasted I/Os, and maximizing I/O parallelism in the convergence phase to minimize tail latency.
- **Priority I/O–CPU pipeline**: Fills CPU idle time during I/O waits with deferred work ordered by relevance to the next I/O decision, supported by a customized candidate pool with an overflow area.
- **Lightweight in-memory graph index**: A Vamana graph over page centroids, searched using compressed vectors, that seeds the disk graph candidate pool with high-quality candidates before the first I/O is issued.

### Key Differences from Prior Disk-Based ANNS Systems

| Property | DiskANN | Starling / MARGO | PipeANN | PageANN | **LAANN** |
|---|---|---|---|---|---|
| Page-aligned disk graph | | | | ✓ | ✓ |
| Cached graph nodes support | ✓ | ✓ | | ✓ | ✓ |
| Phase-aware search strategy | | | ✓ | | ✓ |
| Relevance-ordered CPU pipeline | | | | | ✓ |
| In-memory graph (full-precision dist.) | | ✓ | ✓ | ✓ | |
| Lightweight in-memory graph (approx. dist.) | | | | | ✓ |

### Performance

At Recall@10 = 0.9 on 100M-scale datasets (memory budget = 0.5× dataset size, T=16 threads):

| Dataset | vs. PageANN (QPS) | vs. DiskANN (QPS) | I/O reduction vs. PageANN |
|---|---|---|---|
| SIFT100M | 1.41× | 3.47× | 37% fewer |
| SPACEV100M | 2.12× | 4.66× | 58% fewer |
| DEEP100M | 1.96× | 3.36× | 58% fewer |

On billion-scale datasets the advantage widens further due to longer search paths and higher I/O contention.

## Quick Demo: SIFT1M

Try LAANN on the SIFT1M benchmark (1M × 128-dim float vectors) to see the performance improvement firsthand.

**Download the dataset** (see [sift1M/README.md](sift1M/README.md)):
```bash
cd sift1M
wget https://huggingface.co/datasets/qbo-odp/sift1m/resolve/main/sift_base.fvecs
wget https://huggingface.co/datasets/qbo-odp/sift1m/resolve/main/sift_query.fvecs
wget https://huggingface.co/datasets/qbo-odp/sift1m/resolve/main/sift_groundtruth.ivecs
```

**Build the index** — data conversion, Vamana graph, LAANN page graph, nav graph, and page reordering in one script:
```bash
bash sift1M/build_laann_sift1m.sh
```

**Search** — sweeps multiple L values to produce a recall–latency curve:
```bash
bash sift1M/search_laann_sift1m.sh
```

See **[sift1M/build_laann_sift1m.sh](sift1M/build_laann_sift1m.sh)** and **[sift1M/search_laann_sift1m.sh](sift1M/search_laann_sift1m.sh)** for full parameter details.

## Credits

LAANN is built on top of [PageANN](https://github.com/Dingyi-Kang/PageANN), which in turn builds on Microsoft Research's DiskANN:
- PageANN repository: https://github.com/Dingyi-Kang/PageANN
- DiskANN repository: https://github.com/microsoft/DiskANN
- Original DiskANN paper: Subramanya et al., "DiskANN: Fast Accurate Billion-point Nearest Neighbor Search on a Single Node", NeurIPS 2019

**Original DiskANN**: Copyright (c) Microsoft Corporation  
**PageANN / LAANN modifications**: Copyright (c) 2025 Dingyi Kang

## Authors

**Dingyi Kang** — University of Texas at Dallas  
**Juncheng Yang** — Harvard University  
**Bingzhe Li** — University of Texas at Dallas

Email: dingyikangosu@gmail.com

## License

MIT License — see [LICENSE](LICENSE) file for details.

This project contains:
- DiskANN components: Copyright (c) Microsoft Corporation
- PageANN / LAANN modifications: Copyright (c) 2025 Dingyi Kang

## Building LAANN

### Prerequisites

**Linux (Ubuntu 20.04+)**:
```bash
sudo apt install make cmake g++ libaio-dev libgoogle-perftools-dev clang-format libboost-all-dev
sudo apt install libmkl-full-dev
```

**Earlier Ubuntu versions**: Install Intel MKL manually from the [oneAPI MKL installer](https://www.intel.com/content/www/us/en/developer/tools/oneapi/onemkl.html).

### Build Instructions

```bash
mkdir build && cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
make -j
```

## Usage

For detailed workflow and command-line instructions, see:
- **[LAANN Usage Guide](workflows/LAANN_usage.md)**: Complete workflow for building and searching LAANN indexes
- **[Paper Experiment Parameters](workflows/Paper%20experiments%20parameters.md)**: Exact parameters to reproduce results from the paper

## Key Tools

### Main Applications

- `build_vamana_disk_index`: Build Vamana vector-level disk index (first step)
- `generate_laann_graph`: Convert Vamana index to LAANN page-graph format with nav-graph construction
- `generate_page_graph`: Convert Vamana index to PageANN page-graph format (baseline)
- `recommend_vamana_graph_degree`: Recommend optimal graph degree parameters for a given memory budget
- `search_disk_index`: Search the LAANN or PageANN index

### Utility Tools

- `build_laann_nav_graph`: Build the lightweight in-memory navigation graph for LAANN
- `compute_groundtruth`: Compute ground truth nearest neighbors for recall evaluation
- `generate_reorder_pq`: Regenerate PQ codes with different compression levels
- `reorder_pages_by_frequency`: Reorder disk pages by access frequency for faster cache warm-up

## Contributing

Contributions are welcome. Please feel free to submit issues or pull requests.

## Acknowledgments

Special thanks to Microsoft Research for open-sourcing DiskANN, and to the PageANN authors, which form the foundation of this work.
