// Lab3.3 app: trace the real GCSANN/LAANN page expansion batches and compute
// NEP/NEGD from the first batch that touches the query's top-R neighbor pages.

#include "common_includes.h"
#include "linux_aligned_file_reader.h"
#include "math_utils.h"
#include "pq_flash_index_laann.h"
#include "program_options_utils.hpp"
#include "utils.h"

#include <boost/program_options.hpp>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace po = boost::program_options;

namespace
{
constexpr uint64_t SECTOR_LEN = 4096;
constexpr int32_t UNREACHABLE_HOP = -1;

template <typename T> void read_pod(std::istream &in, T &value, const std::string &what)
{
    in.read(reinterpret_cast<char *>(&value), sizeof(T));
    if (!in)
    {
        throw std::runtime_error("Failed to read " + what);
    }
}

struct PageGraphMetadata
{
    uint32_t nr = 0;
    uint32_t nc = 0;
    uint64_t num_points = 0;
    uint64_t dim = 0;
    uint64_t medoid_page = 0;
    uint64_t max_node_len = 0;
    uint64_t page_vector_capacity = 0;
    uint64_t num_pages_on_file = 0;
    uint64_t max_page_degree = 0;
    uint64_t vamana_R = 0;
    uint64_t num_pages = 0;
};

PageGraphMetadata read_page_graph_metadata(const std::string &index_file)
{
    std::ifstream in(index_file, std::ios::binary);
    if (!in)
    {
        throw std::runtime_error("Cannot open page graph index: " + index_file);
    }

    PageGraphMetadata md;
    read_pod(in, md.nr, "metadata nr");
    read_pod(in, md.nc, "metadata nc");
    read_pod(in, md.num_points, "num_points");
    read_pod(in, md.dim, "dim");
    read_pod(in, md.medoid_page, "medoid_page");
    read_pod(in, md.max_node_len, "max_node_len");
    read_pod(in, md.page_vector_capacity, "page_vector_capacity");
    read_pod(in, md.num_pages_on_file, "num_pages");
    read_pod(in, md.max_page_degree, "max_page_degree");
    read_pod(in, md.vamana_R, "vamana_R");
    md.num_pages = (md.num_points + md.page_vector_capacity - 1) / md.page_vector_capacity;

    if (md.page_vector_capacity == 0 || md.max_node_len == 0)
    {
        throw std::runtime_error("Invalid page graph metadata.");
    }
    return md;
}

std::vector<std::vector<uint32_t>> load_page_graph_adjacency(const std::string &index_file,
                                                            const PageGraphMetadata &md)
{
    std::ifstream in(index_file, std::ios::binary);
    if (!in)
    {
        throw std::runtime_error("Cannot open page graph index: " + index_file);
    }

    std::vector<std::vector<uint32_t>> graph(md.num_pages);
    std::vector<char> sector(SECTOR_LEN);
    const uint64_t all_vector_space = md.page_vector_capacity * md.max_node_len;
    if (all_vector_space + 2 * sizeof(uint16_t) > SECTOR_LEN)
    {
        throw std::runtime_error("Invalid page layout: vector area exceeds one sector.");
    }

    for (uint64_t page = 0; page < md.num_pages; page++)
    {
        const uint64_t offset = (page + 1) * SECTOR_LEN;
        in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
        if (!in)
        {
            throw std::runtime_error("seekg failed at page " + std::to_string(page));
        }
        in.read(sector.data(), sector.size());
        if (!in)
        {
            throw std::runtime_error("Failed to read sector for page " + std::to_string(page));
        }

        const char *base = sector.data() + all_vector_space;
        uint16_t num_cached = 0;
        uint16_t num_uncached = 0;
        std::memcpy(&num_cached, base, sizeof(uint16_t));
        std::memcpy(&num_uncached, base + sizeof(uint16_t), sizeof(uint16_t));
        const uint32_t total = static_cast<uint32_t>(num_cached) + static_cast<uint32_t>(num_uncached);

        const uint64_t nbr_bytes = static_cast<uint64_t>(total) * sizeof(uint32_t);
        if (all_vector_space + 2 * sizeof(uint16_t) + nbr_bytes > SECTOR_LEN)
        {
            throw std::runtime_error("Invalid neighbor count at page " + std::to_string(page));
        }

        graph[page].reserve(total);
        const char *nbr_ptr = base + 2 * sizeof(uint16_t);
        for (uint32_t i = 0; i < total; i++)
        {
            uint32_t nbr_vid = 0;
            std::memcpy(&nbr_vid, nbr_ptr + static_cast<uint64_t>(i) * sizeof(uint32_t), sizeof(uint32_t));
            const uint32_t nbr_pid = nbr_vid / static_cast<uint32_t>(md.page_vector_capacity);
            if (nbr_pid >= md.num_pages || nbr_pid == page)
            {
                continue;
            }
            graph[page].push_back(nbr_pid);
        }
        std::sort(graph[page].begin(), graph[page].end());
        graph[page].erase(std::unique(graph[page].begin(), graph[page].end()), graph[page].end());

        if ((page + 1) % 500000 == 0)
        {
            std::cout << "[load] pages " << (page + 1) << "/" << md.num_pages << std::endl;
        }
    }

    return graph;
}

std::vector<int32_t> bfs_to_targets(const std::vector<std::vector<uint32_t>> &graph, uint32_t src,
                                    const std::vector<uint32_t> &targets, uint32_t max_depth,
                                    std::vector<uint32_t> &visited_epoch, uint32_t epoch)
{
    std::vector<int32_t> distances(targets.size(), UNREACHABLE_HOP);
    if (targets.empty() || src >= graph.size())
    {
        return distances;
    }

    std::unordered_set<uint32_t> target_set;
    target_set.reserve(targets.size() * 2);
    for (uint32_t target : targets)
    {
        target_set.insert(target);
    }

    std::queue<std::pair<uint32_t, uint32_t>> q;
    visited_epoch[src] = epoch;
    q.emplace(src, 0);
    uint32_t remaining = static_cast<uint32_t>(targets.size());

    while (!q.empty() && remaining > 0)
    {
        auto [cur, depth] = q.front();
        q.pop();
        if (depth >= max_depth)
        {
            continue;
        }

        const uint32_t next_depth = depth + 1;
        for (uint32_t nbr : graph[cur])
        {
            if (nbr >= graph.size() || visited_epoch[nbr] == epoch)
            {
                continue;
            }
            visited_epoch[nbr] = epoch;

            if (target_set.find(nbr) != target_set.end())
            {
                for (size_t i = 0; i < targets.size(); i++)
                {
                    if (targets[i] == nbr && distances[i] == UNREACHABLE_HOP)
                    {
                        distances[i] = static_cast<int32_t>(next_depth);
                        remaining--;
                        break;
                    }
                }
                if (remaining == 0)
                {
                    break;
                }
            }

            if (next_depth < max_depth)
            {
                q.emplace(nbr, next_depth);
            }
        }
    }
    return distances;
}

double percentile(std::vector<double> values, double p)
{
    if (values.empty())
    {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    const double rank = p * static_cast<double>(values.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(rank));
    const size_t hi = static_cast<size_t>(std::ceil(rank));
    if (lo == hi)
    {
        return values[lo];
    }
    const double frac = rank - static_cast<double>(lo);
    return values[lo] * (1.0 - frac) + values[hi] * frac;
}

std::string join_pages(const std::vector<uint32_t> &pages)
{
    std::ostringstream oss;
    for (size_t i = 0; i < pages.size(); i++)
    {
        if (i > 0)
        {
            oss << ";";
        }
        oss << pages[i];
    }
    return oss.str();
}

struct CandidateScore
{
    uint32_t rank = 0;
    uint32_t page_id = 0;
    double avg_hop = 0.0;
    int32_t min_hop = 0;
    int32_t max_hop = 0;
    double median_hop = 0.0;
    uint32_t unreachable_count = 0;
    bool is_nep = false;
};

struct QueryResult
{
    uint32_t query_id = 0;
    uint32_t neighbor_page_count = 0;
    uint32_t first_hit_round = std::numeric_limits<uint32_t>::max();
    uint32_t first_hit_batch_size = 0;
    uint32_t first_hit_neighbor_page_count = 0;
    uint32_t nep_page_id = std::numeric_limits<uint32_t>::max();
    uint32_t nep_batch_rank = 0;
    double negd = 0.0;
    int32_t min_hop = 0;
    int32_t max_hop = 0;
    double median_hop = 0.0;
    uint32_t unreachable_count = 0;
    double unreachable_ratio = 0.0;
    bool found_nep = false;
    std::vector<CandidateScore> candidates;
    std::vector<int32_t> nep_pair_hops;
    std::vector<uint32_t> nep_pair_targets;
};

std::vector<uint32_t> unique_neighbor_pages(const std::vector<uint64_t> &ids, uint32_t page_vector_capacity)
{
    std::vector<uint32_t> pages;
    pages.reserve(ids.size());
    for (uint64_t id : ids)
    {
        uint32_t page = static_cast<uint32_t>(id / page_vector_capacity);
        if (std::find(pages.begin(), pages.end(), page) == pages.end())
        {
            pages.push_back(page);
        }
    }
    std::sort(pages.begin(), pages.end());
    return pages;
}

std::vector<uint32_t> selected_pages_for_round(const diskann::QueryPageExpansionRound &round)
{
    std::vector<uint32_t> pages = round.selected_cached_pages;
    pages.insert(pages.end(), round.selected_disk_pages.begin(), round.selected_disk_pages.end());
    return pages;
}

template <typename T>
int run_lab3_3(const diskann::Metric metric, const std::string &index_path_prefix, const std::string &pq_path_prefix,
               const std::string &query_file, const uint32_t num_threads, const uint32_t k_search,
               const uint32_t l_search, const uint32_t beamwidth, const uint32_t num_pages_to_cache,
               const uint32_t nav_L, uint32_t page_vector_capacity, const uint32_t max_depth,
               const uint32_t unreachable_penalty, const std::string &output_dir, const bool use_pipeline,
               const uint32_t persistence_window_width, const float retset_capacity_ratio,
               const uint32_t stable_rank_threshold, const float beamwidth_spike_ratio, const float beam_decay_ratio)
{
    std::filesystem::create_directories(output_dir);
    std::filesystem::create_directories(output_dir + "/raw");

    T *query = nullptr;
    size_t query_num = 0, query_dim = 0, query_aligned_dim = 0;
    diskann::load_aligned_bin<T>(query_file, query, query_num, query_dim, query_aligned_dim);

    std::vector<std::vector<uint64_t>> result_ids(query_num, std::vector<uint64_t>(k_search));
    std::vector<diskann::QueryPageExpansionTrace> traces(query_num);

    {
        std::shared_ptr<AlignedFileReader> reader = nullptr;
        reader.reset(new LinuxAlignedFileReader());
        std::unique_ptr<diskann::PQFlashIndexLAANN<T, uint32_t>> index(
            new diskann::PQFlashIndexLAANN<T, uint32_t>(reader, metric));

        int load_result = index->load(num_threads, index_path_prefix.c_str(), pq_path_prefix.c_str(), beamwidth);
        if (load_result != 0)
        {
            std::cerr << "Failed to load index." << std::endl;
            diskann::aligned_free(query);
            return -1;
        }
        if (nav_L > 0)
        {
            index->load_nav_neighbors(index_path_prefix.c_str());
        }
        if (num_pages_to_cache > 0)
        {
            index->load_sequential_page_cache(num_pages_to_cache);
        }

        std::cout << "[query] num_queries=" << query_num << " K=" << k_search << " L=" << l_search
                  << " W=" << beamwidth << " T=" << num_threads << std::endl;
        omp_set_num_threads(num_threads);
#pragma omp parallel for schedule(dynamic, 1)
        for (int64_t i = 0; i < static_cast<int64_t>(query_num); i++)
        {
            std::vector<uint64_t> local_ids(k_search);
            std::vector<float> local_dists(k_search);
            diskann::QueryStats stats;
            diskann::QueryPageExpansionTrace trace;
            trace.query_id = static_cast<uint32_t>(i);
            index->laann_search(query + (i * query_aligned_dim), k_search, l_search, local_ids.data(),
                                local_dists.data(), beamwidth, true, use_pipeline, persistence_window_width, nav_L,
                                false, retset_capacity_ratio, stable_rank_threshold, beamwidth_spike_ratio,
                                beam_decay_ratio, &stats, &trace);
            result_ids[i] = std::move(local_ids);
            traces[i] = std::move(trace);
        }
        std::cout << "[query] trace collection finished." << std::endl;
    }

    diskann::aligned_free(query);
    query = nullptr;

    const std::string index_file = index_path_prefix + ".index";
    PageGraphMetadata md = read_page_graph_metadata(index_file);
    if (md.page_vector_capacity != page_vector_capacity)
    {
        std::cerr << "[warn] page_vector_capacity argument " << page_vector_capacity << " differs from index metadata "
                  << md.page_vector_capacity << "; using metadata." << std::endl;
        page_vector_capacity = static_cast<uint32_t>(md.page_vector_capacity);
    }
    std::cout << "[load] page graph: pages=" << md.num_pages << " capacity=" << page_vector_capacity
              << " max_page_degree=" << md.max_page_degree << std::endl;
    auto graph = load_page_graph_adjacency(index_file, md);
    std::cout << "[load] page graph adjacency loaded." << std::endl;

    std::vector<QueryResult> query_results(query_num);
    std::vector<uint32_t> visited_epoch(graph.size(), 0);
    uint32_t epoch = 1;

    std::ofstream batch_csv(output_dir + "/raw/query_expansion_batches.csv");
    batch_csv << "query_id,round_id,look_ahead_mode,convergence_phase,selected_cached_pages_count,"
                 "selected_disk_pages_count,selected_pages_count,selected_neighbor_pages_count,selected_pages\n";

    std::ofstream cand_csv(output_dir + "/raw/query_true_nep_candidates.csv");
    cand_csv << "query_id,candidate_rank_in_first_batch,candidate_page_id,candidate_avg_hop,candidate_min_hop,"
                "candidate_max_hop,candidate_median_hop,candidate_unreachable_count,is_nep\n";

    std::ofstream pair_csv(output_dir + "/raw/true_nep_pair_hops.csv");
    pair_csv << "query_id,nep_page_id,target_page_id,hop\n";

    for (uint32_t qid = 0; qid < query_num; qid++)
    {
        QueryResult qr;
        qr.query_id = qid;
        const auto neighbor_pages = unique_neighbor_pages(result_ids[qid], page_vector_capacity);
        qr.neighbor_page_count = static_cast<uint32_t>(neighbor_pages.size());

        std::unordered_set<uint32_t> neighbor_page_set;
        neighbor_page_set.reserve(neighbor_pages.size() * 2);
        for (uint32_t page : neighbor_pages)
        {
            neighbor_page_set.insert(page);
        }

        std::vector<uint32_t> first_hit_candidates;
        const auto &trace = traces[qid];
        for (const auto &round : trace.rounds)
        {
            auto selected_pages = selected_pages_for_round(round);
            std::vector<uint32_t> selected_neighbor_pages;
            for (uint32_t page : selected_pages)
            {
                if (neighbor_page_set.find(page) != neighbor_page_set.end() &&
                    std::find(selected_neighbor_pages.begin(), selected_neighbor_pages.end(), page) ==
                        selected_neighbor_pages.end())
                {
                    selected_neighbor_pages.push_back(page);
                }
            }

            batch_csv << qid << "," << round.round_id << "," << (round.look_ahead_mode ? 1 : 0) << ","
                      << (round.convergence_phase ? 1 : 0) << "," << round.selected_cached_pages.size() << ","
                      << round.selected_disk_pages.size() << "," << selected_pages.size() << ","
                      << selected_neighbor_pages.size() << ",\"" << join_pages(selected_pages) << "\"\n";

            if (first_hit_candidates.empty() && !selected_neighbor_pages.empty())
            {
                qr.first_hit_round = round.round_id;
                qr.first_hit_batch_size = static_cast<uint32_t>(selected_pages.size());
                qr.first_hit_neighbor_page_count = static_cast<uint32_t>(selected_neighbor_pages.size());
                first_hit_candidates = std::move(selected_neighbor_pages);
            }
        }

        if (neighbor_pages.size() == 1)
        {
            qr.found_nep = true;
            qr.nep_page_id = neighbor_pages[0];
            qr.negd = 0.0;
            qr.first_hit_round = qr.first_hit_round == std::numeric_limits<uint32_t>::max() ? 0 : qr.first_hit_round;
        }
        else if (!first_hit_candidates.empty())
        {
            double best_avg = std::numeric_limits<double>::max();
            size_t best_idx = 0;
            for (size_t cand_rank = 0; cand_rank < first_hit_candidates.size(); cand_rank++)
            {
                const uint32_t cand_page = first_hit_candidates[cand_rank];
                std::vector<uint32_t> targets;
                targets.reserve(neighbor_pages.size() - 1);
                for (uint32_t page : neighbor_pages)
                {
                    if (page != cand_page)
                    {
                        targets.push_back(page);
                    }
                }

                if (++epoch == 0)
                {
                    std::fill(visited_epoch.begin(), visited_epoch.end(), 0);
                    epoch = 1;
                }
                auto hops = bfs_to_targets(graph, cand_page, targets, max_depth, visited_epoch, epoch);
                CandidateScore score;
                score.rank = static_cast<uint32_t>(cand_rank);
                score.page_id = cand_page;

                std::vector<double> finite_hops;
                int64_t sum = 0;
                score.min_hop = std::numeric_limits<int32_t>::max();
                score.max_hop = std::numeric_limits<int32_t>::min();
                for (int32_t hop : hops)
                {
                    const int32_t effective = hop == UNREACHABLE_HOP ? static_cast<int32_t>(unreachable_penalty) : hop;
                    if (hop == UNREACHABLE_HOP)
                    {
                        score.unreachable_count++;
                    }
                    finite_hops.push_back(static_cast<double>(effective));
                    sum += effective;
                    score.min_hop = std::min(score.min_hop, effective);
                    score.max_hop = std::max(score.max_hop, effective);
                }
                score.avg_hop = hops.empty() ? 0.0 : static_cast<double>(sum) / static_cast<double>(hops.size());
                score.median_hop = percentile(finite_hops, 0.5);
                qr.candidates.push_back(score);

                if (score.avg_hop < best_avg)
                {
                    best_avg = score.avg_hop;
                    best_idx = cand_rank;
                }
            }

            qr.found_nep = true;
            qr.candidates[best_idx].is_nep = true;
            const auto &best = qr.candidates[best_idx];
            qr.nep_page_id = best.page_id;
            qr.nep_batch_rank = best.rank;
            qr.negd = best.avg_hop;
            qr.min_hop = best.min_hop;
            qr.max_hop = best.max_hop;
            qr.median_hop = best.median_hop;
            qr.unreachable_count = best.unreachable_count;
            qr.unreachable_ratio =
                neighbor_pages.size() <= 1 ? 0.0 : static_cast<double>(best.unreachable_count) /
                                                    static_cast<double>(neighbor_pages.size() - 1);

            std::vector<uint32_t> targets;
            targets.reserve(neighbor_pages.size() - 1);
            for (uint32_t page : neighbor_pages)
            {
                if (page != qr.nep_page_id)
                {
                    targets.push_back(page);
                }
            }
            if (++epoch == 0)
            {
                std::fill(visited_epoch.begin(), visited_epoch.end(), 0);
                epoch = 1;
            }
            qr.nep_pair_targets = targets;
            qr.nep_pair_hops = bfs_to_targets(graph, qr.nep_page_id, targets, max_depth, visited_epoch, epoch);
        }

        for (const auto &candidate : qr.candidates)
        {
            cand_csv << qid << "," << candidate.rank << "," << candidate.page_id << "," << std::fixed
                     << std::setprecision(8) << candidate.avg_hop << "," << candidate.min_hop << ","
                     << candidate.max_hop << "," << candidate.median_hop << "," << candidate.unreachable_count
                     << "," << (candidate.is_nep ? 1 : 0) << "\n";
        }
        for (size_t i = 0; i < qr.nep_pair_targets.size(); i++)
        {
            pair_csv << qid << "," << qr.nep_page_id << "," << qr.nep_pair_targets[i] << "," << qr.nep_pair_hops[i]
                     << "\n";
        }
        query_results[qid] = std::move(qr);
    }

    std::ofstream per_query(output_dir + "/per_query_true_nep.csv");
    per_query << "query_id,neighbor_page_count,first_hit_round,first_hit_batch_size,first_hit_neighbor_page_count,"
                 "nep_page_id,nep_batch_rank,negd,nep_min_hop,nep_max_hop,nep_median_hop,nep_unreachable_count,"
                 "nep_unreachable_ratio,found_nep\n";
    per_query << std::fixed << std::setprecision(8);

    std::vector<double> negds;
    std::vector<double> first_hit_rounds;
    uint64_t found_count = 0;
    uint64_t unreachable_queries = 0;
    uint64_t total_unreachable_pairs = 0;
    uint64_t total_first_hit_neighbor_pages = 0;
    uint64_t total_neighbor_pages = 0;

    for (const auto &qr : query_results)
    {
        per_query << qr.query_id << "," << qr.neighbor_page_count << "," << qr.first_hit_round << ","
                  << qr.first_hit_batch_size << "," << qr.first_hit_neighbor_page_count << "," << qr.nep_page_id
                  << "," << qr.nep_batch_rank << "," << qr.negd << "," << qr.min_hop << "," << qr.max_hop << ","
                  << qr.median_hop << "," << qr.unreachable_count << "," << qr.unreachable_ratio << ","
                  << (qr.found_nep ? 1 : 0) << "\n";
        total_neighbor_pages += qr.neighbor_page_count;
        if (qr.found_nep)
        {
            found_count++;
            negds.push_back(qr.negd);
            if (qr.first_hit_round != std::numeric_limits<uint32_t>::max())
            {
                first_hit_rounds.push_back(static_cast<double>(qr.first_hit_round));
            }
            total_first_hit_neighbor_pages += qr.first_hit_neighbor_page_count;
            total_unreachable_pairs += qr.unreachable_count;
            if (qr.unreachable_count > 0)
            {
                unreachable_queries++;
            }
        }
    }

    std::ofstream hist(output_dir + "/negd_histogram.csv");
    hist << "negd,count\n";
    std::map<std::string, uint64_t> hist_map;
    for (double v : negds)
    {
        std::ostringstream key;
        key << std::fixed << std::setprecision(4) << v;
        hist_map[key.str()]++;
    }
    for (const auto &kv : hist_map)
    {
        hist << kv.first << "," << kv.second << "\n";
    }

    const double mean_negd = negds.empty() ? 0.0 : std::accumulate(negds.begin(), negds.end(), 0.0) / negds.size();
    const double mean_first_round = first_hit_rounds.empty()
                                        ? 0.0
                                        : std::accumulate(first_hit_rounds.begin(), first_hit_rounds.end(), 0.0) /
                                              first_hit_rounds.size();

    std::ofstream json(output_dir + "/summary.json");
    json << std::fixed << std::setprecision(8);
    json << "{\n";
    json << "  \"query_count\": " << query_num << ",\n";
    json << "  \"found_nep_count\": " << found_count << ",\n";
    json << "  \"K_R\": " << k_search << ",\n";
    json << "  \"L\": " << l_search << ",\n";
    json << "  \"beamwidth\": " << beamwidth << ",\n";
    json << "  \"threads\": " << num_threads << ",\n";
    json << "  \"num_pages_to_cache\": " << num_pages_to_cache << ",\n";
    json << "  \"nav_L\": " << nav_L << ",\n";
    json << "  \"page_vector_capacity\": " << page_vector_capacity << ",\n";
    json << "  \"max_depth\": " << max_depth << ",\n";
    json << "  \"unreachable_penalty\": " << unreachable_penalty << ",\n";
    json << "  \"mean_negd\": " << mean_negd << ",\n";
    json << "  \"median_negd\": " << percentile(negds, 0.5) << ",\n";
    json << "  \"p90_negd\": " << percentile(negds, 0.9) << ",\n";
    json << "  \"p95_negd\": " << percentile(negds, 0.95) << ",\n";
    json << "  \"p99_negd\": " << percentile(negds, 0.99) << ",\n";
    json << "  \"mean_first_hit_round\": " << mean_first_round << ",\n";
    json << "  \"median_first_hit_round\": " << percentile(first_hit_rounds, 0.5) << ",\n";
    json << "  \"mean_first_hit_neighbor_page_count\": "
         << (found_count == 0 ? 0.0 : static_cast<double>(total_first_hit_neighbor_pages) / found_count) << ",\n";
    json << "  \"mean_neighbor_page_count\": " << static_cast<double>(total_neighbor_pages) / query_num << ",\n";
    json << "  \"unreachable_query_count\": " << unreachable_queries << ",\n";
    json << "  \"unreachable_pair_count\": " << total_unreachable_pairs << "\n";
    json << "}\n";

    std::ofstream md_out(output_dir + "/summary.md");
    md_out << "# Lab3.3 GCSANN 真实查询过程 NEP/NEGD 统计\n\n";
    md_out << "- 查询数：" << query_num << "\n";
    md_out << "- 找到 NEP 的查询数：" << found_count << "\n";
    md_out << "- K/R：" << k_search << "\n";
    md_out << "- L：" << l_search << "\n";
    md_out << "- W：" << beamwidth << "\n";
    md_out << "- T：" << num_threads << "\n";
    md_out << "- cached pages：" << num_pages_to_cache << "\n";
    md_out << "- nav_L：" << nav_L << "\n";
    md_out << "- page vector capacity：" << page_vector_capacity << "\n\n";
    md_out << "## NEGD 分布\n\n";
    md_out << "- mean：" << mean_negd << "\n";
    md_out << "- median：" << percentile(negds, 0.5) << "\n";
    md_out << "- P90：" << percentile(negds, 0.9) << "\n";
    md_out << "- P95：" << percentile(negds, 0.95) << "\n";
    md_out << "- P99：" << percentile(negds, 0.99) << "\n";

    return 0;
}

int dispatch(const std::string &data_type, const diskann::Metric metric, const std::string &index_path_prefix,
             const std::string &pq_path_prefix, const std::string &query_file, const uint32_t num_threads,
             const uint32_t k_search, const uint32_t l_search, const uint32_t beamwidth,
             const uint32_t num_pages_to_cache, const uint32_t nav_L, const uint32_t page_vector_capacity,
             const uint32_t max_depth, const uint32_t unreachable_penalty, const std::string &output_dir,
             const bool use_pipeline, const uint32_t persistence_window_width, const float retset_capacity_ratio,
             const uint32_t stable_rank_threshold, const float beamwidth_spike_ratio, const float beam_decay_ratio)
{
    if (data_type == "uint8")
    {
        return run_lab3_3<uint8_t>(metric, index_path_prefix, pq_path_prefix, query_file, num_threads, k_search,
                                   l_search, beamwidth, num_pages_to_cache, nav_L, page_vector_capacity, max_depth,
                                   unreachable_penalty, output_dir, use_pipeline, persistence_window_width,
                                   retset_capacity_ratio, stable_rank_threshold, beamwidth_spike_ratio,
                                   beam_decay_ratio);
    }
    if (data_type == "int8")
    {
        return run_lab3_3<int8_t>(metric, index_path_prefix, pq_path_prefix, query_file, num_threads, k_search,
                                  l_search, beamwidth, num_pages_to_cache, nav_L, page_vector_capacity, max_depth,
                                  unreachable_penalty, output_dir, use_pipeline, persistence_window_width,
                                  retset_capacity_ratio, stable_rank_threshold, beamwidth_spike_ratio,
                                  beam_decay_ratio);
    }
    if (data_type == "float")
    {
        return run_lab3_3<float>(metric, index_path_prefix, pq_path_prefix, query_file, num_threads, k_search,
                                 l_search, beamwidth, num_pages_to_cache, nav_L, page_vector_capacity, max_depth,
                                 unreachable_penalty, output_dir, use_pipeline, persistence_window_width,
                                 retset_capacity_ratio, stable_rank_threshold, beamwidth_spike_ratio, beam_decay_ratio);
    }
    std::cerr << "Unsupported data_type: " << data_type << std::endl;
    return -1;
}

} // namespace

int main(int argc, char **argv)
{
    std::string data_type, dist_fn, index_path_prefix, query_file, output_dir;
    uint32_t num_threads, k_search, l_search, beamwidth, num_pages_to_cache, nav_L, page_vector_capacity, max_depth;
    uint32_t unreachable_penalty, persistence_window_width, stable_rank_threshold;
    bool use_pipeline;
    float retset_capacity_ratio, beamwidth_spike_ratio, beam_decay_ratio;

    po::options_description desc("lab3_3_true_nep_guidance options");
    desc.add_options()("help,h", "Print help");
    desc.add_options()("data_type", po::value<std::string>(&data_type)->required(), "uint8, int8, or float");
    desc.add_options()("dist_fn", po::value<std::string>(&dist_fn)->default_value("l2"), "l2 or mips");
    desc.add_options()("index_path_prefix", po::value<std::string>(&index_path_prefix)->required(), "Index prefix");
    desc.add_options()("query_file", po::value<std::string>(&query_file)->required(), "Query file");
    desc.add_options()("output_dir", po::value<std::string>(&output_dir)->required(), "Output directory");
    desc.add_options()("num_threads,T", po::value<uint32_t>(&num_threads)->default_value(16), "Query threads");
    desc.add_options()("K,K", po::value<uint32_t>(&k_search)->default_value(25), "Top-K/R");
    desc.add_options()("L,L", po::value<uint32_t>(&l_search)->default_value(60), "Search L");
    desc.add_options()("beamwidth,W", po::value<uint32_t>(&beamwidth)->default_value(5), "Beam width");
    desc.add_options()("num_pages_to_cache", po::value<uint32_t>(&num_pages_to_cache)->default_value(0), "Cached pages");
    desc.add_options()("nav_L", po::value<uint32_t>(&nav_L)->default_value(100), "Nav search L");
    desc.add_options()("page_vector_capacity", po::value<uint32_t>(&page_vector_capacity)->default_value(17),
                       "Vectors per page");
    desc.add_options()("max_depth", po::value<uint32_t>(&max_depth)->default_value(8), "BFS max depth");
    desc.add_options()("unreachable_penalty", po::value<uint32_t>(&unreachable_penalty)->default_value(9),
                       "Penalty distance for unreachable target pages");
    desc.add_options()("use_pipeline", po::value<bool>(&use_pipeline)->default_value(true), "Use GCSANN pipeline");
    desc.add_options()("persistence_window_width",
                       po::value<uint32_t>(&persistence_window_width)->default_value(20),
                       "GCSANN persistence window width");
    desc.add_options()("retset_capacity_ratio", po::value<float>(&retset_capacity_ratio)->default_value(2.0f),
                       "GCSANN retset capacity ratio");
    desc.add_options()("stable_rank_threshold", po::value<uint32_t>(&stable_rank_threshold)->default_value(10),
                       "GCSANN stable rank threshold");
    desc.add_options()("beamwidth_spike_ratio", po::value<float>(&beamwidth_spike_ratio)->default_value(0.5f),
                       "GCSANN beamwidth spike ratio");
    desc.add_options()("beam_decay_ratio", po::value<float>(&beam_decay_ratio)->default_value(0.9f),
                       "GCSANN beam decay ratio");

    po::variables_map vm;
    try
    {
        po::store(po::parse_command_line(argc, argv, desc), vm);
        if (vm.count("help"))
        {
            std::cout << desc << std::endl;
            return 0;
        }
        po::notify(vm);
    }
    catch (const std::exception &e)
    {
        std::cerr << e.what() << "\n" << desc << std::endl;
        return -1;
    }

    diskann::Metric metric = diskann::Metric::L2;
    if (dist_fn == "mips")
    {
        metric = diskann::Metric::INNER_PRODUCT;
    }
    else if (dist_fn != "l2")
    {
        std::cerr << "Unsupported dist_fn: " << dist_fn << std::endl;
        return -1;
    }

    return dispatch(data_type, metric, index_path_prefix, index_path_prefix, query_file, num_threads, k_search,
                    l_search, beamwidth, num_pages_to_cache, nav_L, page_vector_capacity, max_depth,
                    unreachable_penalty, output_dir, use_pipeline, persistence_window_width, retset_capacity_ratio,
                    stable_rank_threshold, beamwidth_spike_ratio, beam_decay_ratio);
}
