// Temporary Lab3.2 app: compute Nearest Neighbor Guidance Page (NNGP) and
// Nearest Neighbor Guidance Distance (NNGD) for each query. It reads an
// existing LAANN fsort page graph and Lab3's exported top-R IDs; it does not
// rebuild or modify index files.

#include "common_includes.h"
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
    if (md.num_pages_on_file != md.num_pages)
    {
        std::cerr << "[warn] num_pages in metadata is " << md.num_pages_on_file << ", calculated " << md.num_pages
                  << std::endl;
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
        uint32_t total = static_cast<uint32_t>(num_cached) + static_cast<uint32_t>(num_uncached);

        const uint64_t nbr_bytes = static_cast<uint64_t>(total) * sizeof(uint32_t);
        if (all_vector_space + 2 * sizeof(uint16_t) + nbr_bytes > SECTOR_LEN)
        {
            throw std::runtime_error("Invalid neighbor count at page " + std::to_string(page));
        }

        graph[page].reserve(total);
        const char *nbr_ptr = base + 2 * sizeof(uint16_t);
        uint32_t prev_pid = std::numeric_limits<uint32_t>::max();
        bool has_prev = false;
        for (uint32_t i = 0; i < total; i++)
        {
            uint32_t nbr_vid = 0;
            std::memcpy(&nbr_vid, nbr_ptr + static_cast<uint64_t>(i) * sizeof(uint32_t), sizeof(uint32_t));
            const uint32_t nbr_pid = nbr_vid / static_cast<uint32_t>(md.page_vector_capacity);
            if (nbr_pid >= md.num_pages || nbr_pid == page)
            {
                continue;
            }
            if (!has_prev || nbr_pid != prev_pid)
            {
                graph[page].push_back(nbr_pid);
                prev_pid = nbr_pid;
                has_prev = true;
            }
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

std::vector<std::vector<uint32_t>> load_nav_graph_adjacency(const std::string &nav_graph_file, uint32_t &max_degree,
                                                            uint32_t &nodes_per_page, uint32_t &total_pages)
{
    std::ifstream in(nav_graph_file, std::ios::binary);
    if (!in)
    {
        throw std::runtime_error("Cannot open nav graph index: " + nav_graph_file);
    }

    uint64_t expected_file_size = 0;
    uint32_t num_points = 0;
    uint32_t entry_point = 0;
    uint32_t sampling_interval = 0;
    read_pod(in, expected_file_size, "nav expected_file_size");
    read_pod(in, num_points, "nav num_points");
    read_pod(in, max_degree, "nav max_degree");
    read_pod(in, entry_point, "nav entry_point");
    read_pod(in, sampling_interval, "nav sampling_interval");
    read_pod(in, nodes_per_page, "nav nodes_per_page");
    read_pod(in, total_pages, "nav total_pages");

    std::cout << "[nav_graph] expected_file_size=" << expected_file_size << " num_points=" << num_points
              << " max_degree=" << max_degree << " entry_point=" << entry_point
              << " sampling_interval=" << sampling_interval << " nodes_per_page=" << nodes_per_page
              << " total_pages=" << total_pages << std::endl;

    std::vector<std::vector<uint32_t>> graph(num_points);
    for (uint32_t node = 0; node < num_points; node++)
    {
        uint32_t n_nbrs = 0;
        read_pod(in, n_nbrs, "nav neighbor count");
        if (n_nbrs > max_degree)
        {
            std::cerr << "[warn] nav node " << node << " has " << n_nbrs << " neighbors, max_degree=" << max_degree
                      << std::endl;
        }
        graph[node].resize(n_nbrs);
        in.read(reinterpret_cast<char *>(graph[node].data()), static_cast<size_t>(n_nbrs) * sizeof(uint32_t));
        if (!in)
        {
            throw std::runtime_error("Failed to read nav neighbors for node " + std::to_string(node));
        }
        graph[node].erase(std::remove_if(graph[node].begin(), graph[node].end(),
                                         [num_points, node](uint32_t nbr) { return nbr >= num_points || nbr == node; }),
                          graph[node].end());
        std::sort(graph[node].begin(), graph[node].end());
        graph[node].erase(std::unique(graph[node].begin(), graph[node].end()), graph[node].end());
        if ((node + 1) % 500000 == 0)
        {
            std::cout << "[load-nav] nodes " << (node + 1) << "/" << num_points << std::endl;
        }
    }

    return graph;
}

struct TopIds
{
    uint32_t num_queries = 0;
    uint32_t k = 0;
    std::vector<uint32_t> ids;
};

TopIds load_top_ids(const std::string &top_ids_file)
{
    std::ifstream in(top_ids_file, std::ios::binary);
    if (!in)
    {
        throw std::runtime_error("Cannot open top ids file: " + top_ids_file);
    }

    TopIds top;
    read_pod(in, top.num_queries, "top_ids query count");
    read_pod(in, top.k, "top_ids K");
    if (top.num_queries == 0 || top.k == 0)
    {
        throw std::runtime_error("Invalid top ids header.");
    }
    top.ids.resize(static_cast<size_t>(top.num_queries) * top.k);
    in.read(reinterpret_cast<char *>(top.ids.data()), top.ids.size() * sizeof(uint32_t));
    if (!in)
    {
        throw std::runtime_error("Failed to read top ids payload.");
    }
    return top;
}

std::vector<uint32_t> discovered_pages_for_query(const TopIds &top, uint32_t qid, uint32_t page_vector_capacity)
{
    std::vector<uint32_t> pages;
    pages.reserve(top.k);
    const size_t base = static_cast<size_t>(qid) * top.k;
    for (uint32_t i = 0; i < top.k; i++)
    {
        const uint32_t page = top.ids[base + i] / page_vector_capacity;
        if (std::find(pages.begin(), pages.end(), page) == pages.end())
        {
            pages.push_back(page);
        }
    }
    return pages;
}

std::vector<uint32_t> unique_pages_for_query(const TopIds &top, uint32_t qid, uint32_t page_vector_capacity)
{
    auto pages = discovered_pages_for_query(top, qid, page_vector_capacity);
    std::sort(pages.begin(), pages.end());
    return pages;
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
    for (uint32_t t : targets)
    {
        target_set.insert(t);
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
            if (nbr >= graph.size())
            {
                continue;
            }
            if (visited_epoch[nbr] == epoch)
            {
                continue;
            }
            visited_epoch[nbr] = epoch;

            auto it = target_set.find(nbr);
            if (it != target_set.end())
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

double percentile(std::vector<int32_t> values, double p)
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
        return static_cast<double>(values[lo]);
    }
    const double frac = rank - static_cast<double>(lo);
    return static_cast<double>(values[lo]) * (1.0 - frac) + static_cast<double>(values[hi]) * frac;
}

double percentile_double(std::vector<double> values, double p)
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

struct CandidateScore
{
    uint32_t rank = 0;
    uint32_t page_id = 0;
    double avg_hop = 0.0;
    int32_t min_hop = 0;
    int32_t max_hop = 0;
    double median_hop = 0.0;
    uint32_t unreachable_count = 0;
    std::vector<int32_t> distances;
};
} // namespace

int lab3_1_legacy_main(int argc, char **argv)
{
    std::string top_ids_file, index_path_prefix, output_dir, graph_source;
    uint32_t page_vector_capacity, max_depth;

    po::options_description desc("lab3_1_page_hop_distribution options");
    desc.add_options()("help,h", "Print help");
    desc.add_options()("top_ids_file", po::value<std::string>(&top_ids_file)->required(), "Lab3 top IDs file");
    desc.add_options()("index_path_prefix", po::value<std::string>(&index_path_prefix)->required(),
                       "Existing LAANN fsort index prefix");
    desc.add_options()("output_dir", po::value<std::string>(&output_dir)->required(), "Output directory");
    desc.add_options()("page_vector_capacity", po::value<uint32_t>(&page_vector_capacity)->default_value(17),
                       "Vectors per page");
    desc.add_options()("max_depth", po::value<uint32_t>(&max_depth)->default_value(8), "BFS max depth");
    desc.add_options()("graph_source", po::value<std::string>(&graph_source)->default_value("page_graph"),
                       "page_graph only in this implementation");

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
        std::cerr << e.what() << std::endl;
        std::cout << desc << std::endl;
        return -1;
    }

    if (graph_source != "page_graph" && graph_source != "nav_graph")
    {
        std::cerr << "--graph_source must be page_graph or nav_graph." << std::endl;
        return -1;
    }

    try
    {
        std::filesystem::create_directories(output_dir);
        std::filesystem::create_directories(output_dir + "/raw");

        const std::string index_file = index_path_prefix + ".index";
        auto start_all = std::chrono::high_resolution_clock::now();

        const PageGraphMetadata md = read_page_graph_metadata(index_file);
        std::cout << "[metadata] num_points=" << md.num_points << " dim=" << md.dim
                  << " page_vector_capacity(file)=" << md.page_vector_capacity
                  << " page_vector_capacity(arg)=" << page_vector_capacity << " num_pages=" << md.num_pages
                  << " max_page_degree=" << md.max_page_degree << " max_node_len=" << md.max_node_len << std::endl;

        if (md.page_vector_capacity != page_vector_capacity)
        {
            std::cerr << "[warn] argument page_vector_capacity differs from index metadata; using metadata value."
                      << std::endl;
            page_vector_capacity = static_cast<uint32_t>(md.page_vector_capacity);
        }

        const TopIds top = load_top_ids(top_ids_file);
        std::cout << "[top_ids] queries=" << top.num_queries << " K=" << top.k << std::endl;

        std::vector<std::vector<uint32_t>> graph;
        if (graph_source == "page_graph")
        {
            graph = load_page_graph_adjacency(index_file, md);
            std::cout << "[load] page graph adjacency loaded." << std::endl;
        }
        else
        {
            uint32_t nav_max_degree = 0;
            uint32_t nav_nodes_per_page = 0;
            uint32_t nav_total_pages = 0;
            graph = load_nav_graph_adjacency(index_path_prefix + "_nav_graph.index", nav_max_degree, nav_nodes_per_page,
                                             nav_total_pages);
            std::cout << "[load] nav graph adjacency loaded." << std::endl;
        }

        std::vector<uint64_t> hop_hist(max_depth + 1, 0);
        uint64_t unreachable_count = 0;
        uint64_t total_pairs = 0;
        uint64_t reachable_pairs = 0;
        std::vector<int32_t> all_reachable_hops;
        all_reachable_hops.reserve(static_cast<size_t>(top.num_queries) * top.k * top.k);

        std::ofstream per_query(output_dir + "/per_query_page_hops.csv");
        per_query << "query_id,covered_page_count,num_ordered_pairs,min_hop,max_hop,avg_hop,median_hop,"
                     "unreachable_count,unreachable_ratio\n";
        per_query << std::fixed << std::setprecision(6);

        std::ofstream raw_pairs(output_dir + "/raw/ordered_page_pair_hops.csv");
        raw_pairs << "query_id,src_page,dst_page,hop\n";

        std::vector<uint32_t> visited_epoch(graph.size(), 0);
        uint32_t epoch = 1;

        for (uint32_t qid = 0; qid < top.num_queries; qid++)
        {
            const auto pages = unique_pages_for_query(top, qid, page_vector_capacity);
            const uint64_t ordered_pairs = static_cast<uint64_t>(pages.size()) *
                                           static_cast<uint64_t>(pages.size() > 0 ? pages.size() - 1 : 0);
            total_pairs += ordered_pairs;

            std::vector<int32_t> query_reachable_hops;
            uint64_t query_unreachable = 0;
            query_reachable_hops.reserve(ordered_pairs);

            for (uint32_t src : pages)
            {
                std::vector<uint32_t> targets;
                targets.reserve(pages.size() - 1);
                for (uint32_t dst : pages)
                {
                    if (dst != src)
                    {
                        targets.push_back(dst);
                    }
                }

                if (++epoch == 0)
                {
                    std::fill(visited_epoch.begin(), visited_epoch.end(), 0);
                    epoch = 1;
                }
                const auto distances = bfs_to_targets(graph, src, targets, max_depth, visited_epoch, epoch);
                for (size_t i = 0; i < targets.size(); i++)
                {
                    const int32_t hop = distances[i];
                    raw_pairs << qid << "," << src << "," << targets[i] << "," << hop << "\n";
                    if (hop == UNREACHABLE_HOP)
                    {
                        unreachable_count++;
                        query_unreachable++;
                    }
                    else
                    {
                        hop_hist[static_cast<size_t>(hop)]++;
                        reachable_pairs++;
                        query_reachable_hops.push_back(hop);
                        all_reachable_hops.push_back(hop);
                    }
                }
            }

            int32_t min_hop = 0;
            int32_t max_hop = 0;
            double avg_hop = 0.0;
            double median_hop = 0.0;
            if (!query_reachable_hops.empty())
            {
                min_hop = *std::min_element(query_reachable_hops.begin(), query_reachable_hops.end());
                max_hop = *std::max_element(query_reachable_hops.begin(), query_reachable_hops.end());
                const uint64_t sum = std::accumulate(query_reachable_hops.begin(), query_reachable_hops.end(), uint64_t{0});
                avg_hop = static_cast<double>(sum) / static_cast<double>(query_reachable_hops.size());
                median_hop = percentile(query_reachable_hops, 0.5);
            }

            per_query << qid << "," << pages.size() << "," << ordered_pairs << "," << min_hop << "," << max_hop
                      << "," << avg_hop << "," << median_hop << "," << query_unreachable << ","
                      << (ordered_pairs == 0 ? 0.0 : static_cast<double>(query_unreachable) / ordered_pairs) << "\n";

            if ((qid + 1) % 1000 == 0)
            {
                std::cout << "[progress] queries " << (qid + 1) << "/" << top.num_queries << std::endl;
            }
        }

        std::ofstream hist(output_dir + "/hop_histogram.csv");
        hist << "hop,count,ratio\n";
        hist << std::fixed << std::setprecision(8);
        for (uint32_t h = 1; h <= max_depth; h++)
        {
            if (hop_hist[h] == 0)
            {
                continue;
            }
            hist << h << "," << hop_hist[h] << "," << static_cast<double>(hop_hist[h]) / total_pairs << "\n";
        }
        hist << "-1," << unreachable_count << "," << static_cast<double>(unreachable_count) / total_pairs << "\n";

        const uint64_t reachable_sum = std::accumulate(all_reachable_hops.begin(), all_reachable_hops.end(), uint64_t{0});
        const double mean_hop = all_reachable_hops.empty()
                                    ? 0.0
                                    : static_cast<double>(reachable_sum) / static_cast<double>(all_reachable_hops.size());
        const double median_hop = percentile(all_reachable_hops, 0.5);
        const double p90_hop = percentile(all_reachable_hops, 0.90);
        const double p95_hop = percentile(all_reachable_hops, 0.95);
        const double p99_hop = percentile(all_reachable_hops, 0.99);

        auto end_all = std::chrono::high_resolution_clock::now();
        const std::chrono::duration<double> elapsed = end_all - start_all;

        std::ofstream json(output_dir + "/summary.json");
        json << std::fixed << std::setprecision(8);
        json << "{\n";
        json << "  \"num_queries\": " << top.num_queries << ",\n";
        json << "  \"K_R\": " << top.k << ",\n";
        json << "  \"page_vector_capacity\": " << page_vector_capacity << ",\n";
        json << "  \"graph_source\": \"" << graph_source << "\",\n";
        json << "  \"max_depth\": " << max_depth << ",\n";
        json << "  \"num_pages\": " << md.num_pages << ",\n";
        json << "  \"total_ordered_page_pairs\": " << total_pairs << ",\n";
        json << "  \"reachable_pairs\": " << reachable_pairs << ",\n";
        json << "  \"unreachable_pairs\": " << unreachable_count << ",\n";
        json << "  \"unreachable_ratio\": " << static_cast<double>(unreachable_count) / total_pairs << ",\n";
        json << "  \"mean_hop_reachable_only\": " << mean_hop << ",\n";
        json << "  \"median_hop_reachable_only\": " << median_hop << ",\n";
        json << "  \"p90_hop_reachable_only\": " << p90_hop << ",\n";
        json << "  \"p95_hop_reachable_only\": " << p95_hop << ",\n";
        json << "  \"p99_hop_reachable_only\": " << p99_hop << ",\n";
        json << "  \"elapsed_seconds\": " << elapsed.count() << "\n";
        json << "}\n";

        std::ofstream md_out(output_dir + "/summary.md");
        md_out << "# Lab3.1 GCSANN 近邻页面间跳数分布\n\n";
        md_out << "- 查询数：" << top.num_queries << "\n";
        md_out << "- K/R：" << top.k << "\n";
        md_out << "- page vector capacity：" << page_vector_capacity << "\n";
        md_out << "- graph source：" << graph_source << "\n";
        md_out << "- max_depth：" << max_depth << "\n";
        md_out << "- 页面数：" << md.num_pages << "\n";
        md_out << "- 有序页面对总数：" << total_pairs << "\n";
        md_out << "- 可达页面对：" << reachable_pairs << "\n";
        md_out << "- 不可达或超过 max_depth 页面对：" << unreachable_count << "\n";
        md_out << "- 不可达比例：" << std::fixed << std::setprecision(6)
               << static_cast<double>(unreachable_count) / total_pairs << "\n";
        md_out << "- reachable-only 平均跳数：" << mean_hop << "\n";
        md_out << "- reachable-only 中位跳数：" << median_hop << "\n";
        md_out << "- reachable-only P90：" << p90_hop << "\n";
        md_out << "- reachable-only P95：" << p95_hop << "\n";
        md_out << "- reachable-only P99：" << p99_hop << "\n";
        md_out << "- 总耗时：" << elapsed.count() << " s\n\n";
        md_out << "## 跳数分布\n\n";
        md_out << "| hop | count | ratio |\n";
        md_out << "|---:|---:|---:|\n";
        for (uint32_t h = 1; h <= max_depth; h++)
        {
            if (hop_hist[h] == 0)
            {
                continue;
            }
            md_out << "| " << h << " | " << hop_hist[h] << " | "
                   << static_cast<double>(hop_hist[h]) / total_pairs << " |\n";
        }
        md_out << "| -1 | " << unreachable_count << " | "
               << static_cast<double>(unreachable_count) / total_pairs << " |\n";

        std::cout << "[done] outputs written to " << output_dir << std::endl;
        return 0;
    }
    catch (const std::exception &e)
    {
        std::cerr << "[error] " << e.what() << std::endl;
        return -1;
    }
}

int main(int argc, char **argv)
{
    std::string top_ids_file, index_path_prefix, output_dir, graph_source;
    uint32_t page_vector_capacity = 17;
    uint32_t max_depth = 8;
    uint32_t entry_candidate_count = 4;
    uint32_t unreachable_penalty = 9;

    po::options_description desc("lab3_2_nngp_guidance_distance options");
    desc.add_options()("help,h", "Print help");
    desc.add_options()("top_ids_file", po::value<std::string>(&top_ids_file)->required(), "Lab3 top IDs file");
    desc.add_options()("index_path_prefix", po::value<std::string>(&index_path_prefix)->required(),
                       "Existing LAANN fsort index prefix");
    desc.add_options()("output_dir", po::value<std::string>(&output_dir)->required(), "Output directory");
    desc.add_options()("page_vector_capacity", po::value<uint32_t>(&page_vector_capacity)->default_value(17),
                       "Vectors per page");
    desc.add_options()("entry_candidate_count", po::value<uint32_t>(&entry_candidate_count)->default_value(4),
                       "Number of top-ranked result neighbor pages considered as NNGP candidates; 0 means all");
    desc.add_options()("max_depth", po::value<uint32_t>(&max_depth)->default_value(8), "BFS max depth");
    desc.add_options()("unreachable_penalty", po::value<uint32_t>(&unreachable_penalty)->default_value(9),
                       "Penalty distance used when a target page is unreachable within max_depth");
    desc.add_options()("graph_source", po::value<std::string>(&graph_source)->default_value("page_graph"),
                       "page_graph only in this implementation");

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
        std::cerr << e.what() << std::endl;
        std::cout << desc << std::endl;
        return -1;
    }

    if (graph_source != "page_graph")
    {
        std::cerr << "--graph_source must be page_graph for Lab3.2." << std::endl;
        return -1;
    }

    try
    {
        std::filesystem::create_directories(output_dir);
        std::filesystem::create_directories(output_dir + "/raw");

        const std::string index_file = index_path_prefix + ".index";
        const auto start_all = std::chrono::high_resolution_clock::now();

        PageGraphMetadata md = read_page_graph_metadata(index_file);
        std::cout << "[metadata] num_points=" << md.num_points << " dim=" << md.dim
                  << " page_vector_capacity(file)=" << md.page_vector_capacity
                  << " page_vector_capacity(arg)=" << page_vector_capacity << " num_pages=" << md.num_pages
                  << " max_page_degree=" << md.max_page_degree << " max_node_len=" << md.max_node_len << std::endl;

        if (md.page_vector_capacity != page_vector_capacity)
        {
            std::cerr << "[warn] argument page_vector_capacity differs from index metadata; using metadata value."
                      << std::endl;
            page_vector_capacity = static_cast<uint32_t>(md.page_vector_capacity);
        }

        const TopIds top = load_top_ids(top_ids_file);
        std::cout << "[top_ids] queries=" << top.num_queries << " K=" << top.k << std::endl;
        std::cout << "[config] entry_candidate_count=" << entry_candidate_count << " max_depth=" << max_depth
                  << " unreachable_penalty=" << unreachable_penalty << std::endl;

        auto graph = load_page_graph_adjacency(index_file, md);
        std::cout << "[load] page graph adjacency loaded." << std::endl;

        std::ofstream per_query(output_dir + "/per_query_nngp.csv");
        per_query << "query_id,covered_page_count,candidate_count,nngp_page_id,nngp_first_result_page_rank,nngd,"
                     "nngp_min_hop,nngp_max_hop,nngp_median_hop,nngp_unreachable_count,nngp_unreachable_ratio,"
                     "all_pages_avg_hop\n";
        per_query << std::fixed << std::setprecision(6);

        std::ofstream candidates_out(output_dir + "/raw/query_nngp_candidates.csv");
        candidates_out << "query_id,candidate_rank,candidate_page_id,candidate_avg_hop,candidate_min_hop,"
                          "candidate_max_hop,candidate_median_hop,candidate_unreachable_count,is_nngp\n";
        candidates_out << std::fixed << std::setprecision(6);

        std::ofstream nngp_pairs(output_dir + "/raw/nngp_pair_hops.csv");
        nngp_pairs << "query_id,nngp_page_id,target_page_id,hop\n";

        std::vector<double> nngd_values;
        std::vector<double> all_pages_avg_values;
        std::vector<double> nngp_unreachable_ratios;
        nngd_values.reserve(top.num_queries);
        all_pages_avg_values.reserve(top.num_queries);
        nngp_unreachable_ratios.reserve(top.num_queries);

        std::vector<uint32_t> visited_epoch(graph.size(), 0);
        uint32_t epoch = 1;

        uint64_t total_candidate_pages = 0;
        uint64_t total_nngp_unreachable = 0;
        uint64_t total_nngp_pairs = 0;

        for (uint32_t qid = 0; qid < top.num_queries; qid++)
        {
            const auto discovered_pages = discovered_pages_for_query(top, qid, page_vector_capacity);
            const uint32_t covered_page_count = static_cast<uint32_t>(discovered_pages.size());
            uint32_t actual_candidate_count = covered_page_count;
            if (entry_candidate_count > 0)
            {
                actual_candidate_count = std::min(entry_candidate_count, covered_page_count);
            }
            total_candidate_pages += actual_candidate_count;

            std::vector<CandidateScore> scores;
            scores.reserve(actual_candidate_count);
            double all_pages_sum = 0.0;
            uint64_t all_pages_count = 0;

            for (uint32_t cand_rank = 0; cand_rank < actual_candidate_count; cand_rank++)
            {
                const uint32_t cand_page = discovered_pages[cand_rank];
                std::vector<uint32_t> targets;
                targets.reserve(covered_page_count > 0 ? covered_page_count - 1 : 0);
                for (uint32_t page : discovered_pages)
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
                auto distances = bfs_to_targets(graph, cand_page, targets, max_depth, visited_epoch, epoch);

                CandidateScore score;
                score.rank = cand_rank;
                score.page_id = cand_page;
                score.distances = distances;
                score.unreachable_count = 0;

                std::vector<int32_t> reachable;
                reachable.reserve(distances.size());
                uint64_t penalized_sum = 0;
                for (int32_t hop : distances)
                {
                    if (hop == UNREACHABLE_HOP)
                    {
                        score.unreachable_count++;
                        penalized_sum += unreachable_penalty;
                    }
                    else
                    {
                        reachable.push_back(hop);
                        penalized_sum += static_cast<uint64_t>(hop);
                    }
                }

                if (distances.empty())
                {
                    score.avg_hop = 0.0;
                    score.min_hop = 0;
                    score.max_hop = 0;
                    score.median_hop = 0.0;
                }
                else
                {
                    score.avg_hop = static_cast<double>(penalized_sum) / static_cast<double>(distances.size());
                    score.min_hop = reachable.empty() ? UNREACHABLE_HOP : *std::min_element(reachable.begin(), reachable.end());
                    score.max_hop = reachable.empty() ? UNREACHABLE_HOP : *std::max_element(reachable.begin(), reachable.end());
                    score.median_hop = percentile(reachable, 0.5);
                }

                for (int32_t hop : distances)
                {
                    all_pages_sum += (hop == UNREACHABLE_HOP) ? static_cast<double>(unreachable_penalty)
                                                              : static_cast<double>(hop);
                    all_pages_count++;
                }

                scores.push_back(std::move(score));
            }

            size_t best_idx = 0;
            for (size_t i = 1; i < scores.size(); i++)
            {
                if (scores[i].avg_hop < scores[best_idx].avg_hop)
                {
                    best_idx = i;
                }
            }

            const CandidateScore &best = scores.empty() ? CandidateScore{} : scores[best_idx];
            const double nngp_unreachable_ratio =
                best.distances.empty() ? 0.0 : static_cast<double>(best.unreachable_count) / best.distances.size();
            const double all_pages_avg_hop =
                all_pages_count == 0 ? 0.0 : all_pages_sum / static_cast<double>(all_pages_count);

            nngd_values.push_back(best.avg_hop);
            all_pages_avg_values.push_back(all_pages_avg_hop);
            nngp_unreachable_ratios.push_back(nngp_unreachable_ratio);
            total_nngp_unreachable += best.unreachable_count;
            total_nngp_pairs += best.distances.size();

            per_query << qid << "," << covered_page_count << "," << actual_candidate_count << "," << best.page_id
                      << "," << best.rank << "," << best.avg_hop << "," << best.min_hop << "," << best.max_hop
                      << "," << best.median_hop << "," << best.unreachable_count << "," << nngp_unreachable_ratio
                      << "," << all_pages_avg_hop << "\n";

            for (const auto &score : scores)
            {
                candidates_out << qid << "," << score.rank << "," << score.page_id << "," << score.avg_hop
                               << "," << score.min_hop << "," << score.max_hop << "," << score.median_hop << ","
                               << score.unreachable_count << "," << (score.rank == best.rank ? 1 : 0) << "\n";
            }

            for (size_t i = 0; i < best.distances.size(); i++)
            {
                uint32_t target_index = 0;
                for (uint32_t page : discovered_pages)
                {
                    if (page == best.page_id)
                    {
                        continue;
                    }
                    if (target_index == i)
                    {
                        nngp_pairs << qid << "," << best.page_id << "," << page << "," << best.distances[i] << "\n";
                        break;
                    }
                    target_index++;
                }
            }

            if ((qid + 1) % 1000 == 0)
            {
                std::cout << "[progress] queries " << (qid + 1) << "/" << top.num_queries << std::endl;
            }
        }

        const auto end_all = std::chrono::high_resolution_clock::now();
        const std::chrono::duration<double> elapsed = end_all - start_all;

        const double mean_nngd = nngd_values.empty()
                                     ? 0.0
                                     : std::accumulate(nngd_values.begin(), nngd_values.end(), 0.0) / nngd_values.size();
        const double median_nngd = percentile_double(nngd_values, 0.5);
        const double p90_nngd = percentile_double(nngd_values, 0.90);
        const double p95_nngd = percentile_double(nngd_values, 0.95);
        const double p99_nngd = percentile_double(nngd_values, 0.99);
        const double mean_all_pages_avg =
            all_pages_avg_values.empty()
                ? 0.0
                : std::accumulate(all_pages_avg_values.begin(), all_pages_avg_values.end(), 0.0) /
                      all_pages_avg_values.size();
        const double median_all_pages_avg = percentile_double(all_pages_avg_values, 0.5);
        const double mean_nngp_unreachable_ratio =
            nngp_unreachable_ratios.empty()
                ? 0.0
                : std::accumulate(nngp_unreachable_ratios.begin(), nngp_unreachable_ratios.end(), 0.0) /
                      nngp_unreachable_ratios.size();

        std::ofstream hist(output_dir + "/nngd_histogram.csv");
        hist << "nngd_bucket,count,ratio\n";
        hist << std::fixed << std::setprecision(8);
        const double bucket_width = 0.005;
        std::map<double, uint64_t> buckets;
        for (double nngd : nngd_values)
        {
            const double bucket = std::round(nngd / bucket_width) * bucket_width;
            buckets[bucket]++;
        }
        for (const auto &[bucket, count] : buckets)
        {
            hist << bucket << "," << count << "," << static_cast<double>(count) / nngd_values.size() << "\n";
        }

        std::ofstream json(output_dir + "/summary.json");
        json << std::fixed << std::setprecision(8);
        json << "{\n";
        json << "  \"dataset\": \"sift100m\",\n";
        json << "  \"num_queries\": " << top.num_queries << ",\n";
        json << "  \"K_R\": " << top.k << ",\n";
        json << "  \"page_vector_capacity\": " << page_vector_capacity << ",\n";
        json << "  \"entry_candidate_count\": " << entry_candidate_count << ",\n";
        json << "  \"max_depth\": " << max_depth << ",\n";
        json << "  \"unreachable_penalty\": " << unreachable_penalty << ",\n";
        json << "  \"num_pages\": " << md.num_pages << ",\n";
        json << "  \"mean_nngd\": " << mean_nngd << ",\n";
        json << "  \"median_nngd\": " << median_nngd << ",\n";
        json << "  \"p90_nngd\": " << p90_nngd << ",\n";
        json << "  \"p95_nngd\": " << p95_nngd << ",\n";
        json << "  \"p99_nngd\": " << p99_nngd << ",\n";
        json << "  \"mean_all_pages_avg_hop\": " << mean_all_pages_avg << ",\n";
        json << "  \"median_all_pages_avg_hop\": " << median_all_pages_avg << ",\n";
        json << "  \"mean_nngp_unreachable_ratio\": " << mean_nngp_unreachable_ratio << ",\n";
        json << "  \"total_nngp_pairs\": " << total_nngp_pairs << ",\n";
        json << "  \"total_nngp_unreachable\": " << total_nngp_unreachable << ",\n";
        json << "  \"mean_candidate_count\": "
             << static_cast<double>(total_candidate_pages) / static_cast<double>(top.num_queries) << ",\n";
        json << "  \"elapsed_seconds\": " << elapsed.count() << "\n";
        json << "}\n";

        std::ofstream md_out(output_dir + "/summary.md");
        md_out << "# Lab3.2 GCSANN 查询最近近邻引导跳数\n\n";
        md_out << "- 查询数：" << top.num_queries << "\n";
        md_out << "- K/R：" << top.k << "\n";
        md_out << "- page vector capacity：" << page_vector_capacity << "\n";
        md_out << "- entry_candidate_count：" << entry_candidate_count << "\n";
        md_out << "- max_depth：" << max_depth << "\n";
        md_out << "- unreachable_penalty：" << unreachable_penalty << "\n";
        md_out << "- 页面数：" << md.num_pages << "\n";
        md_out << "- NNGD 平均值：" << mean_nngd << "\n";
        md_out << "- NNGD 中位数：" << median_nngd << "\n";
        md_out << "- NNGD P90：" << p90_nngd << "\n";
        md_out << "- NNGD P95：" << p95_nngd << "\n";
        md_out << "- NNGD P99：" << p99_nngd << "\n";
        md_out << "- 对照：近邻页面全体平均互通跳数 mean：" << mean_all_pages_avg << "\n";
        md_out << "- 对照：近邻页面全体平均互通跳数 median：" << median_all_pages_avg << "\n";
        md_out << "- NNGP 不可达平均比例：" << mean_nngp_unreachable_ratio << "\n";
        md_out << "- 总耗时：" << elapsed.count() << " s\n\n";
        md_out << "## 图像文件\n\n";
        md_out << "- `figure_nngd_query_distribution.png`\n";

        std::cout << "[done] outputs written to " << output_dir << std::endl;
        return 0;
    }
    catch (const std::exception &e)
    {
        std::cerr << "[error] " << e.what() << std::endl;
        return -1;
    }
}
