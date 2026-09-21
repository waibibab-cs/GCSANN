// Lab6.2 app: trace whether deleting the top candidate still lets the
// current round navigate to the top candidate's original page.

#include "common_includes.h"
#include "linux_aligned_file_reader.h"
#include "pq_flash_index_laann.h"
#include "program_options_utils.hpp"
#include "utils.h"

#include <boost/program_options.hpp>
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace po = boost::program_options;

namespace
{

std::string join_pages(const std::vector<uint32_t> &pages)
{
    std::ostringstream oss;
    for (size_t i = 0; i < pages.size(); i++)
    {
        if (i > 0)
            oss << ";";
        oss << pages[i];
    }
    return oss.str();
}

template <typename T>
int run_lab6_2(const diskann::Metric metric, const std::string &index_path_prefix,
               const std::string &pq_path_prefix, const std::string &query_file,
               const uint32_t num_threads, const uint32_t k_search, const uint32_t l_search,
               const uint32_t beamwidth, const uint32_t num_pages_to_cache, const uint32_t nav_L,
               const std::string &output_dir, const bool use_pipeline,
               const uint32_t persistence_window_width, const float retset_capacity_ratio,
               const uint32_t stable_rank_threshold, const float beamwidth_spike_ratio,
               const float beam_decay_ratio)
{
    std::filesystem::create_directories(output_dir);
    std::filesystem::create_directories(output_dir + "/logs");

    T *query = nullptr;
    size_t query_num = 0, query_dim = 0, query_aligned_dim = 0;
    diskann::load_aligned_bin<T>(query_file, query, query_num, query_dim, query_aligned_dim);

    std::vector<diskann::TopDeletePageNavigationTrace> traces(query_num);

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
                  << " W=" << beamwidth << " T=" << num_threads << " cached_pages=" << num_pages_to_cache
                  << " nav_L=" << nav_L << std::endl;

        omp_set_num_threads(num_threads);
#pragma omp parallel for schedule(dynamic, 1)
        for (int64_t i = 0; i < static_cast<int64_t>(query_num); i++)
        {
            std::vector<uint64_t> local_ids(k_search);
            std::vector<float> local_dists(k_search);
            diskann::QueryStats stats;
            diskann::TopDeletePageNavigationTrace trace;
            trace.query_id = static_cast<uint32_t>(i);
            index->laann_search(query + (i * query_aligned_dim), k_search, l_search, local_ids.data(),
                                local_dists.data(), beamwidth, true, use_pipeline, persistence_window_width,
                                nav_L, false, retset_capacity_ratio, stable_rank_threshold,
                                beamwidth_spike_ratio, beam_decay_ratio, &stats, nullptr, nullptr, &trace);
            traces[i] = std::move(trace);
        }
        std::cout << "[query] top-delete page navigation trace collection finished." << std::endl;
    }

    diskann::aligned_free(query);

    const std::string per_round_path = output_dir + "/per_round_top_delete_page_navigation.csv";
    std::ofstream per_round(per_round_path);
    per_round << "query_id,round_id,phase,look_ahead_mode,beam_width,"
                 "top_vector_id,top_page_id,original_selected_count,after_delete_selected_count,"
                 "hit_top_page_after_delete,after_delete_insufficient,"
                 "original_selected_pages,after_delete_selected_pages\n";

    uint64_t total_rounds = 0;
    uint64_t hit_rounds = 0;
    uint64_t insufficient_rounds = 0;
    uint32_t max_round_id = 0;
    uint32_t queries_with_recorded_rounds = 0;

    for (const auto &trace : traces)
    {
        if (!trace.rounds.empty())
        {
            queries_with_recorded_rounds++;
        }
        for (const auto &round : trace.rounds)
        {
            total_rounds++;
            max_round_id = std::max(max_round_id, round.round_id);
            if (round.hit_top_page_after_delete)
            {
                hit_rounds++;
            }
            if (round.after_delete_insufficient)
            {
                insufficient_rounds++;
            }

            per_round << trace.query_id << "," << round.round_id << ","
                      << (round.convergence_phase ? "convergence" : "approach") << ","
                      << (round.look_ahead_mode ? 1 : 0) << "," << round.beam_width << ","
                      << round.top_vector_id << "," << round.top_page_id << ","
                      << round.original_selected_pages.size() << "," << round.after_delete_selected_pages.size() << ","
                      << (round.hit_top_page_after_delete ? 1 : 0) << ","
                      << (round.after_delete_insufficient ? 1 : 0) << ",\""
                      << join_pages(round.original_selected_pages) << "\",\""
                      << join_pages(round.after_delete_selected_pages) << "\"\n";
        }
    }

    const double overall_hit_probability =
        total_rounds == 0 ? 0.0 : static_cast<double>(hit_rounds) / static_cast<double>(total_rounds);
    const double overall_insufficient_ratio =
        total_rounds == 0 ? 0.0 : static_cast<double>(insufficient_rounds) / static_cast<double>(total_rounds);

    std::ofstream json(output_dir + "/summary_raw.json");
    json << std::fixed << std::setprecision(8);
    json << "{\n";
    json << "  \"query_count\": " << query_num << ",\n";
    json << "  \"queries_with_recorded_rounds\": " << queries_with_recorded_rounds << ",\n";
    json << "  \"total_recorded_rounds\": " << total_rounds << ",\n";
    json << "  \"hit_rounds\": " << hit_rounds << ",\n";
    json << "  \"insufficient_after_delete_rounds\": " << insufficient_rounds << ",\n";
    json << "  \"overall_hit_probability\": " << overall_hit_probability << ",\n";
    json << "  \"overall_insufficient_after_delete_ratio\": " << overall_insufficient_ratio << ",\n";
    json << "  \"max_round_id\": " << max_round_id << "\n";
    json << "}\n";

    std::cout << "[done] wrote " << per_round_path << std::endl;
    return 0;
}

int dispatch(const std::string &data_type, const diskann::Metric metric, const std::string &index_path_prefix,
             const std::string &pq_path_prefix, const std::string &query_file, const uint32_t num_threads,
             const uint32_t k_search, const uint32_t l_search, const uint32_t beamwidth,
             const uint32_t num_pages_to_cache, const uint32_t nav_L, const std::string &output_dir,
             const bool use_pipeline, const uint32_t persistence_window_width, const float retset_capacity_ratio,
             const uint32_t stable_rank_threshold, const float beamwidth_spike_ratio, const float beam_decay_ratio)
{
    if (data_type == "uint8")
    {
        return run_lab6_2<uint8_t>(metric, index_path_prefix, pq_path_prefix, query_file, num_threads, k_search,
                                   l_search, beamwidth, num_pages_to_cache, nav_L, output_dir, use_pipeline,
                                   persistence_window_width, retset_capacity_ratio, stable_rank_threshold,
                                   beamwidth_spike_ratio, beam_decay_ratio);
    }
    if (data_type == "int8")
    {
        return run_lab6_2<int8_t>(metric, index_path_prefix, pq_path_prefix, query_file, num_threads, k_search,
                                  l_search, beamwidth, num_pages_to_cache, nav_L, output_dir, use_pipeline,
                                  persistence_window_width, retset_capacity_ratio, stable_rank_threshold,
                                  beamwidth_spike_ratio, beam_decay_ratio);
    }
    if (data_type == "float")
    {
        return run_lab6_2<float>(metric, index_path_prefix, pq_path_prefix, query_file, num_threads, k_search,
                                 l_search, beamwidth, num_pages_to_cache, nav_L, output_dir, use_pipeline,
                                 persistence_window_width, retset_capacity_ratio, stable_rank_threshold,
                                 beamwidth_spike_ratio, beam_decay_ratio);
    }
    std::cerr << "Unsupported data_type: " << data_type << std::endl;
    return -1;
}

} // namespace

int main(int argc, char **argv)
{
    std::string data_type, dist_fn, index_path_prefix, pq_path_prefix, query_file, output_dir;
    uint32_t num_threads, k_search, l_search, beamwidth, num_pages_to_cache, nav_L;
    uint32_t persistence_window_width, stable_rank_threshold;
    float retset_capacity_ratio, beamwidth_spike_ratio, beam_decay_ratio;
    bool use_pipeline;

    po::options_description desc("Lab6.2 top-delete page navigation options");
    desc.add_options()("help,h", "Print information on arguments");
    desc.add_options()("data_type", po::value<std::string>(&data_type)->required(), "uint8/int8/float");
    desc.add_options()("dist_fn", po::value<std::string>(&dist_fn)->default_value("l2"), "l2/mips/cosine");
    desc.add_options()("index_path_prefix", po::value<std::string>(&index_path_prefix)->required(), "Index prefix");
    desc.add_options()("pq_path_prefix", po::value<std::string>(&pq_path_prefix)->default_value(""), "PQ path prefix");
    desc.add_options()("query_file", po::value<std::string>(&query_file)->required(), "Query file");
    desc.add_options()("output_dir", po::value<std::string>(&output_dir)->required(), "Output directory");
    desc.add_options()("num_threads,T", po::value<uint32_t>(&num_threads)->default_value(16), "Threads");
    desc.add_options()("K", po::value<uint32_t>(&k_search)->default_value(10), "Top K");
    desc.add_options()("L", po::value<uint32_t>(&l_search)->default_value(125), "Search L");
    desc.add_options()("beamwidth,W", po::value<uint32_t>(&beamwidth)->default_value(2), "Beam width");
    desc.add_options()("num_pages_to_cache", po::value<uint32_t>(&num_pages_to_cache)->default_value(0),
                       "Sequential page cache count");
    desc.add_options()("nav_L", po::value<uint32_t>(&nav_L)->default_value(125), "Navigation graph L");
    desc.add_options()("use_pipeline", po::value<bool>(&use_pipeline)->default_value(true), "Use pipeline");
    desc.add_options()("persistence_window_width",
                       po::value<uint32_t>(&persistence_window_width)->default_value(0),
                       "Persistence window width");
    desc.add_options()("retset_capacity_ratio", po::value<float>(&retset_capacity_ratio)->default_value(2.0f),
                       "Retset capacity ratio");
    desc.add_options()("stable_rank_threshold", po::value<uint32_t>(&stable_rank_threshold)->default_value(10),
                       "Stable rank threshold");
    desc.add_options()("beamwidth_spike_ratio", po::value<float>(&beamwidth_spike_ratio)->default_value(0.25f),
                       "Convergence beamwidth spike ratio");
    desc.add_options()("beam_decay_ratio", po::value<float>(&beam_decay_ratio)->default_value(0.95f),
                       "Convergence beam decay ratio");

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

    if (pq_path_prefix.empty())
    {
        pq_path_prefix = index_path_prefix;
    }

    diskann::Metric metric;
    if (dist_fn == "l2")
        metric = diskann::Metric::L2;
    else if (dist_fn == "mips")
        metric = diskann::Metric::INNER_PRODUCT;
    else if (dist_fn == "cosine")
        metric = diskann::Metric::COSINE;
    else
    {
        std::cerr << "Unsupported dist_fn: " << dist_fn << std::endl;
        return -1;
    }

    return dispatch(data_type, metric, index_path_prefix, pq_path_prefix, query_file, num_threads, k_search,
                    l_search, beamwidth, num_pages_to_cache, nav_L, output_dir, use_pipeline,
                    persistence_window_width, retset_capacity_ratio, stable_rank_threshold,
                    beamwidth_spike_ratio, beam_decay_ratio);
}
