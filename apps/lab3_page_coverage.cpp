// Temporary Lab3 app: query an existing GCSANN/LAANN fsort index and summarize
// top-R neighbor page coverage. This app is intentionally narrow in scope.

#include "common_includes.h"
#include "linux_aligned_file_reader.h"
#include "math_utils.h"
#include "pq_flash_index_laann.h"
#include "program_options_utils.hpp"
#include "utils.h"

#include <boost/program_options.hpp>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <unordered_map>

namespace po = boost::program_options;

template <typename T>
int run_lab3(const diskann::Metric metric, const std::string &index_path_prefix, const std::string &pq_path_prefix,
             const std::string &query_file, const uint32_t num_threads, const uint32_t k_search,
             const uint32_t l_search, const uint32_t beamwidth, const uint32_t num_pages_to_cache,
             const uint32_t nav_L, const uint32_t page_vector_capacity, const std::string &output_dir,
             const bool use_pipeline, const uint32_t persistence_window_width, const float retset_capacity_ratio,
             const uint32_t stable_rank_threshold, const float beamwidth_spike_ratio, const float beam_decay_ratio)
{
    if (k_search == 0 || page_vector_capacity == 0)
    {
        std::cerr << "K and page_vector_capacity must be positive." << std::endl;
        return -1;
    }
    if (l_search < k_search)
    {
        std::cerr << "L must be >= K." << std::endl;
        return -1;
    }

    std::filesystem::create_directories(output_dir);
    std::filesystem::create_directories(output_dir + "/raw");

    std::shared_ptr<AlignedFileReader> reader = nullptr;
    reader.reset(new LinuxAlignedFileReader());
    std::unique_ptr<diskann::PQFlashIndexLAANN<T, uint32_t>> index(
        new diskann::PQFlashIndexLAANN<T, uint32_t>(reader, metric));

    int load_result = index->load(num_threads, index_path_prefix.c_str(), pq_path_prefix.c_str(), beamwidth);
    if (load_result != 0)
    {
        std::cerr << "Failed to load index." << std::endl;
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

    T *query = nullptr;
    size_t query_num = 0, query_dim = 0, query_aligned_dim = 0;
    diskann::load_aligned_bin<T>(query_file, query, query_num, query_dim, query_aligned_dim);

    std::vector<uint64_t> result_ids_64(query_num * k_search);
    std::vector<float> result_dists(query_num * k_search);
    std::vector<uint32_t> max_page_count(query_num, 0);
    std::vector<uint32_t> covered_page_count(query_num, 0);

    omp_set_num_threads(num_threads);
    auto start = std::chrono::high_resolution_clock::now();
#pragma omp parallel for schedule(dynamic, 1)
    for (int64_t i = 0; i < static_cast<int64_t>(query_num); i++)
    {
        std::vector<uint64_t> local_ids(k_search);
        std::vector<float> local_dists(k_search);
        diskann::QueryStats stats;
        index->laann_search(query + (i * query_aligned_dim), k_search, l_search, local_ids.data(), local_dists.data(),
                            beamwidth, true, use_pipeline, persistence_window_width, nav_L, false,
                            retset_capacity_ratio, stable_rank_threshold, beamwidth_spike_ratio, beam_decay_ratio, &stats);

        std::unordered_map<uint64_t, uint32_t> page_freq;
        page_freq.reserve(k_search);
        for (uint32_t j = 0; j < k_search; j++)
        {
            const uint64_t id = local_ids[j];
            result_ids_64[i * k_search + j] = id;
            result_dists[i * k_search + j] = local_dists[j];
            const uint64_t page_id = id / page_vector_capacity;
            page_freq[page_id]++;
        }

        uint32_t local_max = 0;
        for (const auto &kv : page_freq)
        {
            local_max = std::max(local_max, kv.second);
        }
        max_page_count[i] = local_max;
        covered_page_count[i] = static_cast<uint32_t>(page_freq.size());
    }
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end - start;

    std::vector<uint32_t> result_ids_32(result_ids_64.size());
    diskann::convert_types<uint64_t, uint32_t>(result_ids_64.data(), result_ids_32.data(), query_num, k_search);

    const std::string top_ids_file = output_dir + "/raw/top25_ids_uint32.bin";
    {
        std::ofstream out(top_ids_file, std::ios::binary);
        uint32_t n = static_cast<uint32_t>(query_num);
        uint32_t k = k_search;
        out.write(reinterpret_cast<const char *>(&n), sizeof(uint32_t));
        out.write(reinterpret_cast<const char *>(&k), sizeof(uint32_t));
        out.write(reinterpret_cast<const char *>(result_ids_32.data()), result_ids_32.size() * sizeof(uint32_t));
    }

    std::vector<uint64_t> ratio_hist(k_search + 1, 0);
    std::vector<uint64_t> page_count_hist(k_search + 1, 0);
    uint64_t over50 = 0;
    uint64_t over60 = 0;

    const std::string per_query_file = output_dir + "/per_query_page_coverage.csv";
    {
        std::ofstream csv(per_query_file);
        csv << "query_id,max_page_count,max_page_coverage_ratio,covered_page_count\n";
        csv << std::fixed << std::setprecision(6);
        for (size_t i = 0; i < query_num; i++)
        {
            const double ratio = static_cast<double>(max_page_count[i]) / static_cast<double>(k_search);
            csv << i << "," << max_page_count[i] << "," << ratio << "," << covered_page_count[i] << "\n";
            ratio_hist[max_page_count[i]]++;
            if (covered_page_count[i] <= k_search)
            {
                page_count_hist[covered_page_count[i]]++;
            }
            if (ratio > 0.50)
            {
                over50++;
            }
            if (ratio > 0.60)
            {
                over60++;
            }
        }
    }

    {
        std::ofstream csv(output_dir + "/coverage_ratio_histogram.csv");
        csv << "max_page_count,max_page_coverage_ratio,count,ratio\n";
        csv << std::fixed << std::setprecision(6);
        for (uint32_t c = 1; c <= k_search; c++)
        {
            if (ratio_hist[c] == 0)
            {
                continue;
            }
            csv << c << "," << static_cast<double>(c) / k_search << "," << ratio_hist[c] << ","
                << static_cast<double>(ratio_hist[c]) / query_num << "\n";
        }
    }

    {
        std::ofstream csv(output_dir + "/page_count_histogram.csv");
        csv << "covered_page_count,count,ratio\n";
        csv << std::fixed << std::setprecision(6);
        for (uint32_t c = 1; c <= k_search; c++)
        {
            if (page_count_hist[c] == 0)
            {
                continue;
            }
            csv << c << "," << page_count_hist[c] << "," << static_cast<double>(page_count_hist[c]) / query_num << "\n";
        }
    }

    {
        std::ofstream json(output_dir + "/summary.json");
        json << std::fixed << std::setprecision(6);
        json << "{\n";
        json << "  \"num_queries\": " << query_num << ",\n";
        json << "  \"K_R\": " << k_search << ",\n";
        json << "  \"L\": " << l_search << ",\n";
        json << "  \"beamwidth\": " << beamwidth << ",\n";
        json << "  \"threads\": " << num_threads << ",\n";
        json << "  \"nav_L\": " << nav_L << ",\n";
        json << "  \"num_pages_to_cache\": " << num_pages_to_cache << ",\n";
        json << "  \"page_vector_capacity\": " << page_vector_capacity << ",\n";
        json << "  \"elapsed_seconds\": " << elapsed.count() << ",\n";
        json << "  \"over_50_count\": " << over50 << ",\n";
        json << "  \"over_50_ratio\": " << static_cast<double>(over50) / query_num << ",\n";
        json << "  \"over_60_count\": " << over60 << ",\n";
        json << "  \"over_60_ratio\": " << static_cast<double>(over60) / query_num << "\n";
        json << "}\n";
    }

    {
        std::ofstream md(output_dir + "/summary.md");
        md << "# Lab3 GCSANN 近邻页面覆盖率统计\n\n";
        md << "- 查询数：" << query_num << "\n";
        md << "- K/R：" << k_search << "\n";
        md << "- L：" << l_search << "\n";
        md << "- W：" << beamwidth << "\n";
        md << "- T：" << num_threads << "\n";
        md << "- nav_L：" << nav_L << "\n";
        md << "- cached pages：" << num_pages_to_cache << "\n";
        md << "- page vector capacity：" << page_vector_capacity << "\n";
        md << "- 查询耗时：" << elapsed.count() << " s\n\n";
        md << "## 阈值统计\n\n";
        md << "| 条件 | 查询数 | 占比 |\n";
        md << "|---|---:|---:|\n";
        md << "| 近邻最大页面覆盖率 > 50% | " << over50 << " | " << std::fixed << std::setprecision(6)
           << static_cast<double>(over50) / query_num << " |\n";
        md << "| 近邻最大页面覆盖率 > 60% | " << over60 << " | " << std::fixed << std::setprecision(6)
           << static_cast<double>(over60) / query_num << " |\n";
    }

    diskann::aligned_free(query);
    diskann::cout << "Lab3 page coverage completed in " << elapsed.count() << " seconds." << std::endl;
    diskann::cout << "Output directory: " << output_dir << std::endl;
    return 0;
}

int main(int argc, char **argv)
{
    std::string data_type, dist_fn, index_path_prefix, pq_path_prefix, query_file, output_dir;
    uint32_t num_threads, K, L, W, num_pages_to_cache, nav_L, page_vector_capacity;
    bool use_pipeline;
    uint32_t persistence_window_width, stable_rank_threshold;
    float retset_capacity_ratio, beamwidth_spike_ratio, beam_decay_ratio;

    po::options_description desc("lab3_page_coverage options");
    desc.add_options()("help,h", "Print help");
    desc.add_options()("data_type", po::value<std::string>(&data_type)->required(), "uint8/int8/float");
    desc.add_options()("dist_fn", po::value<std::string>(&dist_fn)->required(), "l2/mips/cosine");
    desc.add_options()("index_path_prefix", po::value<std::string>(&index_path_prefix)->required(), "Existing fsort index prefix");
    desc.add_options()("pq_path_prefix", po::value<std::string>(&pq_path_prefix)->default_value(""), "Optional PQ prefix");
    desc.add_options()("query_file", po::value<std::string>(&query_file)->required(), "Query xbin file");
    desc.add_options()("output_dir", po::value<std::string>(&output_dir)->required(), "Output directory");
    desc.add_options()("K,K", po::value<uint32_t>(&K)->default_value(25), "Top-R/K neighbors");
    desc.add_options()("L,L", po::value<uint32_t>(&L)->default_value(60), "Search list size");
    desc.add_options()("W,W", po::value<uint32_t>(&W)->default_value(5), "Beam width");
    desc.add_options()("T,T", po::value<uint32_t>(&num_threads)->default_value(16), "Threads");
    desc.add_options()("num_pages_to_cache", po::value<uint32_t>(&num_pages_to_cache)->default_value(359170), "Cached pages");
    desc.add_options()("nav_L", po::value<uint32_t>(&nav_L)->default_value(100), "Navigation search depth");
    desc.add_options()("page_vector_capacity", po::value<uint32_t>(&page_vector_capacity)->default_value(17), "Vectors per page");
    desc.add_options()("use_pipeline", po::value<bool>(&use_pipeline)->default_value(true), "Use LAANN pipeline");
    desc.add_options()("persistence_window_width", po::value<uint32_t>(&persistence_window_width)->default_value(0), "Persistence window");
    desc.add_options()("retset_capacity_ratio", po::value<float>(&retset_capacity_ratio)->default_value(2.0f), "Retset capacity ratio");
    desc.add_options()("stable_rank_threshold", po::value<uint32_t>(&stable_rank_threshold)->default_value(10), "Stable rank threshold");
    desc.add_options()("beamwidth_spike_ratio", po::value<float>(&beamwidth_spike_ratio)->default_value(0.25f), "Beamwidth spike ratio");
    desc.add_options()("beam_decay_ratio", po::value<float>(&beam_decay_ratio)->default_value(0.95f), "Beam decay ratio");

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

    diskann::Metric metric;
    if (dist_fn == "l2")
    {
        metric = diskann::Metric::L2;
    }
    else if (dist_fn == "mips")
    {
        metric = diskann::Metric::INNER_PRODUCT;
    }
    else if (dist_fn == "cosine")
    {
        metric = diskann::Metric::COSINE;
    }
    else
    {
        std::cerr << "Unsupported dist_fn: " << dist_fn << std::endl;
        return -1;
    }

    if (data_type == "uint8")
    {
        return run_lab3<uint8_t>(metric, index_path_prefix, pq_path_prefix, query_file, num_threads, K, L, W,
                                 num_pages_to_cache, nav_L, page_vector_capacity, output_dir, use_pipeline,
                                 persistence_window_width, retset_capacity_ratio, stable_rank_threshold,
                                 beamwidth_spike_ratio, beam_decay_ratio);
    }
    if (data_type == "int8")
    {
        return run_lab3<int8_t>(metric, index_path_prefix, pq_path_prefix, query_file, num_threads, K, L, W,
                                num_pages_to_cache, nav_L, page_vector_capacity, output_dir, use_pipeline,
                                persistence_window_width, retset_capacity_ratio, stable_rank_threshold,
                                beamwidth_spike_ratio, beam_decay_ratio);
    }
    if (data_type == "float")
    {
        return run_lab3<float>(metric, index_path_prefix, pq_path_prefix, query_file, num_threads, K, L, W,
                               num_pages_to_cache, nav_L, page_vector_capacity, output_dir, use_pipeline,
                               persistence_window_width, retset_capacity_ratio, stable_rank_threshold,
                               beamwidth_spike_ratio, beam_decay_ratio);
    }

    std::cerr << "Unsupported data_type: " << data_type << std::endl;
    return -1;
}
