#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <list>
#include <sstream>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#ifdef USE_OPENMP
#include <omp.h>
#endif

using Clock = std::chrono::steady_clock;


enum class ContainerType { Vector, List };
enum class OperationType { Intersection, Difference, SymmetricDifference };

struct Options {
    ContainerType container = ContainerType::Vector;
    OperationType operation = OperationType::Intersection;
    std::size_t size = 1'000'000;
    std::size_t threads = 4;
    int overlap_percent = 50;
};

struct OperationOutput {
    std::size_t count{};
    long long checksum{};
};

struct RunResult {
    std::string mode;
    std::size_t result_count{};
    long long checksum{};
    double time_ms{};
};

struct BenchmarkResult {
    std::string container;
    std::string operation;
    std::size_t size{};
    std::size_t threads{};
    int overlap_percent{};
    std::vector<RunResult> results;
};

template <typename It>
struct Range {
    It first;
    It last;
};

template <typename ItA, typename ItB>
struct PairRange {
    Range<ItA> a;
    Range<ItB> b;
};

class CountingOutputIterator {
public:
    using iterator_category = std::output_iterator_tag;
    using difference_type = std::ptrdiff_t;
    using value_type = void;
    using pointer = void;
    using reference = void;

    explicit CountingOutputIterator(OperationOutput* sink) : sink_(sink) {}

    CountingOutputIterator& operator=(int value) {
        if (sink_) {
            ++sink_->count;
            sink_->checksum += static_cast<long long>(value);
        }
        return *this;
    }

    CountingOutputIterator& operator*() { return *this; }
    CountingOutputIterator& operator++() { return *this; }
    CountingOutputIterator operator++(int) { return *this; }

private:
    OperationOutput* sink_{};
};

static std::string json_escape(const std::string& s) {
    std::ostringstream out;
    for (char c : s) {
        switch (c) {
            case '"': out << "\\\""; break;
            case '\\': out << "\\\\"; break;
            case '\b': out << "\\b"; break;
            case '\f': out << "\\f"; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    out << "\\u"
                        << std::hex << std::setw(4) << std::setfill('0')
                        << static_cast<int>(static_cast<unsigned char>(c))
                        << std::dec;
                } else {
                    out << c;
                }
        }
    }
    return out.str();
}

static bool parse_size_t_value(const std::string& text, std::size_t& out) {
    try {
        out = static_cast<std::size_t>(std::stoull(text));
        return true;
    } catch (...) {
        return false;
    }
}

static bool parse_int_value(const std::string& text, int& out) {
    try {
        out = std::stoi(text);
        return true;
    } catch (...) {
        return false;
    }
}

static std::string operation_to_string(OperationType op) {
    switch (op) {
        case OperationType::Intersection: return "set_intersection";
        case OperationType::Difference: return "set_difference";
        case OperationType::SymmetricDifference: return "set_symmetric_difference";
    }
    return "set_intersection";
}

static Options parse_args(int argc, char** argv) {
    Options opt;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];

        auto take_value = [&](std::string& out) -> bool {
            if (i + 1 < argc) {
                out = argv[++i];
                return true;
            }
            return false;
        };

        if (arg == "--container") {
            std::string v;
            if (take_value(v)) {
                if (v == "vector") opt.container = ContainerType::Vector;
                else if (v == "list") opt.container = ContainerType::List;
            }
        } else if (arg == "--operation" || arg == "--algorithm") {
            std::string v;
            if (take_value(v)) {
                if (v == "set_intersection" || v == "intersection") {
                    opt.operation = OperationType::Intersection;
                } else if (v == "set_difference" || v == "difference") {
                    opt.operation = OperationType::Difference;
                } else if (v == "set_symmetric_difference" ||
                           v == "set_simmetric_difference" ||
                           v == "symmetric_difference" ||
                           v == "simmetric_difference") {
                    opt.operation = OperationType::SymmetricDifference;
                }
            }
        } else if (arg == "--size") {
            std::string v;
            if (take_value(v)) (void)parse_size_t_value(v, opt.size);
        } else if (arg == "--threads") {
            std::string v;
            if (take_value(v)) (void)parse_size_t_value(v, opt.threads);
        } else if (arg == "--overlap") {
            std::string v;
            if (take_value(v)) (void)parse_int_value(v, opt.overlap_percent);
        }
    }

    if (opt.threads < 4) opt.threads = 4;
    if (opt.size == 0) opt.size = 1;
    if (opt.overlap_percent < 0) opt.overlap_percent = 0;
    if (opt.overlap_percent > 100) opt.overlap_percent = 100;

    return opt;
}

template <typename Container>
void reserve_if_vector(Container& c, std::size_t size) {
    if constexpr (std::is_same_v<Container, std::vector<int>>) {
        c.reserve(size);
    }
}

template <typename Container>
std::pair<Container, Container> make_sets(std::size_t size, int overlap_percent) {
    const std::size_t common = size * static_cast<std::size_t>(overlap_percent) / 100;

    Container a;
    Container b;
    reserve_if_vector(a, size);
    reserve_if_vector(b, size);

    for (std::size_t i = 0; i < size; ++i) {
        a.push_back(static_cast<int>(i));
    }

    for (std::size_t i = 0; i < common; ++i) {
        b.push_back(static_cast<int>(i));
    }
    for (std::size_t i = 0; i < size - common; ++i) {
        b.push_back(static_cast<int>(size + i));
    }

    return {std::move(a), std::move(b)};
}

template <typename ItA, typename ItB>
OperationOutput run_set_operation(ItA a_first, ItA a_last,
                                  ItB b_first, ItB b_last,
                                  OperationType op) {
    OperationOutput output;
    CountingOutputIterator out(&output);

    switch (op) {
        case OperationType::Intersection:
            std::set_intersection(a_first, a_last, b_first, b_last, out);
            break;
        case OperationType::Difference:
            std::set_difference(a_first, a_last, b_first, b_last, out);
            break;
        case OperationType::SymmetricDifference:
            std::set_symmetric_difference(a_first, a_last, b_first, b_last, out);
            break;
    }

    return output;
}

template <typename Container>
OperationOutput sequential_operation(const Container& a, const Container& b, OperationType op) {
    return run_set_operation(a.begin(), a.end(), b.begin(), b.end(), op);
}

struct KeyRange {
    int first{};
    int last{};
};

static std::vector<KeyRange> make_key_ranges(int max_key_exclusive, std::size_t parts) {
    std::vector<KeyRange> ranges;
    if (max_key_exclusive <= 0) {
        ranges.push_back({0, 1});
        return ranges;
    }

    parts = std::max<std::size_t>(1, std::min<std::size_t>(parts, static_cast<std::size_t>(max_key_exclusive)));
    ranges.reserve(parts);

    const int base = max_key_exclusive / static_cast<int>(parts);
    const int rem = max_key_exclusive % static_cast<int>(parts);

    int current = 0;
    for (std::size_t i = 0; i < parts; ++i) {
        const int length = base + (static_cast<int>(i) < rem ? 1 : 0);
        const int next = current + length;
        ranges.push_back({current, next});
        current = next;
    }

    return ranges;
}

template <typename Container>
auto make_partition_ranges(const Container& a, const Container& b,
                           int max_key_exclusive, std::size_t parts) {
    using It = typename Container::const_iterator;
    std::vector<PairRange<It, It>> result;

    const auto key_ranges = make_key_ranges(max_key_exclusive, parts);
    result.reserve(key_ranges.size());

    for (const auto& kr : key_ranges) {
        auto a_first = std::lower_bound(a.begin(), a.end(), kr.first);
        auto a_last = std::lower_bound(a.begin(), a.end(), kr.last);
        auto b_first = std::lower_bound(b.begin(), b.end(), kr.first);
        auto b_last = std::lower_bound(b.begin(), b.end(), kr.last);
        result.push_back({{a_first, a_last}, {b_first, b_last}});
    }

    return result;
}

static OperationOutput join_outputs(const std::vector<OperationOutput>& parts) {
    OperationOutput total;
    for (const auto& p : parts) {
        total.count += p.count;
        total.checksum += p.checksum;
    }
    return total;
}

template <typename Container>
OperationOutput threaded_operation(const Container& a, const Container& b,
                                    OperationType op, std::size_t threads,
                                    int max_key_exclusive) {
    const auto ranges = make_partition_ranges(a, b, max_key_exclusive, threads);
    std::vector<OperationOutput> parts(ranges.size());
    std::vector<std::thread> pool;
    pool.reserve(ranges.size());

    for (std::size_t i = 0; i < ranges.size(); ++i) {
        pool.emplace_back([&, i]() {
            const auto& r = ranges[i];
            parts[i] = run_set_operation(r.a.first, r.a.last, r.b.first, r.b.last, op);
        });
    }

    for (auto& t : pool) t.join();
    return join_outputs(parts);
}

template <typename Container>
OperationOutput omp_operation(const Container& a, const Container& b,
                              OperationType op, std::size_t threads,
                              int max_key_exclusive) {
    const auto ranges = make_partition_ranges(a, b, max_key_exclusive, std::max<std::size_t>(4, threads));
    std::vector<OperationOutput> parts(ranges.size());

#ifdef USE_OPENMP
    omp_set_num_threads(static_cast<int>(std::max<std::size_t>(4, threads)));

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < static_cast<int>(ranges.size()); ++i) {
        const auto& r = ranges[static_cast<std::size_t>(i)];
        parts[static_cast<std::size_t>(i)] = run_set_operation(r.a.first, r.a.last, r.b.first, r.b.last, op);
    }
#else
    for (std::size_t i = 0; i < ranges.size(); ++i) {
        const auto& r = ranges[i];
        parts[i] = run_set_operation(r.a.first, r.a.last, r.b.first, r.b.last, op);
    }
#endif

    return join_outputs(parts);
}

template <typename F>
RunResult measure(const std::string& mode, F&& fn) {
    const auto start = Clock::now();
    const OperationOutput output = fn();
    const auto end = Clock::now();

    const double ms = std::chrono::duration<double, std::milli>(end - start).count();
    return RunResult{mode, output.count, output.checksum, ms};
}

template <typename Container>
BenchmarkResult run_benchmark(const Options& opt) {
    auto [a, b] = make_sets<Container>(opt.size, opt.overlap_percent);

    const std::size_t common = opt.size * static_cast<std::size_t>(opt.overlap_percent) / 100;
    const std::size_t max_key = opt.size + (opt.size - common);
    const int max_key_exclusive = static_cast<int>(std::min<std::size_t>(
        max_key,
        static_cast<std::size_t>(std::numeric_limits<int>::max())
    ));

    BenchmarkResult result;
    result.container = std::is_same_v<Container, std::vector<int>> ? "vector" : "list";
    result.operation = operation_to_string(opt.operation);
    result.size = opt.size;
    result.threads = opt.threads;
    result.overlap_percent = opt.overlap_percent;

    result.results.push_back(
        measure("sequential", [&]() { return sequential_operation(a, b, opt.operation); })
    );

    result.results.push_back(
        measure("threads", [&]() { return threaded_operation(a, b, opt.operation, opt.threads, max_key_exclusive); })
    );

    result.results.push_back(
        measure("omp", [&]() { return omp_operation(a, b, opt.operation, opt.threads, max_key_exclusive); })
    );

    return result;
}

static void print_json(const BenchmarkResult& r) {
    std::ostringstream out;
    out << "{";
    out << "\"container\":\"" << json_escape(r.container) << "\",";
    out << "\"operation\":\"" << json_escape(r.operation) << "\",";
    out << "\"size\":" << r.size << ",";
    out << "\"threads\":" << r.threads << ",";
    out << "\"overlap_percent\":" << r.overlap_percent << ",";
    out << "\"results\":[";
    for (std::size_t i = 0; i < r.results.size(); ++i) {
        const auto& x = r.results[i];
        out << "{"
            << "\"mode\":\"" << json_escape(x.mode) << "\"," 
            << "\"result_count\":" << x.result_count << ","
            << "\"checksum\":" << x.checksum << ","
            << "\"time_ms\":" << std::fixed << std::setprecision(3) << x.time_ms
            << "}";
        if (i + 1 < r.results.size()) out << ",";
    }
    out << "]";
    out << "}";

    std::cout << out.str() << std::endl;
}

int main(int argc, char** argv) {
    const Options opt = parse_args(argc, argv);

    if (opt.container == ContainerType::Vector) {
        print_json(run_benchmark<std::vector<int>>(opt));
    } else {
        print_json(run_benchmark<std::list<int>>(opt));
    }

    return 0;
}
