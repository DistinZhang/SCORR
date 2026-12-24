#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <poll.h>
#include <random>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

using Clock = std::chrono::steady_clock;
using Penalty = std::int64_t;
using Schedule = std::vector<int>;
namespace fs = std::filesystem;
struct Deadline {};

struct GraphInput {
    int n{}, k{};
    double budget{};
    std::vector<double> costs;
    std::vector<std::pair<int, int>> edges;

    explicit GraphInput(const char* path) {
        std::ifstream input(path);
        int m;
        if (!(input >> n >> m >> k >> budget) || n < 2 || m < 0 ||
            !std::isfinite(budget) || budget < 0 || k < -1 || k > n ||
            (k >= 0 && budget != k))
            throw std::runtime_error("invalid standard instance header");
        costs.resize(n);
        for (auto& cost : costs)
            if (!(input >> cost) || !std::isfinite(cost) || cost < 0 ||
                (k >= 0 && cost != 1))
                throw std::runtime_error("invalid standard node costs");
        edges.resize(m);
        for (auto& [a, b] : edges)
            if (!(input >> a >> b) || a < 0 || b < 0 || a >= n || b >= n || a == b)
                throw std::runtime_error("invalid edge");
        std::string extra;
        if (input >> extra) throw std::runtime_error("trailing instance data");
    }
};

struct InitialEvent {
    double seconds;
    Penalty score;
    unsigned count;
};

class Timetable {
public:
    explicit Timetable(GraphInput input, Clock::time_point started = Clock::now())
        : search_started(started), n(input.n), k(input.k), budget(input.budget),
          costs(std::move(input.costs)), adjacency(n) {
        for (auto [a, b] : input.edges) {
            adjacency[a].push_back(b);
            adjacency[b].push_back(a);
        }
        for (auto& neighbors : adjacency) {
            std::sort(neighbors.begin(), neighbors.end());
            if (std::adjacent_find(neighbors.begin(), neighbors.end()) != neighbors.end())
                throw std::runtime_error("duplicate edge");
        }
        games.resize(n);
        std::iota(games.begin(), games.end(), 0);
    }

    bool structural(const Schedule& order) const {
        if (order.size() != static_cast<std::size_t>(n)) return false;
        std::vector<bool> seen(n);
        for (int u : order) {
            if (u < 0 || u >= n || seen[u]) return false;
            seen[u] = true;
        }
        return true;
    }

    std::vector<int> decode(const Schedule& order) const {
        if (!structural(order)) throw std::runtime_error("invalid node permutation");
        std::vector<int> removed;
        if (k >= 0) {
            removed.assign(order.begin(), order.begin() + k);
        } else {
            double construction_spent = 0;
            long double spent = 0;
            const double tolerance = 1e-10 * std::max(1.0, budget);
            for (int u : order) {
                if (construction_spent + costs[u] <= budget + tolerance) {
                    construction_spent += costs[u];
                    spent += costs[u];
                    removed.push_back(u);
                }
            }
            while (!removed.empty() && static_cast<double>(spent) > budget + tolerance) {
                removed.pop_back();
                spent = 0;
                for (int u : removed) spent += costs[u];
            }
        }
        std::sort(removed.begin(), removed.end());
        return removed;
    }

    std::pair<int, Penalty> score(const Schedule& order) const {
        const auto removed = decode(order);
        std::vector<unsigned char> seen(n);
        for (int u : removed) seen[u] = 1;
        Penalty largest = 0;
        std::vector<int> queue;
        for (int u = 0; u < n; ++u) {
            if (seen[u]) continue;
            seen[u] = 1;
            queue.assign(1, u);
            for (std::size_t i = 0; i < queue.size(); ++i) {
                for (int v : adjacency[queue[i]]) {
                    if (!seen[v]) {
                        seen[v] = 1;
                        queue.push_back(v);
                    }
                }
            }
            largest = std::max(largest, static_cast<Penalty>(queue.size()));
        }
        return {0, largest};
    }

    std::pair<int, Penalty> score_fast(const Schedule& order) const {
        return score(order);
    }

    bool propose(Schedule& out, const Schedule& source, int node, int op,
                 std::mt19937_64& rng) const {
        if (op < 0 || op >= 4) throw std::runtime_error("invalid operator");
        const auto found = std::find(source.begin(), source.end(), node);
        if (found == source.end()) throw std::runtime_error("missing anchor node");
        int a = static_cast<int>(found - source.begin());
        int b = std::uniform_int_distribution<int>(0, n - 2)(rng);
        if (b >= a) ++b;
        out = source;
        if (op == 0) {
            std::swap(out[a], out[b]);
        } else if (op == 1) {
            if (a < b)
                std::rotate(out.begin() + a, out.begin() + a + 1, out.begin() + b + 1);
            else
                std::rotate(out.begin() + b, out.begin() + a, out.begin() + a + 1);
        } else {
            if (a > b) std::swap(a, b);
            if (op == 2) {
                std::reverse(out.begin() + a, out.begin() + b + 1);
            } else {
                const int maximum = std::min(b - a, n - b);
                const int width = std::uniform_int_distribution<int>(1, maximum)(rng);
                std::swap_ranges(out.begin() + a, out.begin() + a + width, out.begin() + b);
            }
        }
        return out != source;
    }

    Penalty objective_upper_bound() const { return k >= 0 ? n-k : n; }
    double elapsed() const {
        return std::chrono::duration<double>(Clock::now() - search_started).count();
    }

    void emit(std::ostream& out, const Schedule& order, Penalty expected,
              bool include_order = true, bool validate = true) const {
        if (validate && score(order) != std::make_pair(0, expected))
            throw std::runtime_error("wrong score at export");
        const auto removed = decode(order);
        long double spent = 0;
        for (int u : removed) spent += costs[u];
        out << "\"N\":" << n << ",\"LCC\":" << expected
            << std::setprecision(21) << ",\"actual_cost\":" << spent
            << ",\"budget\":" << budget << ",\"unit_k\":" << k
            << ",\"feasibility_tolerance\":" << (k < 0 ? 1e-10 * std::max(1.0, budget) : 0);
        for (const auto& entry : {std::make_pair("removed", removed),
                                  std::make_pair("order", order)}) {
            if (!include_order && std::string(entry.first) == "order") continue;
            out << ",\"" << entry.first << "\":[";
            for (std::size_t i = 0; i < entry.second.size(); ++i) {
                if (i) out << ',';
                out << entry.second[i];
            }
            out << ']';
        }
    }

    void write(const Schedule& order, const std::string& path, Penalty expected) const {
        std::ofstream out(path);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out << '{';
        emit(out, order, expected);
        out << "}\n";
    }

    void initialize(const char* bank, const std::string& log_path, double limit) {
        const bool streaming = std::string(bank) == "-";
        std::ifstream input;
        if (!streaming) input.open(bank, std::ios::binary);
        auto read_bytes = [&](char* target, std::size_t size) {
            if (!streaming) {
                input.read(target, size);
                if (!input) throw std::runtime_error("truncated shared bank");
                return;
            }
            while (size) {
                const double remaining = limit-elapsed();
                if (remaining <= 0) throw Deadline{};
                pollfd descriptor{STDIN_FILENO, POLLIN, 0};
                const int wait_ms = static_cast<int>(
                    std::min(1000., std::ceil(remaining*1000)));
                const int ready = poll(&descriptor, 1, wait_ms);
                if (ready < 0 && errno == EINTR) continue;
                if (ready < 0) throw std::runtime_error("initializer pipe poll failed");
                if (!ready) continue;
                const auto count = ::read(STDIN_FILENO, target, size);
                if (count < 0 && errno == EINTR) continue;
                if (count <= 0) throw std::runtime_error("truncated online initial stream");
                target += count;
                size -= count;
            }
        };
        std::ofstream log(log_path);
        log.exceptions(std::ios::badbit | std::ios::failbit);
        log << std::setprecision(17);
        Penalty best_score = n + 1;
        try {
            std::uint32_t count = 0, dimension = 0;
            read_bytes(reinterpret_cast<char*>(&count), sizeof(count));
            read_bytes(reinterpret_cast<char*>(&dimension), sizeof(dimension));
            if (count < 1 || count > 128 || dimension != static_cast<unsigned>(n))
                throw std::runtime_error("invalid shared initial bank header");
            initial_target = count;
            for (unsigned i = 0; i < count; ++i) {
                if (elapsed() >= limit) throw Deadline{};
                std::vector<std::uint32_t> buffer(n);
                read_bytes(reinterpret_cast<char*>(buffer.data()), n*sizeof(std::uint32_t));
                if (elapsed() >= limit) throw Deadline{};
                Schedule order(buffer.begin(), buffer.end());
                const auto value = score(order).second;
                const double completed = elapsed();
                if (completed > limit) throw Deadline{};
                ++initial_count;
                if (value < best_score) {
                    best_score = value;
                    start = order;
                    initial_events.push_back({completed, value, initial_count});
                }
                log << "{\"index\":" << i << ",\"seconds\":" << completed << ',';
                emit(log, order, value, false, false);
                log << "}\n";
                if (streaming)
                    std::cout << "INITIAL " << value << '\n' << std::flush;
            }
            if (!streaming && input.peek() != std::ifstream::traits_type::eof())
                throw std::runtime_error("trailing shared bank data");
        } catch (const Deadline&) {}
        initial_best = best_score;
        initialization_complete = initial_count == initial_target && initial_target > 0;
        initialization_finished_s = elapsed();
        if (streaming) std::cout << "DONE " << initial_count << '\n' << std::flush;
        if (!initial_count) throw std::runtime_error("no feasible evaluation completed before deadline");
    }


    std::ofstream common_events;
    void common_report(const Schedule& order, Penalty value, double completed,
                       const std::string& phase) {
        common_events << std::setprecision(17) << "{\"seconds\":" << completed
                      << ",\"phase\":\"" << phase << "\",";
        emit(common_events, order, value, false, false);
        common_events << "}\n" << std::flush;
    }

    Schedule start;
    std::vector<int> games;
    Clock::time_point search_started;
    unsigned initial_count = 0, initial_target = 0;
    bool initialization_complete = false;
    Penalty initial_best = 0;
    double initialization_finished_s{};
    std::vector<InitialEvent> initial_events;

private:
    int n = 0, k = -1;
    double budget = 0;
    std::vector<double> costs;
    std::vector<std::vector<int>> adjacency;
};

#include "controller.h"

static Schedule read_order(const char* filename) {
    std::ifstream input(filename);
    if (!input) throw std::runtime_error("cannot read order");
    Schedule order;
    int node;
    while (input >> node) order.push_back(node);
    if (!input.eof()) throw std::runtime_error("invalid order token");
    return order;
}

#include "common_bridge.h"

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--clock-ns") {
            std::cout << std::chrono::duration_cast<std::chrono::nanoseconds>(
                Clock::now().time_since_epoch()).count() << '\n';
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--controller-test") {
            if (!local_accept(9, 8, 10) || local_accept(10, 9, 10) ||
                !local_accept(10, 10, 10) || local_accept(11, 10, 10) ||
                !diversify(104, 100, 5) || diversify(105, 100, 5))
                throw std::runtime_error("threshold contract changed");
            std::cout << "threshold contracts passed\n";
            return 0;
        }
        if (argc == 5 && std::string(argv[1]) == "--decode") {
            Timetable table{GraphInput(argv[2])};
            const auto order = read_order(argv[3]);
            table.write(order, argv[4], table.score(order).second);
            return 0;
        }
        if (argc == 5 && std::string(argv[1]) == "--operators") {
            Timetable table{GraphInput(argv[2])};
            const auto order = read_order(argv[3]);
            if (!table.structural(order)) throw std::runtime_error("invalid test order");
            std::mt19937_64 rng(12345);
            std::ofstream out(argv[4]);
            for (int op = 0; op < 4; ++op) {
                for (int node : table.games) {
                    Schedule candidate;
                    if (!table.propose(candidate, order, node, op, rng) ||
                        !table.structural(candidate))
                        throw std::runtime_error("invalid neighborhood proposal");
                    out << "{\"operator\":" << op << ',';
                    table.emit(out, candidate, table.score(candidate).second);
                    out << "}\n";
                }
            }
            return 0;
        }
        if (argc != 8)
            throw std::runtime_error(
                "at_ils_bcnd INSTANCE BANK_OR_DASH SECONDS SEED END_JSON TRACE_CSV INIT_JSONL");
        CommonInitialization common(argv[2]);
        GraphInput input(argv[1]);
        const double seconds = std::stod(argv[3]);
        if (!std::isfinite(seconds) || seconds <= 0)
            throw std::runtime_error("invalid time budget");
        const auto started = common.started();
        Timetable table(std::move(input), started);
        common.install(table, seconds);
        table.common_events.open(std::string(argv[6]) + ".events.jsonl");
        table.common_events.exceptions(std::ios::badbit | std::ios::failbit);
        std::ofstream trace(argv[6]), accepted_trace(std::string(argv[6]) + ".accepted.csv");
        trace.exceptions(std::ios::badbit | std::ios::failbit);
        accepted_trace.exceptions(std::ios::badbit | std::ios::failbit);
        trace << std::setprecision(17);
        accepted_trace << std::setprecision(17);
        Search search(table, seconds, std::stoull(argv[4]), false, {}, true);
        search.run(trace, accepted_trace);
        const double elapsed = search.runtime();
        std::ofstream result(argv[5]);
        result.exceptions(std::ios::badbit | std::ios::failbit);
        result << std::setprecision(17) << '{';
        table.emit(result, search.report_best, search.report_score);
        result << ",\"revision\":\"AT-ILS-BCND-R1\""
               << ",\"export_policy\":\"best_feasible_evaluation_completed_by_deadline\""
               << ",\"accepted_LCC\":" << search.best_score
               << ",\"report_time_s\":" << search.report_time
               << ",\"report_phase\":\"" << search.report_phase << '"'
               << ",\"initial_count\":" << table.initial_count
               << ",\"initial_target\":" << table.initial_target
               << ",\"initialization_complete\":" << (table.initialization_complete ? "true" : "false")
               << ",\"initial_best_LCC\":" << table.initial_best
               << ",\"initialization_finished_s\":" << table.initialization_finished_s
               << ",\"elapsed_s\":" << elapsed << ",\"seconds\":" << seconds
               << ",\"seed\":" << argv[4] << ",\"outer_iterations\":" << search.outer
               << ",\"evaluations\":" << search.evals << ",\"attempts\":" << search.attempts
               << ",\"refinements\":" << search.refinements << ",\"resets\":" << search.resets
               << ",\"empty_sample_passes\":" << search.empty_sample_passes
               << ",\"unreachable_perturbations\":" << search.unreachable_perturbations
               << ",\"zero_threshold_perturbations\":" << search.zero_threshold_perturbations
               << ",\"fallback_failures\":" << search.fallback_failures
               << ",\"deadline_phase\":\"" << search.deadline_phase() << '"'
               << ",\"timing_scope\":\""
               << "C1_shared_SCORR_initialization_same_absolute_online_clock"
               << "\",\"feasible_by_operator\":[";
        for (std::size_t i = 0; i < search.feasible.size(); ++i) {
            if (i) result << ',';
            result << search.feasible[i];
        }
        result << "]}\n";
        table.write(search.best, std::string(argv[5]) + ".accepted.json", search.best_score);
        search.print_diagnostics();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
