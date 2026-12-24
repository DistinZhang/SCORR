static bool local_accept(Penalty trial, Penalty current, Penalty bound) {
    return trial < bound || (trial == bound && current == bound);
}

static bool diversify(Penalty trial, Penalty best, Penalty allowance) {
    return trial < best + allowance;
}

class Search {
public:
    Search(Timetable& t, double seconds, std::uint64_t seed, bool fast, fs::path blocks,
           bool diagnostic = false)
        : table(t), game_order(t.games), rng(seed), limit(seconds), fast_score(fast),
          block_dir(std::move(blocks)), diagnostics(diagnostic) {}

    void run(std::ostream& trace, std::ostream& accepted_trace) {
        current = best = table.start;
        current_score = best_score = table.initial_best;
        report_best = best;
        report_score = best_score;
        report_time = table.initial_events.back().seconds;
        report_phase = "initialization";
        reporting_trace = &trace;
        best_trial_score = best_score;
        if (diagnostics) best_trial_schedule = best;
        boundary_score = best_score;
        if (!block_dir.empty()) {
            if (!fs::is_directory(block_dir) || !fs::is_empty(block_dir))
                throw std::runtime_error("expected an empty block directory");
            block_log.exceptions(std::ios::badbit | std::ios::failbit);
            block_log.open(block_dir / "blocks.csv");
            block_log << "block,deadline_seconds,observed_seconds,previous,penalty,"
                         "outer_iterations,evaluations,attempts,refinements,resets,decision,xml\n"
                      << std::setprecision(15) << std::flush;
            trace << std::setprecision(15);
        }
        start = table.search_started;
        if (!block_dir.empty()) {
            const auto epoch_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
            std::cout << "search_started_unix_ms=" << epoch_ms << " block_seconds=" << limit
                      << '\n' << std::flush;
        }
        const char* header = "seconds,penalty,outer_iterations,evaluations,phase,initial_count\n";
        trace << header;
        accepted_trace << header;
        for (const auto& event : table.initial_events) {
            for (auto* stream : {&trace, &accepted_trace})
                *stream << event.seconds << ',' << event.score
                        << ",0,0,initialization," << event.count << '\n';
        }
        trace << std::flush;
        accepted_trace << std::flush;
        if (!table.initialization_complete) {
            phase = "initialization";
            return;
        }
        try {
            while (true) {
                check_time();
                phase = "sample";
                auto deltas = sample_deltas(current, current_score);
                auto threshold = draw(deltas);
                phase = "perturb";
                auto [candidate, candidate_score] = perturb(current, current_score, threshold);
                phase = "refine";
                auto [refined, score] = refine(std::move(candidate), candidate_score,
                                               std::move(deltas), threshold);
                if (score <= current_score) {
                    current = refined;
                    current_score = score;
                    if (score < best_score) {
                        const auto committed_at = check_time();
                        best = std::move(refined);
                        best_score = score;
                        accepted_trace << committed_at << ',' << best_score << ',' << outer+1
                                       << ',' << evals << ",accepted," << table.initial_count
                                       << '\n' << std::flush;
                    }
                } else {
                    phase = "recovery_sample";
                    auto reference = sample_deltas(best, best_score);
                    if (diversify(score, best_score, draw(reference, reference.size()*3/4))) {
                        current = std::move(refined);
                        current_score = score;
                    } else {
                        ++resets;
                        current = best;
                        current_score = best_score;
                    }
                }
                ++outer;
            }
        } catch (const Deadline&) {}
    }

    double elapsed() const { return std::chrono::duration<double>(Clock::now()-start).count(); }
    Schedule best;
    Penalty best_score{};
    std::uint64_t outer{}, evals{}, attempts{}, resets{}, refinements{};
    std::array<std::uint64_t, 4> feasible{};
    Schedule report_best;
    Penalty report_score{};
    double report_time{};
    std::string report_phase;
    std::uint64_t empty_sample_passes{}, unreachable_perturbations{};
    std::uint64_t zero_threshold_perturbations{}, fallback_failures{};
    const std::string& deadline_phase() const { return phase; }

    void print_diagnostics() const {
        if (!diagnostics) return;
        std::cout << "diagnostic_phase=" << phase
                  << " best_feasible_trial=" << best_trial_score
                  << " best_trial_phase=" << best_trial_phase
                  << " trial_below_global=" << trial_below_global
                  << " sample_attempts=" << phase_attempts[0]
                  << " perturb_attempts=" << phase_attempts[1]
                  << " refine_attempts=" << phase_attempts[2]
                  << " recovery_attempts=" << phase_attempts[3] << '\n';
    }

    void write_diagnostic_trial(const std::string& path) {
        if (diagnostics) table.write(best_trial_schedule, path, best_trial_score);
    }

private:
    double check_time() {
        auto now = elapsed();
        if (block_dir.empty()) {
            if (now >= limit) throw Deadline{};
            return now;
        }
        while (now >= limit * block) {
            const auto pause = Clock::now();
            const auto name = "block-" + std::to_string(block) + ".xml";
            auto path = block_dir / name;
            auto tmp = path.string() + ".tmp";
            table.write(best, tmp, best_score);
            fs::rename(tmp, path);
            const bool improved = best_score < boundary_score;
            block_log << block << ',' << limit * block << ',' << now << ',' << boundary_score
                      << ',' << best_score << ',' << outer << ',' << evals << ',' << attempts
                      << ',' << refinements << ',' << resets << ','
                      << (improved ? "continue" : "stop") << ',' << name << '\n' << std::flush;
            start += Clock::now() - pause;
            if (!improved) {
                stop_elapsed = now;
                throw Deadline{};
            }
            boundary_score = best_score;
            ++block;
            now = elapsed();
        }
        if (now >= next_heartbeat) {
            std::cout << "progress_seconds=" << now << " best=" << best_score
                      << " outer=" << outer << " evals=" << evals << " block=" << block
                      << '\n' << std::flush;
            next_heartbeat = now + 60;
        }
        return now;
    }

public:
    double runtime() const { return block_dir.empty() ? elapsed() : stop_elapsed; }

private:

    std::size_t choose(std::size_t count) {
        return std::uniform_int_distribution<std::size_t>(0, count-1)(rng);
    }

    Penalty draw(const std::vector<Penalty>& v, std::size_t begin = 0) {
        return v[begin + choose(v.size()-begin)];
    }

    bool trial(Schedule& next, const Schedule& source, int game, Penalty& penalty) {
        check_time();
        ++attempts;
        if (diagnostics) {
            const int index = phase == "sample" ? 0 : phase == "perturb" ? 1
                            : phase == "refine" ? 2 : 3;
            ++phase_attempts[index];
        }
        auto op = choose(4);
        if (!table.propose(next, source, game, op, rng) || next == source) return false;
        auto [hard, soft] = fast_score ? table.score_fast(next) : table.score(next);
        ++evals;
        const double completed = elapsed();
        if (!hard && completed <= limit && soft < report_score) {
            report_best = next;
            report_score = soft;
            report_time = completed;
            report_phase = phase;
            *reporting_trace << completed << ',' << soft << ',' << outer << ',' << evals
                             << ',' << phase << ',' << table.initial_count << '\n' << std::flush;
            table.common_report(next, soft, completed, phase);
        }
        check_time();
        if (hard) return false;
        ++feasible[op];
        if (diagnostics) {
            if (soft < best_trial_score) {
                best_trial_score = soft;
                best_trial_phase = phase;
                best_trial_schedule = next;
            }
            trial_below_global += soft < best_score;
        }
        penalty = soft;
        return true;
    }

    std::vector<Penalty> sample_deltas(const Schedule& source, Penalty value) {
        std::vector<Penalty> deltas;
        Schedule next;
        Penalty score;
        for (int g : game_order)
            if (trial(next, source, g, score) && score != value)
                deltas.push_back(std::abs(score-value));
        if (deltas.empty()) {
            ++empty_sample_passes;
            deltas.push_back(0);
        }
        std::sort(deltas.begin(), deltas.end());
        return deltas;
    }

    std::pair<Schedule, Penalty> perturb(Schedule s, Penalty value, Penalty threshold) {
        Schedule next;
        Penalty score = value;
        const bool unreachable = value + threshold >= table.objective_upper_bound();
        if (unreachable || threshold == 0) {
            unreachable_perturbations += unreachable;
            zero_threshold_perturbations += threshold == 0;
            for (std::size_t attempt = 0; attempt < game_order.size(); ++attempt) {
                Penalty change;
                const int game = game_order[choose(game_order.size())];
                if (trial(next, s, game, change)) return {std::move(next), change};
            }
            ++fallback_failures;
            return {std::move(s), score};
        }
        while (score <= value + threshold) {
            Penalty change;
            const int game = game_order[choose(game_order.size())];
            if (trial(next, s, game, change)) {
                s.swap(next);
                score = change;
            }
        }
        return {std::move(s), score};
    }

    std::pair<Schedule, Penalty> refine(Schedule s, Penalty value,
                                        std::vector<Penalty> deltas, Penalty threshold) {
        Schedule local_best = s, next;
        Penalty local_score = value, bound = value;
        bool changed = false, improved = false;
        std::size_t amount = 1;
        while (!deltas.empty()) {
            bound = changed ? std::max(bound-deltas.front(), value) : bound+threshold;
            changed = false;
            std::shuffle(game_order.begin(), game_order.end(), rng);
            for (int game : game_order) {
                Penalty score;
                if (!trial(next, s, game, score) || !local_accept(score, value, bound)) continue;
                s.swap(next);
                value = score;
                changed |= value < bound;
                if (value < local_score) {
                    local_score = value;
                    local_best = s;
                    improved = true;
                }
            }
            ++refinements;
            if (!changed) {
                amount = improved ? 1 : amount+1;
                improved = false;
                deltas.resize(deltas.size()-std::min(deltas.size(), amount));
                if (!deltas.empty()) threshold = draw(deltas);
            }
        }
        return {std::move(local_best), local_score};
    }

    Timetable& table;
    std::vector<int> game_order;
    std::mt19937_64 rng;
    Schedule current;
    Penalty current_score{};
    double limit;
    bool fast_score;
    fs::path block_dir;
    std::ofstream block_log;
    std::uint64_t block = 1;
    Penalty boundary_score{};
    double stop_elapsed{}, next_heartbeat = 1;
    Clock::time_point start;
    bool diagnostics{};
    std::ostream* reporting_trace = nullptr;
    std::string phase = "sample";
    std::string best_trial_phase = "initial";
    Penalty best_trial_score{};
    Schedule best_trial_schedule;
    std::uint64_t trial_below_global{};
    std::array<std::uint64_t, 4> phase_attempts{};
};

