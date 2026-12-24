#include "connectivity.hpp"
#include <chrono>
#include <random>
#include <tuple>

namespace {
struct PrefixState {
    Context &ctx;
    int64_t c, largest = 0, moment = 0, probes = 0, recomputes = 0, hits = 0;
    bool cache;
    std::vector<int64_t> parent, weight, seen, local_mass, local_delta;
    std::vector<uint8_t> active, eligible, dirty;
    std::vector<std::vector<int64_t>> watchers;
    int64_t stamp = 0;

    PrefixState(Context &x, int64_t k, const int64_t *pool, bool cached)
        : ctx(x), c(x.sizes.size()), cache(cached), parent(c + x.n), weight(c + x.n, 0),
          seen(c + x.n, 0), local_mass(x.n, 0), local_delta(x.n, 0), active(x.n, 0),
          eligible(x.n, 0), dirty(x.n, 1) {
        std::iota(parent.begin(), parent.end(), 0);
        std::copy(x.sizes.begin(), x.sizes.end(), weight.begin());
        for (auto w : x.sizes) {
            largest = std::max(largest, w);
            moment += w * w;
        }
        for (int64_t i = 0; i < k; ++i) {
            auto u = pool[i];
            if (u < 0 || u >= x.n || x.labels[u] >= 0 || eligible[u])
                throw std::runtime_error("prefix pool");
            eligible[u] = 1;
        }
        if (cache) {
            watchers.resize(c + x.n);
            for (int64_t i = 0; i < k; ++i) {
                auto u = pool[i];
                for (auto component : x.boundary[u])
                    watchers[component].push_back(u);
                for (auto e = x.ptr[u]; e < x.ptr[u + 1]; ++e) {
                    auto v = x.col[e];
                    if (eligible[v])
                        watchers[c + u].push_back(v);
                }
            }
        }
    }
    int64_t find(int64_t a) {
        while (parent[a] != a) {
            parent[a] = parent[parent[a]];
            a = parent[a];
        }
        return a;
    }
    std::vector<int64_t> neighbors(int64_t u) {
        ++stamp;
        std::vector<int64_t> roots;
        auto add = [&](int64_t v) {
            auto root = find(v);
            if (seen[root] != stamp) {
                seen[root] = stamp;
                roots.push_back(root);
            }
        };
        for (auto id : ctx.boundary[u])
            add(id);
        for (auto e = ctx.ptr[u]; e < ctx.ptr[u + 1]; ++e) {
            auto v = ctx.col[e];
            if (active[v])
                add(c + v);
        }
        return roots;
    }
    std::pair<int64_t, int64_t> score(int64_t u) {
        if (u < 0 || u >= ctx.n || !eligible[u] || active[u])
            throw std::runtime_error("prefix score");
        ++probes;
        if (!cache || dirty[u]) {
            auto roots = neighbors(u);
            int64_t mass = 1, squares = 0;
            for (auto root : roots) {
                mass += weight[root];
                squares += weight[root] * weight[root];
            }
            local_mass[u] = mass;
            local_delta[u] = mass * mass - squares;
            dirty[u] = 0;
            ++recomputes;
        } else
            ++hits;
        return {std::max(largest, local_mass[u]), moment + local_delta[u]};
    }
    void merge(int64_t a, int64_t b) {
        a = find(a);
        b = find(b);
        if (a == b)
            return;
        if (weight[a] < weight[b])
            std::swap(a, b);
        moment += 2 * weight[a] * weight[b];
        parent[b] = a;
        weight[a] += weight[b];
        if (cache) {
            watchers[a].insert(watchers[a].end(), watchers[b].begin(), watchers[b].end());
            std::vector<int64_t>().swap(watchers[b]);
        }
        largest = std::max(largest, weight[a]);
    }
    void commit(int64_t u) {
        if (u < 0 || u >= ctx.n || !eligible[u] || active[u])
            throw std::runtime_error("prefix commit");
        auto roots = neighbors(u);
        auto slot = c + u;
        if (cache) {
            for (auto v : watchers[slot])
                dirty[v] = 1;
            for (auto root : roots)
                for (auto v : watchers[root])
                    dirty[v] = 1;
        }
        active[u] = 1;
        weight[slot] = 1;
        moment += 1;
        largest = std::max(largest, int64_t(1));
        for (auto root : roots)
            merge(slot, root);
    }
};
} // namespace

extern "C" {
void *scorr_prefix_create(void *handle, int64_t k, const int64_t *pool, int64_t cached) noexcept {
    try {
        return new PrefixState(*static_cast<Context *>(handle), k, pool, cached != 0);
    } catch (...) {
        return nullptr;
    }
}
void scorr_prefix_destroy(void *prefix) noexcept { delete static_cast<PrefixState *>(prefix); }
int scorr_prefix_commit(void *prefix, int64_t u) noexcept {
    try {
        static_cast<PrefixState *>(prefix)->commit(u);
        return 0;
    } catch (...) {
        return -1;
    }
}
int scorr_prefix_scores(void *prefix, int64_t k, const int64_t *nodes, int64_t *lcc,
                        int64_t *moments, int64_t *stats) noexcept {
    try {
        auto &s = *static_cast<PrefixState *>(prefix);
        for (int64_t i = 0; i < k; ++i) {
            auto value = s.score(nodes[i]);
            lcc[i] = value.first;
            moments[i] = value.second;
        }
        stats[0] = s.probes;
        stats[1] = s.recomputes;
        stats[2] = s.hits;
        return 0;
    } catch (...) {
        return -1;
    }
}
// Unit-cost specialization of the GENERAL-cost generator. No feasible state is
// evaluated here: all scored prefixes contain fewer than r restored vertices.
int scorr_unit_prefix(void *handle, int64_t k, const int64_t *pool, int64_t target, int64_t anchor,
                      int64_t cached, int64_t screen_cap, int64_t terminal_cap,
                      int64_t static_ranking, uint64_t seed, int64_t limit_ns, int64_t *output,
                      int64_t *output_count, int64_t *terminals, int64_t *terminal_count,
                      int64_t *stats) noexcept {
    try {
        const auto began = std::chrono::steady_clock::now();
        auto expired = [&]() {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(
                       std::chrono::steady_clock::now() - began)
                       .count() >= limit_ns;
        };
        PrefixState s(*static_cast<Context *>(handle), k, pool, cached != 0);
        std::vector<int64_t> chosen, order(pool, pool + k);
        if (target < 0 || target > k || screen_cap < 0)
            return -2;
        if (target && anchor >= 0) {
            s.commit(anchor);
            chosen.push_back(anchor);
        }
        std::mt19937_64 rng(seed);
        // Ablation C fixes scores after the anchor. Merges still update connectivity.
        std::vector<std::pair<int64_t, int64_t>> initial;
        if (static_ranking && static_cast<int64_t>(chosen.size()) < target) {
            initial.resize(s.ctx.n);
            for (auto u : order)
                if (!s.active[u])
                    initial[u] = s.score(u);
        }
        auto score = [&](int64_t u) { return static_ranking ? initial[u] : s.score(u); };
        if (screen_cap && static_cast<int64_t>(chosen.size()) < target) {
            std::vector<std::tuple<int64_t, int64_t, int64_t>> ranked;
            for (auto u : order)
                if (!s.active[u]) {
                    auto value = score(u);
                    ranked.emplace_back(value.first, value.second, u);
                }
            std::sort(ranked.begin(), ranked.end());
            order.clear();
            for (auto entry : ranked)
                order.push_back(std::get<2>(entry));
        }
        auto candidate_pool = [&](bool terminal = false) {
            const auto cap = terminal ? terminal_cap : screen_cap;
            std::vector<int64_t> rows;
            for (auto u : order)
                if (!s.active[u]) {
                    rows.push_back(u);
                    if (cap && static_cast<int64_t>(rows.size()) >= cap)
                        break;
                }
            if (cap) {
                for (int j = 0; j < 8; ++j)
                    for (int attempt = 0; attempt < 32; ++attempt) {
                        auto u = pool[rng() % k];
                        if (!s.active[u] && std::find(rows.begin(), rows.end(), u) == rows.end()) {
                            rows.push_back(u);
                            break;
                        }
                    }
            }
            return rows;
        };
        bool stopped = false;
        while (static_cast<int64_t>(chosen.size()) < target) {
            if (expired()) {
                stopped = true;
                break;
            }
            auto candidates = candidate_pool();
            std::tuple<int64_t, int64_t, int64_t> best = {INT64_MAX, INT64_MAX, INT64_MAX};
            int64_t examined = 0;
            for (auto u : candidates) {
                if ((examined++ & 127) == 0 && expired()) {
                    stopped = true;
                    break;
                }
                auto value = score(u);
                best = std::min(best, std::make_tuple(value.first, value.second, u));
            }
            if (stopped)
                break;
            auto winner = std::get<2>(best);
            if (winner == INT64_MAX)
                return -3;
            s.commit(winner);
            chosen.push_back(winner);
        }
        *output_count = chosen.size();
        std::copy(chosen.begin(), chosen.end(), output);
        *terminal_count = 0;
        if (!stopped) {
            // For target=0 no candidate was scored. Screening here uses the
            // inherited pool order + random choices, NEVER unlogged feasible LCC.
            auto rows = candidate_pool(true);
            *terminal_count = rows.size();
            std::copy(rows.begin(), rows.end(), terminals);
        }
        stats[0] = s.probes;
        stats[1] = s.recomputes;
        stats[2] = s.hits;
        return stopped ? 1 : 0;
    } catch (...) {
        return -1;
    }
}
}

// Standard iterative Tarjan low-link pass. This is infrastructure, not a novel
// articulation algorithm. Does not change the partition used by restore().
extern "C" int scorr_split(void *handle, const uint8_t *removed, int64_t *labels, int64_t *sizes,
                           int64_t *count, int64_t *largest) noexcept {
    try {
        auto &c = *static_cast<Context *>(handle);
        const auto n = c.n;
        std::vector<int64_t> discovery(n, -1), low(n), parent(n, -1), subtree(n, 1), sep_sum(n),
            sep_max(n), edge(n), stack;
        std::fill(labels, labels + n, -1);
        std::fill(largest, largest + n, 0);
        int64_t clock = 0;
        *count = 0;
        for (int64_t root = 0; root < n; ++root) {
            if (removed[root] || discovery[root] >= 0)
                continue;
            const auto id = (*count)++;
            int64_t mass = 1;
            labels[root] = id;
            discovery[root] = low[root] = clock++;
            edge[root] = c.ptr[root];
            stack.push_back(root);
            while (!stack.empty()) {
                const auto u = stack.back();
                if (edge[u] < c.ptr[u + 1]) {
                    const auto v = c.col[edge[u]++];
                    if (removed[v])
                        continue;
                    if (discovery[v] < 0) {
                        parent[v] = u;
                        labels[v] = id;
                        discovery[v] = low[v] = clock++;
                        ++mass;
                        edge[v] = c.ptr[v];
                        stack.push_back(v);
                    } else if (v != parent[u])
                        low[u] = std::min(low[u], discovery[v]);
                } else {
                    stack.pop_back();
                    const auto p = parent[u];
                    if (p >= 0) {
                        subtree[p] += subtree[u];
                        low[p] = std::min(low[p], low[u]);
                        if (low[u] >= discovery[p]) {
                            sep_sum[p] += subtree[u];
                            sep_max[p] = std::max(sep_max[p], subtree[u]);
                        }
                    }
                }
            }
            sizes[id] = mass;
        }
        for (int64_t u = 0; u < n; ++u)
            if (labels[u] >= 0)
                largest[u] = std::max(sep_max[u], sizes[labels[u]] - 1 - sep_sum[u]);
        return 0;
    } catch (...) {
        return -1;
    }
}
