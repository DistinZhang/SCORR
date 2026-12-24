#pragma once
// Exact fragment/restore quotient. CSR validated once; single threaded, integer only.
#include <algorithm>
#include <cstdint>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
struct Context {
    int64_t n;
    std::vector<int64_t> ptr, col, labels, sizes, position;
    std::vector<std::vector<int64_t>> boundary;
    Context(int64_t n_, const int64_t *p, const int64_t *c) : n(n_) {
        if (n < 0 || !p || p[0] != 0)
            throw std::runtime_error("CSR");
        ptr.assign(p, p + n + 1);
        for (int64_t u = 0; u < n; ++u)
            if (ptr[u + 1] < ptr[u])
                throw std::runtime_error("CSR");
        if (ptr[n])
            col.assign(c, c + ptr[n]);
        for (auto v : col)
            if (v < 0 || v >= n)
                throw std::runtime_error("CSR");
    }
    void partition(const uint8_t *removed) {
        labels.assign(n, -1);
        sizes.clear();
        boundary.assign(n, {});
        position.assign(n, -1);
        std::vector<int64_t> stack;
        for (int64_t start = 0; start < n; ++start) {
            if (removed[start] || labels[start] >= 0)
                continue;
            const int64_t id = sizes.size();
            int64_t mass = 0;
            labels[start] = id;
            stack.push_back(start);
            while (!stack.empty()) {
                const auto u = stack.back();
                stack.pop_back();
                ++mass;
                for (auto e = ptr[u]; e < ptr[u + 1]; ++e) {
                    const auto v = col[e];
                    if (!removed[v] && labels[v] < 0) {
                        labels[v] = id;
                        stack.push_back(v);
                    }
                }
            }
            sizes.push_back(mass);
        }
        // Boundary lists are reused by every outgoing subset for this incoming set.
        for (int64_t u = 0; u < n; ++u)
            if (removed[u]) {
                for (auto e = ptr[u]; e < ptr[u + 1]; ++e)
                    if (labels[col[e]] >= 0)
                        boundary[u].push_back(labels[col[e]]);
                auto &b = boundary[u];
                std::sort(b.begin(), b.end());
                b.erase(std::unique(b.begin(), b.end()), b.end());
            }
    }
    std::pair<int64_t, int64_t> restore(const std::vector<int64_t> &outgoing) {
        const int64_t c = sizes.size(), count = c + outgoing.size();
        std::vector<int64_t> parent(count), weight = sizes;
        std::iota(parent.begin(), parent.end(), 0);
        weight.resize(count, 1);
        for (size_t i = 0; i < outgoing.size(); ++i) {
            auto u = outgoing[i];
            if (u < 0 || u >= n || labels[u] >= 0 || position[u] >= 0)
                throw std::runtime_error("illegal restoration");
            position[u] = c + i;
        }
        const auto find = [&parent](int64_t x) {
            while (parent[x] != x) {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            return x;
        };
        const auto merge = [&](int64_t a, int64_t b) {
            a = find(a);
            b = find(b);
            if (a != b) {
                parent[b] = a;
                weight[a] += weight[b];
            }
        };
        for (auto u : outgoing) {
            for (auto id : boundary[u])
                merge(position[u], id);
            for (auto e = ptr[u]; e < ptr[u + 1]; ++e)
                if (position[col[e]] >= 0)
                    merge(position[u], position[col[e]]);
        }
        int64_t largest = 0, moment = 0;
        for (int64_t i = 0; i < count; ++i)
            if (parent[i] == i) {
                largest = std::max(largest, weight[i]);
                moment += weight[i] * weight[i];
            }
        for (auto u : outgoing)
            position[u] = -1;
        return {largest, moment};
    }
};
} // namespace

extern "C" {
void *fragment_create(int64_t n, const int64_t *ptr, const int64_t *col) noexcept {
    try {
        return new Context(n, ptr, col);
    } catch (...) {
        return nullptr;
    }
}
void fragment_destroy(void *handle) noexcept { delete static_cast<Context *>(handle); }
int fragment_partition(void *handle, const uint8_t *mask, int64_t *labels, int64_t *sizes,
                       int64_t *count) noexcept {
    try {
        auto &c = *static_cast<Context *>(handle);
        c.partition(mask);
        std::copy(c.labels.begin(), c.labels.end(), labels);
        std::copy(c.sizes.begin(), c.sizes.end(), sizes);
        *count = c.sizes.size();
        return 0;
    } catch (...) {
        return -1;
    }
}
int fragment_restore_batch(void *handle, int64_t rows, const int64_t *offsets,
                           const int64_t *outgoing, int64_t *lcc, int64_t *moments) noexcept {
    try {
        auto &c = *static_cast<Context *>(handle);
        for (int64_t i = 0; i < rows; ++i) {
            std::vector<int64_t> out(outgoing + offsets[i], outgoing + offsets[i + 1]);
            const auto value = c.restore(out);
            lcc[i] = value.first;
            moments[i] = value.second;
        }
        return 0;
    } catch (...) {
        return -1;
    }
}
// Full BFS for initial deletion sets.
int fragment_full_batch(void *handle, int64_t rows, const int64_t *offsets, const int64_t *removed,
                        int64_t *lcc) noexcept {
    try {
        auto &c = *static_cast<Context *>(handle);
        std::vector<uint8_t> seen(c.n);
        std::vector<int64_t> stack;
        for (int64_t row = 0; row < rows; ++row) {
            std::fill(seen.begin(), seen.end(), 0);
            lcc[row] = 0;
            for (auto i = offsets[row]; i < offsets[row + 1]; ++i) {
                if (removed[i] < 0 || removed[i] >= c.n)
                    return -2;
                seen[removed[i]] = 1;
            }
            for (int64_t start = 0; start < c.n; ++start) {
                if (seen[start])
                    continue;
                int64_t mass = 0;
                seen[start] = 1;
                stack.push_back(start);
                while (!stack.empty()) {
                    auto u = stack.back();
                    stack.pop_back();
                    ++mass;
                    for (auto e = c.ptr[u]; e < c.ptr[u + 1]; ++e)
                        if (!seen[c.col[e]]) {
                            seen[c.col[e]] = 1;
                            stack.push_back(c.col[e]);
                        }
                }
                lcc[row] = std::max(lcc[row], mass);
            }
        }
        return 0;
    } catch (...) {
        return -1;
    }
}
}
