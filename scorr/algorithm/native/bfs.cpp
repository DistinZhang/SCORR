#include <algorithm>
#include <cstdint>
#include <vector>
// Independent full residual-graph BFS; no quotient, cache, or search code.
extern "C" int64_t audit_lcc(int64_t n, const int64_t *offsets, const int64_t *neighbors,
                             const uint8_t *removed) {
    std::vector<uint8_t> seen(removed, removed + n);
    std::vector<int64_t> queue(n);
    int64_t largest = 0;
    for (int64_t u = 0; u < n; ++u)
        if (!seen[u]) {
            int64_t head = 0, tail = 0;
            queue[tail++] = u;
            seen[u] = 1;
            while (head < tail) {
                auto x = queue[head++];
                for (auto j = offsets[x]; j < offsets[x + 1]; ++j) {
                    auto v = neighbors[j];
                    if (!seen[v]) {
                        seen[v] = 1;
                        queue[tail++] = v;
                    }
                }
            }
            largest = std::max(largest, tail);
        }
    return largest;
}
