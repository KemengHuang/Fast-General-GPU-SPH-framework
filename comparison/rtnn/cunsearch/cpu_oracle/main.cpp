#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>
#include <TreeNSearch>

// CPU correctness oracle only. Keep the upstream inclusive radius and self
// exclusion semantics intact, including distinct points at the same position.
int main(int argc, char **argv)
try
{
    static_assert(sizeof(float) == 4);
    if (argc != 4)
        throw std::runtime_error("Usage: tree_oracle <snapshot.bin> <radius> <out.counts>");
    char *end = nullptr;
    const float radius = std::strtof(argv[2], &end);
    if (*end || !(radius > 0) || !std::isfinite(radius * radius))
        throw std::runtime_error("Invalid search radius");

    // replay.h stores three entire arrays. Only the first (float4 positions)
    // is needed. TreeNSearch takes packed xyz triples in original point order.
    std::ifstream input(argv[1], std::ios::binary | std::ios::ate);
    const std::streamoff bytes = input.tellg();
    if (bytes <= 0 || bytes % 44 || bytes / 44 > std::numeric_limits<int>::max() / 3)
        throw std::runtime_error("Expected a nonempty replay.h snapshot of 44*N bytes");
    const int n = static_cast<int>(bytes / 44);
    std::vector<float> points(4ull * n);
    input.seekg(0);
    if (!input.read(reinterpret_cast<char *>(points.data()), 16ll * n))
        throw std::runtime_error("Error reading snapshot positions");
    for (int i = 0; i < n; ++i)
        for (int axis = 0; axis < 3; ++axis)
            points[3ull * i + axis] = points[4ull * i + axis];

    tns::TreeNSearch search;
    search.set_n_threads(std::min({6, n, omp_get_max_threads()}));
    search.set_search_radius(radius);
    search.set_cell_size(1.5f * radius);
    search.set_recursion_cap(1000);
    const int id = search.add_point_set(points.data(), n);
    search.set_active_search(id, id, true);
    search.run();

    std::uint64_t total = 0;
    std::vector<std::uint32_t> counts(n);
    for (int i = 0; i < n; ++i)
    {
        const int count = search.get_neighborlist(id, id, i).size();
        if (count < 0 || count >= n)
            throw std::runtime_error("Unexpected TreeNSearch neighbor count");
        counts[i] = count;
        total += count;
    }
    std::ofstream output(argv[3], std::ios::binary);
    output.write(reinterpret_cast<const char *>(counts.data()), 4ll * n);
    output.close();
    if (!output) throw std::runtime_error("Error writing count array");
    std::cout << n << " points, " << total << " directed neighbors, "
              << search.get_n_threads() << " CPU threads\n";
    return 0;
}
catch (const std::exception &e)
{
    std::cerr << e.what() << '\n';
    return 1;
}
