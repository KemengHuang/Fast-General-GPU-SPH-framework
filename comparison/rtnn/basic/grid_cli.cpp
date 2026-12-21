// Same-file RTNN radius search using the project's hybrid grid. No SPH passes.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "grid_range.h"
#include "validation.h"
#include "solver/kernel_dispatch.cuh"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

int execute(int argc, char **argv)
{
    std::string file;
    unsigned k = 50;
    float radius = 2.f;
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        if (++i >= argc) throw std::runtime_error("Option needs a value.");
        if (arg == "-f") file = argv[i];
        else if (arg == "-k") k = std::stoul(argv[i]);
        else if (arg == "-r") radius = std::stof(argv[i]);
        else throw std::runtime_error("Use -f file [-r radius] [-k limit].");
    }
    if (!k || !std::isnormal(radius * radius) || radius <= 0.f)
        throw std::runtime_error("Invalid radius or limit.");
    std::ifstream input(file);
    if (!input) throw std::runtime_error("Cannot read input point cloud.");
    std::vector<float4> points;
    float3 hi{};
    std::string line;
    while (std::getline(input, line))
    {
        double x, y, z;
        char trailing;
        if (std::sscanf(line.c_str(), "%lf,%lf,%lf %c", &x, &y, &z, &trailing) != 3)
            throw std::runtime_error("Expected x,y,z per line.");
        const auto p = make_float4(float(x), float(y), float(z), 0.f);
        if (!(p.x >= 0 && p.y >= 0 && p.z >= 0) || !std::isfinite(p.x + p.y + p.z))
            throw std::runtime_error("The grid benchmark expects nonnegative finite coordinates.");
        points.push_back(p);
        hi.x = std::max(hi.x, p.x);
        hi.y = std::max(hi.y, p.y);
        hi.z = std::max(hi.z, p.z);
    }
    if (points.empty() || points.size() > (INT_MAX - 64) / k)
        throw std::runtime_error("Invalid point or result count.");
    const unsigned n = static_cast<unsigned>(points.size());
    auto dim = [radius](float x) {
        const double size = std::floor(double(x) / radius) + 1;
        if (size > USHRT_MAX / 4) throw std::runtime_error("Grid dimension out of range.");
        return static_cast<unsigned short>(size);
    };
    sph::SystemParameter params{};
    params.kernel = params.cell_size = radius;
    params.kernel_2 = radius * radius;
    params.inv_cell_size = 1.f / radius;
    params.grid_size = make_ushort3(dim(hi.x), dim(hi.y), dim(hi.z));
    const auto dims = params.grid_size;
    if (size_t(dims.x) * dims.y * dims.z > (INT_MAX - 1) / 64)
        throw std::runtime_error("Grid too large.");
    CUDA_SAFE_CALL(cudaSetDevice(0));
    sph::transSysParaToDevice(&params);
    sph::ParticleBufferObject primary(n, sph::kBuffTypeDevice);
    auto &buf = primary.get_buff_list();
    CUDA_SAFE_CALL(cudaMemcpy(buf.position_d, points.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
    // The existing grid sorter permutes these fields with the positions.
    CUDA_SAFE_CALL(cudaMemset(buf.evaluated_velocity, 0, n * sizeof(float4)));
    CUDA_SAFE_CALL(cudaMemset(buf.velocity, 0, n * sizeof(float3)));
    cudaEvent_t begin{}, end{};
    CUDA_SAFE_CALL(cudaEventCreate(&begin));
    CUDA_SAFE_CALL(cudaEventCreate(&end));
    CUDA_SAFE_CALL(cudaDeviceSynchronize());

    // Match RTNN's "total search time": uploaded inputs to host-visible result.
    const auto start = Clock::now();
    sph::ParticleBufferObject alternate(n, sph::kBuffTypeDevice);
    sph::Arrangement grid(primary, alternate, n, n, params.inv_cell_size, dims);
    grid.arrangeHybridFrame();
    const size_t bytes = size_t(n) * k * sizeof(unsigned);
    unsigned *ids = nullptr, *host = nullptr;
    CUDA_SAFE_CALL(cudaMalloc(&ids, bytes));
    CUDA_SAFE_CALL(cudaMemsetAsync(ids, 0xff, bytes));
    auto launch = [&] {
        sph::gridRange(grid, primary.get_buff_list(), n, ids, nullptr, k, nullptr,
                       sph::RangeMode::Bounded);
    };
    CUDA_SAFE_CALL(cudaEventRecord(begin));
    launch();
    CUDA_SAFE_CALL(cudaEventRecord(end));
    CUDA_SAFE_CALL(cudaMallocHost(&host, bytes));
    CUDA_SAFE_CALL(cudaMemcpyAsync(host, ids, bytes, cudaMemcpyDeviceToHost));
    CUDA_SAFE_CALL(cudaDeviceSynchronize());
    const auto stop = Clock::now();
    float queryMs;
    CUDA_SAFE_CALL(cudaEventElapsedTime(&queryMs, begin, end));
    std::cout << std::setprecision(9)
              << "time total search time: " << std::chrono::duration<double, std::milli>(stop - start).count()
              << " ms\nquery_ms " << queryMs << "\n";

    if (const auto *var = std::getenv("RTNN_QUERY_REPEATS"))
    {
        const int repeats = std::stoi(var);
        if (repeats <= 0) throw std::runtime_error("Expected positive RTNN_QUERY_REPEATS.");
        for (int i = 0; i < 10; ++i) launch();
        CUDA_SAFE_CALL(cudaEventRecord(begin));
        for (int i = 0; i < repeats; ++i) launch();
        CUDA_SAFE_CALL(cudaEventRecord(end));
        CUDA_SAFE_CALL(cudaEventSynchronize(end));
        CUDA_SAFE_CALL(cudaEventElapsedTime(&queryMs, begin, end));
        std::cout << "warm_query_ms " << queryMs / repeats << "\n";
    }

    // Check the actual first result after all timing. IDs index the sorted points.
    CUDA_SAFE_CALL(cudaMemcpy(points.data(), primary.get_buff_list().position_d,
                              n * sizeof(float4), cudaMemcpyDeviceToHost));
    basic::Validation check(n, k, radius);
    size_t hits = 0;
    for (unsigned i = 0; i < n; ++i)
    {
        const auto p = points[i];
        const auto *row = host + size_t(i) * k;
        const unsigned valid = check.add(p, points.data(), row);
        if (n <= 32)
            for (unsigned a = 0; a < valid; ++a)
            {
                const auto q = points[row[a]];
                std::cout << "pair " << p.x << ' ' << p.y << ' ' << p.z << ' '
                          << q.x << ' ' << q.y << ' ' << q.z << '\n';
            }
        if (n <= 4096)
        {
            unsigned exact = 0;
            for (const auto q : points)
            {
                const float x = p.x - q.x, y = p.y - q.y, z = p.z - q.z;
                exact += x*x + y*y + z*z < params.kernel_2;
            }
            if (valid != std::min(exact, k)) throw std::runtime_error("Wrong number of hits.");
        }
        hits += valid;
    }
    const auto *validate = std::getenv("RTNN_VALIDATE");
    if (validate && std::string(validate) == "1") check.finish();
    std::cout << "hits " << hits << "\nTRA " << grid.getTraParticleCount()
              << " SMS tasks " << grid.getSmsTaskCount() << '\n';
    CUDA_SAFE_CALL(cudaEventDestroy(end));
    CUDA_SAFE_CALL(cudaEventDestroy(begin));
    CUDA_SAFE_CALL(cudaFreeHost(host));
    CUDA_SAFE_CALL(cudaFree(ids));
    return 0;
}

} // namespace

int main(int argc, char **argv)
{
    try { return execute(argc, argv); }
    catch (const std::exception &e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
