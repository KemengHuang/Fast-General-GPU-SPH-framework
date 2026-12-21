#pragma once
#include "state.h"
#include "grid.h"
#include "func.h"
#include "../validation.h"
#include <cstring>
#include <optional>

struct Launch
{
    Params *parameters = nullptr;
    cudaEvent_t start{}, stop{};
};

static std::vector<Launch> launches;

void prepare(RTNNState &state)
{
    if (state.autoCR || state.partition || state.pointSortMode || state.querySortMode)
    {
        GridInfo info;
        genGridInfo(state, state.numPoints, info);
        size_t cells = size_t(info.GridDimension.x) * info.GridDimension.y * info.GridDimension.z;
        size_t bytes = cells * sizeof(unsigned) * (state.partition ? 3 : 2);
        size_t available = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&available, &total));
        std::cout << "grid_cells " << cells << " grid_bytes " << bytes
                  << " free_bytes " << available << '\n';
        if (const char *infoOnly = std::getenv("RTNN_GRID_INFO_ONLY"); infoOnly && *infoOnly == '1')
            std::exit(0);
        if (cells > UINT_MAX || bytes > available)
            throw std::runtime_error("Grid exceeds uint32 index or free memory budget. Use -ac 0 or -gmu.");
    }
    launches.resize(state.maxBatchCount);
    for (auto &l : launches)
    {
        CUDA_CHECK(cudaEventCreate(&l.start));
        CUDA_CHECK(cudaEventCreate(&l.stop));
    }
}

void beforeLaunch(RTNNState &state, int b)
{
    if (state.params.mode == NOTEST) return;
    launches[b].parameters = state.d_params;
    CUDA_CHECK(cudaEventRecord(launches[b].start, state.stream[b]));
}

void afterLaunch(RTNNState &state, int b)
{
    if (state.params.mode != NOTEST)
        CUDA_CHECK(cudaEventRecord(launches[b].stop, state.stream[b]));
}

// Each call to launchSubframe allocates its own Params, retained until cleanup.
// Reuse only the final launch for each nonempty batch, including its output.
static float replay(RTNNState &state, const std::vector<int> &active, int reps)
{
    const int lead = active.front();
    const auto clock = state.stream[lead];
    const auto start = launches[lead].start;
    const auto stop = launches[lead].stop;
    auto launchAll = [&] {
        for (int b : active)
        {
            OPTIX_CHECK(optixLaunch(state.pipeline[b], state.stream[b],
                reinterpret_cast<CUdeviceptr>(launches[b].parameters), sizeof(Params),
                &state.sbt, state.numActQueries[b], 1, 1));
        }
    };
    auto join = [&] {
        for (int b : active)
        {
            if (b == lead) continue;
            CUDA_CHECK(cudaEventRecord(launches[b].stop, state.stream[b]));
            CUDA_CHECK(cudaStreamWaitEvent(clock, launches[b].stop, 0));
        }
    };
    for (int i = 0; i < 10; ++i) launchAll();
    join();
    CUDA_CHECK(cudaEventRecord(start, clock));
    for (int b : active)
    {
        if (b == lead) continue;
        CUDA_CHECK(cudaStreamWaitEvent(state.stream[b], start, 0));
    }
    for (int i = 0; i < reps; ++i) launchAll();
    join();
    CUDA_CHECK(cudaEventRecord(stop, clock));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float elapsed;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed, start, stop));
    return elapsed / reps;
}

void results(RTNNState &state)
{
    const char *arg = std::getenv("RTNN_QUERY_REPEATS");
    const int reps = arg ? std::atoi(arg) : 0;
    double query_ms = 0;
    std::vector<int> active;
    for (int b = 0; b < state.numOfBatches; ++b)
    {
        if (!state.numActQueries[b]) continue;
        const auto &l = launches[b];
        if (!l.parameters) throw std::runtime_error("Missing final query launch");
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, l.start, l.stop));
        query_ms += ms;
        active.push_back(b);
    }
    if (active.empty()) throw std::runtime_error("No active query batches");
    const float warm_ms = reps > 0 ? replay(state, active, reps) : 0.f;
    std::cout << "active_batches " << active.size() << '\n';
    // Check the original host result, never the overwritten replay output.
    std::optional<basic::Validation> validation;
    const char *validate = std::getenv("RTNN_VALIDATE");
    if (validate && std::strcmp(validate, "1") == 0)
        validation.emplace(state.numPoints, state.knn, state.gRadius);
    std::uint64_t hits = 0;
    const bool printPairs = state.numQueries <= 32 && state.numPoints <= 32;
    std::vector<float3> points;
    if (printPairs || validation)
    {
        points.resize(state.numPoints);
        CUDA_CHECK(cudaMemcpy(points.data(), state.params.points,
                              sizeof(float3) * points.size(), cudaMemcpyDeviceToHost));
    }
    for (int b : active)
    {
        unsigned nq = state.numActQueries[b];
        std::vector<float3> queries;
        if (printPairs || validation)
        {
            queries.resize(nq);
            CUDA_CHECK(cudaMemcpy(queries.data(), state.d_actQs[b],
                                  sizeof(float3) * nq, cudaMemcpyDeviceToHost));
        }
        const auto *out = static_cast<unsigned *>(state.h_res[b]);
        for (unsigned i = 0; i < nq; ++i)
        {
            const auto *row = out + size_t(i) * state.knn;
            if (validation) validation->add(queries[i], points.data(), row);
            for (unsigned j = 0; j < state.knn; ++j)
            {
                unsigned id = row[j];
                if (id == UINT_MAX) break;
                if (id >= state.numPoints) throw std::runtime_error("Out-of-range result");
                ++hits;
                if (printPairs)
                {
                    auto q = queries[i], p = points[id];
                    std::printf("pair %.9g %.9g %.9g %.9g %.9g %.9g\n", q.x, q.y, q.z, p.x, p.y, p.z);
                }
            }
        }

    }
    if (validation) validation->finish();
    std::cout << "hits " << hits << "\nquery_ms " << query_ms << '\n';
    if (reps > 0) std::cout << "warm_query_ms " << warm_ms << '\n';
    for (auto &l : launches)
    {
        CUDA_CHECK(cudaEventDestroy(l.start));
        CUDA_CHECK(cudaEventDestroy(l.stop));
    }
}
