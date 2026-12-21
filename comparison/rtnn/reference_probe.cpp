// Run the unmodified camera.cu and geometry.cu radius programs on the same
// Morton-ordered points and already-built GAS as the SPH adapter.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "rtnn_params.h"
#include <optix.h>
#include <optix_stubs.h>
#include "optix_host.h"
// Rename the unused ParticleType enumerator that collides with Win32 POINT.
#define POINT RTNN_PARTICLE_POINT
#include <optixNSearch.h>
#undef POINT

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace sph {
namespace {

void require(OptixResult result)
{
    if (result != OPTIX_SUCCESS)
        throw std::runtime_error(std::string("Reference probe: ") + optixGetErrorName(result));
}

void require(cudaError_t result)
{
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) Header
{
    char data[OPTIX_SBT_RECORD_HEADER_SIZE];
};

struct Probe
{
    OptixModule modules[2]{};
    OptixProgramGroup groups[5]{};
    OptixPipeline pipeline{};
    OptixShaderBindingTable tables[2]{};
    Header *headers{};
    Params *device{};
    cudaEvent_t begin{}, end{};

    ~Probe()
    {
        if (end) cudaEventDestroy(end);
        if (begin) cudaEventDestroy(begin);
        if (device) cudaFree(device);
        if (headers) cudaFree(headers);
        if (pipeline) optixPipelineDestroy(pipeline);
        for (auto group : groups) if (group) optixProgramGroupDestroy(group);
        for (auto module : modules) if (module) optixModuleDestroy(module);
    }

    void init(OptixDeviceContext context)
    {
        OptixPipelineCompileOptions compile{};
        compile.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
        compile.numPayloadValues = 8;
        compile.numAttributeValues = 2;
        compile.pipelineLaunchParamsVariableName = "params";
        compile.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM;
        OptixModuleCompileOptions opts{};
        opts.maxRegisterCount = 100;
        opts.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;
        const char *paths[]{GSPH_PROBE_CAMERA, GSPH_PROBE_GEOMETRY};
        for (int i = 0; i < 2; ++i)
        {
            std::ifstream f(paths[i], std::ios::binary);
            if (!f) throw std::runtime_error("Missing reference probe PTX.");
            const std::string ptx{std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
            require(optixModuleCreateFromPTX(context, &opts, &compile, ptx.data(), ptx.size(),
                                              nullptr, nullptr, &modules[i]));
        }

        OptixProgramGroupDesc desc[5]{};
        desc[0].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
        for (int i = 0; i < 2; ++i)
        {
            auto &ray = desc[1 + i];
            auto &hit = desc[3 + i];
            ray.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
            ray.raygen.module = modules[0];
            ray.raygen.entryFunctionName = i ? "__raygen__count" : "__raygen__radius";
            hit.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
            hit.hitgroup.moduleIS = modules[1 - i];
            hit.hitgroup.entryFunctionNameIS = i ? "__intersection__count" : "__intersection__sphere_radius";
        }
        desc[3].hitgroup.moduleAH = modules[1];
        desc[3].hitgroup.entryFunctionNameAH = "__anyhit__terminateRay";
        OptixProgramGroupOptions options{};
        require(optixProgramGroupCreate(context, desc, 5, &options, nullptr, nullptr, groups));
        OptixPipelineLinkOptions link{};
        link.maxTraceDepth = 1;
        link.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;
        require(optixPipelineCreate(context, &compile, &link, groups, 5, nullptr, nullptr, &pipeline));

        Header host[5]{};
        setRtnnStackSize(pipeline, groups, 5);
        for (int i = 0; i < 5; ++i)
        {
            require(optixSbtRecordPackHeader(groups[i], &host[i]));
        }
        require(cudaMalloc(&headers, sizeof(host)));
        require(cudaMemcpy(headers, host, sizeof(host), cudaMemcpyHostToDevice));
        for (int i = 0; i < 2; ++i)
        {
            auto &t = tables[i];
            t.missRecordBase = reinterpret_cast<CUdeviceptr>(headers);
            t.raygenRecord = reinterpret_cast<CUdeviceptr>(headers + 1 + i);
            t.hitgroupRecordBase = reinterpret_cast<CUdeviceptr>(headers + 3 + i);
            t.missRecordStrideInBytes = t.hitgroupRecordStrideInBytes = sizeof(Header);
            t.missRecordCount = t.hitgroupRecordCount = 1;
        }
        require(cudaMalloc(&device, 2 * sizeof(Params)));
        require(cudaEventCreate(&begin));
        require(cudaEventCreate(&end));
    }

    void run(const RtnnParams &input, unsigned count, cudaStream_t stream, unsigned k)
    {
        // The reference device code uses queryIdx * limit in uint32.
        // Two equal batches keep the row offset in range for K=1280.
        const unsigned batch = count / 2;
        const unsigned stride = k ? k : 2;
        Params launch[2]{};
        for (unsigned b = 0; b < 2; ++b)
        {
            auto &p = launch[b];
            p.points = const_cast<float3 *>(input.points);
            p.queries = p.points + b * batch;
            p.frame_buffer = input.neighbors + size_t(b) * batch * stride;
            p.radius = input.physics.kernel;
            p.mode = PRECISE;
            p.limit = k;
            p.handle = input.handle;
        }
        require(cudaMemcpy(device, launch, sizeof(launch), cudaMemcpyHostToDevice));
        require(cudaMemsetAsync(input.neighbors, 0xff, size_t(count) * stride * sizeof(unsigned), stream));
        for (int rep = 0; rep < 12; ++rep)
        {
            if (rep == 2) require(cudaEventRecord(begin, stream));
            for (int b = 0; b < 2; ++b)
                require(optixLaunch(pipeline, stream, reinterpret_cast<CUdeviceptr>(device + b),
                                    sizeof(Params), &tables[k == 0], batch, 1, 1));
        }
        require(cudaEventRecord(end, stream));
        require(cudaEventSynchronize(end));
        float ms;
        require(cudaEventElapsedTime(&ms, begin, end));

        // Validate after timing. Original radius search includes the query itself.
        constexpr unsigned chunk = 16384;
        std::vector<unsigned> host(chunk * stride);
        std::uint64_t hits = 0, calls = 0;
        for (unsigned start = 0; start < count; start += chunk)
        {
            const unsigned n = std::min(chunk, count - start);
            require(cudaMemcpy(host.data(), input.neighbors + size_t(start) * stride,
                               n * stride * sizeof(unsigned), cudaMemcpyDeviceToHost));
            for (unsigned i = 0; i < n; ++i)
            {
                const auto *row = host.data() + i * stride;
                if (k)
                    hits += std::find(row, row + k, ~0u) - row;
                else
                {
                    calls += row[0];
                    hits += row[1];
                }
            }
        }
        const std::uint64_t expected = k == 50 ? std::uint64_t(count) * k
            : 4648786440ull + (k ? count : 0);
        if (hits != expected)
            throw std::runtime_error("Unexpected reference probe hits: " + std::to_string(hits));
        std::cout << "Probe " << (k ? "original" : "count") << " K " << k
                  << " hits " << hits << " IS_calls " << calls << " ms " << ms / 10 << std::endl;
    }
};

} // namespace

void referenceProbe(OptixDeviceContext context, const RtnnParams &params, unsigned count,
                    cudaStream_t stream)
{
    if (count != 3944312 || params.capacity != 1280 || params.ray_to_query || params.transposed)
        throw std::runtime_error("Use default frame 1, 1280 slots, Morton only, query-major.");
    require(cudaStreamSynchronize(stream));
    Probe probe;
    probe.init(context);
    for (unsigned k : {50u, 0u, 1280u, 1280u, 0u, 50u})
        probe.run(params, count, stream, k);
}

} // namespace sph
