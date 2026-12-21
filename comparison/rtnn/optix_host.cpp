// OptiX host adapter for the custom-primitive radius search used by
// horizon-research/RTNN (reference/rtnn/src/optixNSearch/optix.cpp).
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "optix_host.h"
#include "gpu_timing.h"
#if GSPH_HIPRT_OPTIX
#include "hiprt/params.h"
#elif GSPH_GRANIT
#include "granit/params.h"
#else
#include "rtnn_params.h"
#endif
#include <algorithm>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <optix_stack_size.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace sph {
namespace {

void check(OptixResult status, const char *action, const char *log = "")
{
    if (status != OPTIX_SUCCESS)
        throw std::runtime_error(std::string(action) + ": " + optixGetErrorName(status)
                                 + " (" + optixGetErrorString(status) + ") " + log);
}

void check(cudaError_t status, const char *action)
{
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(status));
}

void logMessage(unsigned int, const char *tag, const char *message, void *)
{
    std::fprintf(stderr, "[OptiX %s] %s\n", tag, message);
}

void initializeOptix()
{
    OptixResult status = optixInit();
#ifdef _WIN32
    // The 7.1 stubs discover the driver's DLL through an OpenGL registry
    // entry that can be absent on headless Windows installations.
    if (status == OPTIX_ERROR_LIBRARY_NOT_FOUND)
    {
        wchar_t path[32768];
        const DWORD size = GetEnvironmentVariableW(L"GSPH_NVOPTIX_DLL", path, 32768);
        if (size == 0 || size >= 32768 || !std::filesystem::path(path).is_absolute())
            throw std::runtime_error("OptiX could not locate nvoptix.dll. Set GSPH_NVOPTIX_DLL "
                                     "to its absolute path in the NVIDIA driver installation.");
        const HMODULE module = LoadLibraryExW(path, nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (!module)
            throw std::runtime_error("Loading GSPH_NVOPTIX_DLL failed with Windows error "
                                     + std::to_string(GetLastError()));
        const auto query = reinterpret_cast<OptixQueryFunctionTable_t *>(
            GetProcAddress(module, "optixQueryFunctionTable"));
        if (!query) throw std::runtime_error("Missing optixQueryFunctionTable in GSPH_NVOPTIX_DLL");
        status = query(OPTIX_ABI_VERSION, 0, nullptr, nullptr,
                       &g_optixFunctionTable, sizeof(g_optixFunctionTable));
    }
#endif
    if (status != OPTIX_SUCCESS)
        throw std::runtime_error("OptiX driver initialization (ABI " +
                                 std::to_string(OPTIX_ABI_VERSION) + ") failed: "
                                 + optixGetErrorName(status) + " (" + std::to_string(status) + ")");
}

struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) Record
{
    char header[OPTIX_SBT_RECORD_HEADER_SIZE];
};

// A pinned staging slot lives through the asynchronous transfer. Recycle
// completed slots without making the CPU wait for preceding frames.
struct Upload
{
    void *data = nullptr;
    void *device = nullptr;
    cudaEvent_t ready = nullptr;
    bool valid = false;
    ~Upload()
    {
        if (ready) cudaEventDestroy(ready);
        if (device) cudaFree(device);
        if (data) cudaFreeHost(data);
    }
};

} // namespace

// OptiX 7.1 defines the stack helpers with external linkage in its header.
// Keep their definitions in this one translation unit for both pipelines.
void setRtnnStackSize(OptixPipeline pipeline, const OptixProgramGroup *groups, unsigned count)
{
    OptixStackSizes stack{};
    for (unsigned i = 0; i < count; ++i)
#if OPTIX_VERSION >= 70700
        check(optixUtilAccumulateStackSizes(groups[i], &stack, pipeline), "OptiX program stack");
#else
        check(optixUtilAccumulateStackSizes(groups[i], &stack), "OptiX program stack");
#endif
    unsigned int traversal, state, continuation;
    check(optixUtilComputeStackSizes(&stack, 1, 0, 0, &traversal, &state, &continuation),
          "OptiX stack sizing");
    check(optixPipelineSetStackSize(pipeline, traversal, state, continuation, 1),
          "OptiX pipeline stack");
}

struct RtnnTrace::Impl
{
    OptixDeviceContext context{};
    OptixModule module{};
    OptixPipeline pipeline{};
    static constexpr int passCount = static_cast<int>(RtnnPass::Count);
    enum { Miss, GroupCount = 1 + 2 * passCount };
    static int rayIndex(int i) { return 1 + 2 * i; }
    static int hitIndex(int i) { return 2 + 2 * i; }
    OptixProgramGroup groups[GroupCount]{};
    Record *records = nullptr;
    OptixShaderBindingTable sbt[passCount]{};
    OptixBuildInput input{};
    OptixAccelBuildOptions options{};
    OptixAccelBufferSizes sizes{};
    CUdeviceptr boxes{};
    unsigned int flags = OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL;
    void *scratch = nullptr;
    void *gas = nullptr;
    std::vector<std::unique_ptr<Upload>> uploads;
#if GSPH_KERNEL_TIMING
    // OptiX launches are opaque to CUDA 13.2 concurrent-kernel activity.
    // Bracket only the device work, after allocation and parameter upload.
    struct Span
    {
        const char *label;
        cudaEvent_t begin{}, end{};
    };
    std::vector<Span> spans;
    void beginSpan(const char *name, cudaStream_t stream)
    {
        auto &span = spans.emplace_back();
        span.label = name;
        check(cudaEventCreate(&span.begin), "OptiX event");
        check(cudaEventCreate(&span.end), "OptiX event");
        timing::phase(timing::Auxiliary);
        check(cudaEventRecord(span.begin, stream), "OptiX event start");
    }
    void endSpan(cudaStream_t stream)
    {
        check(cudaEventRecord(spans.back().end, stream), "OptiX event end");
    }
#endif

    ~Impl()
    {
        // Also covers failures after a partial initialization or launch.
        if (context) cudaDeviceSynchronize();
#if GSPH_KERNEL_TIMING
        for (const auto &span : spans)
        {
            float elapsed = -1.f;
            if (cudaEventElapsedTime(&elapsed, span.begin, span.end) == cudaSuccess)
                std::printf("GPU_OPTIX %s %.9g\n", span.label, elapsed);
            cudaEventDestroy(span.begin);
            cudaEventDestroy(span.end);
        }
#endif
        if (pipeline) optixPipelineDestroy(pipeline);
        for (auto group : groups)
            if (group) optixProgramGroupDestroy(group);
        if (module) optixModuleDestroy(module);
        if (records) cudaFree(records);
        if (gas) cudaFree(gas);
        if (scratch) cudaFree(scratch);
        if (context) optixDeviceContextDestroy(context);
    }

    void createPipeline(const char *path)
    {
        std::ifstream file(path, std::ios::binary);
        if (!file) throw std::runtime_error(std::string("Cannot open PTX: ") + path);
        const std::string ptx{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};

        OptixModuleCompileOptions moduleOptions{};
        moduleOptions.optLevel = OPTIX_COMPILE_OPTIMIZATION_LEVEL_3;
        moduleOptions.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;
        OptixPipelineCompileOptions compile{};
        compile.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
#if GSPH_HIPRT_OPTIX
        compile.numPayloadValues = 14; // force sums and the current particle's velocity/pressure
        compile.numAttributeValues = 4; // squared distance and displacement
#else
        compile.numPayloadValues = 8;
        compile.numAttributeValues = 2;
#endif
        compile.pipelineLaunchParamsVariableName = "params";
        compile.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM;

        char log[8192]{};
        size_t length = sizeof(log);
#if OPTIX_VERSION >= 70700
        check(optixModuleCreate(context, &moduleOptions, &compile, ptx.data(),
#else
        check(optixModuleCreateFromPTX(context, &moduleOptions, &compile, ptx.data(),
#endif
                                       ptx.size(), log, &length, &module), "OptiX module", log);

        OptixProgramGroupDesc desc[GroupCount]{};
        desc[Miss].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
#if GSPH_HIPRT_OPTIX
        const char *rayNames[passCount] = {"__raygen__density", "__raygen__force",
                                          "__raygen__density_fused", "__raygen__force_fused"};
        const char *hitNames[passCount] = {"__intersection__density", "__intersection__force",
                                          "__intersection__density_fused", "__intersection__force_fused"};
#elif GSPH_GRANIT
        const char *rayNames[passCount] = {"__raygen__neighbors"};
        const char *hitNames[passCount] = {"__intersection__neighbors"};
#else
        const char *rayNames[passCount] = {"__raygen__density", "__raygen__force", "__raygen__first_hit", "__raygen__range"};
        const char *hitNames[passCount] = {"__intersection__density", "__intersection__force", "__intersection__first_hit", "__intersection__range"};
#endif
        for (int i = 0; i < passCount; ++i)
        {
            auto &ray = desc[rayIndex(i)];
            ray.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
            ray.raygen.module = module;
            ray.raygen.entryFunctionName = rayNames[i];
            auto &hit = desc[hitIndex(i)];
            hit.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
            hit.hitgroup.moduleIS = module;
            hit.hitgroup.entryFunctionNameIS = hitNames[i];
#if GSPH_HIPRT_OPTIX
            if (i < static_cast<int>(RtnnPass::DensityFused))
            {
                hit.hitgroup.moduleAH = module;
                hit.hitgroup.entryFunctionNameAH = i ? "__anyhit__force" : "__anyhit__density";
            }
#elif GSPH_GRANIT
            hit.hitgroup.moduleAH = module;
            hit.hitgroup.entryFunctionNameAH = "__anyhit__neighbors";
#endif
        }
        OptixProgramGroupOptions groupOptions{};
        length = sizeof(log);
        check(optixProgramGroupCreate(context, desc, GroupCount, &groupOptions,
                                      log, &length, groups), "OptiX program groups", log);

        OptixPipelineLinkOptions link{};
        link.maxTraceDepth = 1;
#if OPTIX_VERSION < 70700
        link.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;
#endif
        length = sizeof(log);
        check(optixPipelineCreate(context, &compile, &link, groups, GroupCount,
                                  log, &length, &pipeline), "OptiX pipeline", log);

        setRtnnStackSize(pipeline, groups, GroupCount);
        Record host[GroupCount]{};
        for (int i = 0; i < GroupCount; ++i)
        {
            check(optixSbtRecordPackHeader(groups[i], &host[i]), "OptiX SBT header");
        }
        check(cudaMalloc(&records, sizeof(host)), "Allocate SBT");
        check(cudaMemcpy(records, host, sizeof(host), cudaMemcpyHostToDevice), "Upload SBT");
        for (int i = 0; i < passCount; ++i)
        {
            auto &table = sbt[i];
            table.raygenRecord = reinterpret_cast<CUdeviceptr>(records + (rayIndex(i)));
            table.hitgroupRecordBase = reinterpret_cast<CUdeviceptr>(records + (hitIndex(i)));
            table.missRecordBase = reinterpret_cast<CUdeviceptr>(records + Miss);
            table.hitgroupRecordStrideInBytes = table.missRecordStrideInBytes = sizeof(Record);
            table.hitgroupRecordCount = table.missRecordCount = 1;
        }
    }

    Upload *allocateSlot()
    {
        auto *slot = uploads.emplace_back(std::make_unique<Upload>()).get();
        check(cudaMallocHost(&slot->data, sizeof(TraceParams)), "Allocate pinned launch parameters");
        check(cudaMalloc(&slot->device, sizeof(TraceParams)), "Allocate launch parameters");
        check(cudaEventCreateWithFlags(&slot->ready, cudaEventDisableTiming), "Create upload event");
        return slot;
    }

    CUdeviceptr upload(const TraceParams &value, cudaStream_t stream)
    {
        // Usually the two ping-pong particle buffers are the only two sets
        // of addresses. Retain one device copy for each across frames.
        Upload *slot = nullptr;
        for (const auto &entry : uploads)
        {
            if (!entry->valid) slot = entry.get();
            else if (std::memcmp(entry->data, &value, sizeof(value)) == 0)
                return reinterpret_cast<CUdeviceptr>(entry->device);
        }
        for (const auto &entry : uploads)
        {
            if (slot) break;
            const auto status = cudaEventQuery(entry->ready);
            if (status == cudaErrorNotReady) continue;
            check(status, "Query parameter upload");
            slot = entry.get();
            break;
        }
        if (!slot) slot = allocateSlot();
        std::memcpy(slot->data, &value, sizeof(value));
        check(cudaMemcpyAsync(slot->device, slot->data, sizeof(value), cudaMemcpyHostToDevice, stream),
              "Upload OptiX launch parameters");
        check(cudaEventRecord(slot->ready, stream), "Record parameter upload");
        slot->valid = true;
        return reinterpret_cast<CUdeviceptr>(slot->device);
    }
};

RtnnTrace::RtnnTrace(unsigned int particle_count, bool fastBuild, const char *ptxPath) : impl_(std::make_unique<Impl>())
{
    auto &s = *impl_;
    check(cudaFree(nullptr), "Initialize CUDA");
    initializeOptix();
    OptixDeviceContextOptions contextOptions{};
    contextOptions.logCallbackFunction = logMessage;
    contextOptions.logCallbackLevel = 2;
    check(optixDeviceContextCreate(nullptr, &contextOptions, &s.context), "Create OptiX context");
    s.createPipeline(ptxPath ? ptxPath : GSPH_RTNN_PTX_PATH);
    s.allocateSlot();
    s.allocateSlot();

    s.input.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
    auto &primitives = s.input.customPrimitiveArray;
    primitives.aabbBuffers = &s.boxes;
    primitives.numPrimitives = particle_count;
    primitives.numSbtRecords = 1;
    primitives.flags = &s.flags;
    s.options.buildFlags = fastBuild ? OPTIX_BUILD_FLAG_PREFER_FAST_BUILD : OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
#if GSPH_GRANIT
    s.options.buildFlags |= OPTIX_BUILD_FLAG_ALLOW_UPDATE;
#endif
    s.options.operation = OPTIX_BUILD_OPERATION_BUILD;
    check(optixAccelComputeMemoryUsage(s.context, &s.options, &s.input, 1, &s.sizes),
          "Query RTNN GAS sizes");
    s.sizes.tempSizeInBytes = std::max(s.sizes.tempSizeInBytes, s.sizes.tempUpdateSizeInBytes);
    check(cudaMalloc(&s.scratch, s.sizes.tempSizeInBytes), "Allocate RTNN GAS scratch");
    check(cudaMalloc(&s.gas, s.sizes.outputSizeInBytes), "Allocate RTNN GAS");
}

RtnnTrace::~RtnnTrace() = default;

OptixTraversableHandle RtnnTrace::build(const OptixAabb *aabbs, cudaStream_t stream, bool refit)
{
    auto &s = *impl_;
    s.options.operation = refit ? OPTIX_BUILD_OPERATION_UPDATE : OPTIX_BUILD_OPERATION_BUILD;
    s.boxes = reinterpret_cast<CUdeviceptr>(aabbs);
    OptixTraversableHandle result{};
#if GSPH_KERNEL_TIMING
    s.beginSpan("build", stream);
#endif
    check(optixAccelBuild(s.context, stream, &s.options, &s.input, 1,
                          reinterpret_cast<CUdeviceptr>(s.scratch), s.sizes.tempSizeInBytes,
                          reinterpret_cast<CUdeviceptr>(s.gas), s.sizes.outputSizeInBytes,
                          &result, nullptr, 0), "Rebuild RTNN GAS");
#if GSPH_KERNEL_TIMING
    s.endSpan(stream);
#endif
    return result;
}

void RtnnTrace::launch(RtnnPass pass, const TraceParams &value, unsigned int count,
                       cudaStream_t stream)
{
    auto &s = *impl_;
#ifdef GSPH_PROBE_CAMERA
    if (pass == RtnnPass::Density)
    {
        const char *probe = std::getenv("GSPH_RTNN_PROBE");
        if (probe && std::strcmp(probe, "1") == 0)
        {
            referenceProbe(s.context, value, count, stream);
        }
    }
#endif
    const CUdeviceptr params = s.upload(value, stream);
#if GSPH_KERNEL_TIMING
#if GSPH_HIPRT_OPTIX
    s.beginSpan(pass == RtnnPass::Density || pass == RtnnPass::DensityFused ? "density" : "force", stream);
#elif GSPH_GRANIT
#if GSPH_GRANIT_SINGLE_PASS
    s.beginSpan("count", stream);
#else
    s.beginSpan(value.ids ? "scatter" : "count", stream);
#endif
#else
    const char *stage[] = {"density", "force", "prepare", "range"};
    s.beginSpan(stage[static_cast<int>(pass)], stream);
#endif
#endif
    check(optixLaunch(s.pipeline, stream, params,
                      sizeof(value), &s.sbt[static_cast<int>(pass)], count, 1, 1), "RTNN radius search");
#if GSPH_KERNEL_TIMING
    s.endSpan(stream);
#endif
}

} // namespace sph
