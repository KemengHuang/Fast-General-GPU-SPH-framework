// Standalone D3D12 implementation of RayTracedSPH's inline-query path.
// CUDA and D3D12 use the same adapter and exchange simulation data on-device.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "dxr.h"
#include "audit_counts.h"
#include "core/sph_parameter.h"
#include "particle/particle_buffer.h"
#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "dxrBounds.h"
#include "dxrDensity.h"
#include "dxrForce.h"

namespace sph {

void publishDxr(ParticleBufferList out, unsigned n, const float2 *values,
                const float3 *accelerations);

namespace {

using Microsoft::WRL::ComPtr;
using Buffer = ComPtr<ID3D12Resource>;
using CommandList = ID3D12GraphicsCommandList4;
using Inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS;

void check(HRESULT hr, const char *what)
{
    if (SUCCEEDED(hr)) return;
    std::ostringstream error;
    error << "DXR " << what << " failed, HRESULT 0x" << std::hex << unsigned(hr);
    throw std::runtime_error(error.str());
}

void check(cudaError_t e, const char *what)
{
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("DXR CUDA ") + what + ": " + cudaGetErrorString(e));
}

void transition(CommandList *cmd, ID3D12Resource *res, D3D12_RESOURCE_STATES before,
                D3D12_RESOURCE_STATES after)
{
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition = {res, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after};
    cmd->ResourceBarrier(1, &b);
}

void orderWrites(CommandList *cmd)
{
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    b.UAV.pResource = nullptr;
    cmd->ResourceBarrier(1, &b);
}

struct SharedHandle
{
    HANDLE value = nullptr;
    ~SharedHandle() { if (value) CloseHandle(value); }
};

struct Constants
{
    unsigned count;
    float h, h2, mass;
    float densityScale, selfDensity, invRestDensity, restDensity;
    float gas, halfSpiky, viscosityScale, gradScale;
    float lapScale, surfaceNormal, surfaceCoefficient, padding;
};
static_assert(sizeof(Constants) == 64 && sizeof(float3) == 12);

enum Stage : unsigned { Bounds, Density, Force };
enum Field : unsigned { Position, Velocity, Values, Acceleration, Counts, FieldCount };

} // namespace

struct DxrSystem::Impl
{
    Constants c{};
    ComPtr<ID3D12Device5> device;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12Fence> fence;
    ComPtr<ID3D12RootSignature> root;
    ComPtr<ID3D12PipelineState> pipeline[3];
    Buffer exchange, boxes, scratch, bottom, top, instance;
    UINT64 offset[FieldCount]{};
    cudaExternalMemory_t cudaMemory{};
    cudaExternalSemaphore_t cudaFence{};
    unsigned char *mapped = nullptr;
    ParticleBufferList out{};
    UINT64 timeline = 0;

    // Never submit a command list that is still in flight. This bounded ring
    // also limits CPU run-ahead without a per-step device-wide synchronize.
    struct Slot
    {
        ComPtr<ID3D12CommandAllocator> allocator;
        ComPtr<CommandList> phases[3];
        UINT64 done = 0;
#if GSPH_KERNEL_TIMING
        ComPtr<ID3D12QueryHeap> queries;
        Buffer readback;
#endif
    };
    static constexpr unsigned depth = 3;
    Slot ring[depth];
    unsigned current = 0;

#if GSPH_KERNEL_TIMING
    // Separate begin/end pairs exclude all barriers and queue hand-offs, even
    // the UAV barrier between BLAS and TLAS builds. Resolve outside the spans.
    enum Stamp : unsigned { BoxesAt = 0, BlasAt = 2, TlasAt = 4, DensityAt = 6, ForceAt = 8, NumStamps = 10 };
    struct Times { double bounds, build, density, force; };
    std::vector<Times> timings;
    UINT64 timestampFrequency = 0;

    void collect(Slot &slot)
    {
        if (!slot.done) return;
        if (fence->GetCompletedValue() < slot.done)
            check(fence->SetEventOnCompletion(slot.done, nullptr), "wait for DXR timestamps");
        UINT64 ticks[NumStamps];
        D3D12_RANGE range{0, sizeof(ticks)};
        void *data = nullptr;
        check(slot.readback->Map(0, &range, &data), "read DXR timestamps");
        std::memcpy(ticks, data, sizeof(ticks));
        D3D12_RANGE noWrite{0, 0};
        slot.readback->Unmap(0, &noWrite);
        const auto ms = [&](unsigned start) {
            if (ticks[start + 1] < ticks[start])
                throw std::runtime_error("DXR timestamp order is invalid.");
            return double(ticks[start + 1] - ticks[start]) * 1000.0 / double(timestampFrequency);
        };
        timings.push_back({ms(BoxesAt), ms(BlasAt) + ms(TlasAt), ms(DensityAt), ms(ForceAt)});
        slot.done = 0;
    }

    void reportTimings()
    {
        // The oldest still-pending frame is in the next slot to recycle.
        // Before the first wrap, skip unused slots until reaching slot zero.
        for (unsigned i = 0; i < depth; ++i) collect(ring[(current + i) % depth]);
        std::ostringstream output;
        output.precision(12);
        for (const auto &t : timings)
            output << "DXR_GPU_MS " << t.bounds << ' ' << t.build << ' '
                   << t.density << ' ' << t.force << '\n';
        std::cout << output.str();
    }
#endif

    ~Impl()
    {
        if (cudaFence) cudaStreamSynchronize(cudaStreamPerThread);
        if (mapped) cudaFree(mapped);
        if (cudaMemory) cudaDestroyExternalMemory(cudaMemory);
        if (cudaFence) cudaDestroyExternalSemaphore(cudaFence);
    }

    void createDevice()
    {
        int id;
        cudaDeviceProp properties{};
        LUID luid{};
        check(cudaGetDevice(&id), "device");
        check(cudaGetDeviceProperties(&properties, id), "adapter LUID");
        static_assert(sizeof(luid) == sizeof(properties.luid));
        std::memcpy(&luid, properties.luid, sizeof(luid));
        ComPtr<IDXGIFactory4> factory;
        check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)), "create DXGI factory");
        ComPtr<IDXGIAdapter1> adapter;
        check(factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter)), "find CUDA adapter");
        check(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device)),
              "create D3D12 device");
        D3D12_FEATURE_DATA_D3D12_OPTIONS5 options{};
        check(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &options, sizeof(options)),
              "query ray-tracing tier");
        if (options.RaytracingTier < D3D12_RAYTRACING_TIER_1_1)
            throw std::runtime_error("DXR 1.1 inline ray queries required.");
        D3D12_COMMAND_QUEUE_DESC desc{};
        desc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        check(device->CreateCommandQueue(&desc, IID_PPV_ARGS(&queue)), "create queue");
        check(device->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&fence)), "create fence");
        SharedHandle handle;
        check(device->CreateSharedHandle(fence.Get(), nullptr, GENERIC_ALL, nullptr, &handle.value),
              "export fence");
        cudaExternalSemaphoreHandleDesc shared{};
        shared.type = cudaExternalSemaphoreHandleTypeD3D12Fence;
        shared.handle.win32.handle = handle.value;
        check(cudaImportExternalSemaphore(&cudaFence, &shared), "import fence");
    }

    Buffer buffer(UINT64 bytes, D3D12_RESOURCE_STATES initial = D3D12_RESOURCE_STATE_COMMON,
                  bool shared = false)
    {
        const bool upload = initial == D3D12_RESOURCE_STATE_GENERIC_READ;
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = upload ? D3D12_HEAP_TYPE_UPLOAD : D3D12_HEAP_TYPE_DEFAULT;
        heap.CreationNodeMask = heap.VisibleNodeMask = 1;
        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        desc.Width = bytes;
        desc.Height = desc.DepthOrArraySize = desc.MipLevels = desc.SampleDesc.Count = 1;
        desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        if (!upload) desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
#if GSPH_KERNEL_TIMING
        if (initial == D3D12_RESOURCE_STATE_COPY_DEST)
        {
            heap.Type = D3D12_HEAP_TYPE_READBACK;
            desc.Flags = D3D12_RESOURCE_FLAG_NONE;
        }
#endif
        Buffer res;
        check(device->CreateCommittedResource(&heap, shared ? D3D12_HEAP_FLAG_SHARED : D3D12_HEAP_FLAG_NONE,
                    &desc, initial, nullptr, IID_PPV_ARGS(&res)), "allocate buffer");
        return res;
    }

    void createExchange()
    {
        UINT64 bytes = 0;
        constexpr UINT64 strides[] = {16, 16, 8, 12, 4};
        for (unsigned i = 0; i < FieldCount; ++i)
        {
            offset[i] = bytes;
            bytes = (bytes + c.count * strides[i] + 255u) & ~UINT64(255);
        }
        exchange = buffer(bytes, D3D12_RESOURCE_STATE_COMMON, true);
        SharedHandle handle;
        check(device->CreateSharedHandle(exchange.Get(), nullptr, GENERIC_ALL, nullptr, &handle.value),
              "export buffer");
        const auto desc = exchange->GetDesc();
        cudaExternalMemoryHandleDesc shared{};
        shared.type = cudaExternalMemoryHandleTypeD3D12Resource;
        shared.handle.win32.handle = handle.value;
        shared.size = device->GetResourceAllocationInfo(0, 1, &desc).SizeInBytes;
        shared.flags = cudaExternalMemoryDedicated;
        check(cudaImportExternalMemory(&cudaMemory, &shared), "import buffer");
        cudaExternalMemoryBufferDesc view{};
        view.size = bytes;
        check(cudaExternalMemoryGetMappedBuffer(reinterpret_cast<void **>(&mapped), cudaMemory, &view),
              "map shared buffer");
    }

    void createShaders()
    {
        D3D12_ROOT_PARAMETER args[8]{};
        args[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        args[0].Constants.Num32BitValues = sizeof(Constants) / 4;
        args[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        for (unsigned i = 0; i < 6; ++i)
        {
            args[2 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
            args[2 + i].Descriptor.ShaderRegister = i;
        }
        D3D12_ROOT_SIGNATURE_DESC desc{};
        desc.NumParameters = 8;
        desc.pParameters = args;
        ComPtr<ID3DBlob> blob;
        check(D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1,
                                          &blob, nullptr), "serialize root signature");
        check(device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                          IID_PPV_ARGS(&root)), "create root signature");
        const D3D12_SHADER_BYTECODE shaders[] = {
            {kDxrBounds, sizeof(kDxrBounds)}, {kDxrDensity, sizeof(kDxrDensity)},
            {kDxrForce, sizeof(kDxrForce)}
        };
        for (unsigned i = 0; i < 3; ++i)
        {
            D3D12_COMPUTE_PIPELINE_STATE_DESC state{};
            state.pRootSignature = root.Get();
            state.CS = shaders[i];
            check(device->CreateComputePipelineState(&state, IID_PPV_ARGS(&pipeline[i])),
                  "create compute pipeline");
        }
    }

    void createWork()
    {
        boxes = buffer(UINT64(c.count) * sizeof(D3D12_RAYTRACING_AABB));
        D3D12_RAYTRACING_GEOMETRY_DESC geo{};
        geo.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS;
        geo.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_NO_DUPLICATE_ANYHIT_INVOCATION;
        geo.AABBs.AABBCount = c.count;
        geo.AABBs.AABBs = {boxes->GetGPUVirtualAddress(), sizeof(D3D12_RAYTRACING_AABB)};

        Inputs blas{}, tlas{};
        blas.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
        tlas.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
        blas.DescsLayout = tlas.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
        blas.NumDescs = tlas.NumDescs = 1;
        blas.Flags = tlas.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
        blas.pGeometryDescs = &geo;
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO a{}, b{};
        device->GetRaytracingAccelerationStructurePrebuildInfo(&blas, &a);
        device->GetRaytracingAccelerationStructurePrebuildInfo(&tlas, &b);
        if (!a.ResultDataMaxSizeInBytes || !b.ResultDataMaxSizeInBytes)
            throw std::runtime_error("Invalid DXR acceleration structure sizes.");
        scratch = buffer(std::max(a.ScratchDataSizeInBytes, b.ScratchDataSizeInBytes));
        bottom = buffer(a.ResultDataMaxSizeInBytes, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE);
        top = buffer(b.ResultDataMaxSizeInBytes, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE);

        D3D12_RAYTRACING_INSTANCE_DESC one{};
        one.Transform[0][0] = one.Transform[1][1] = one.Transform[2][2] = 1.f;
        one.InstanceMask = 255;
        one.AccelerationStructure = bottom->GetGPUVirtualAddress();
        instance = buffer(sizeof(one), D3D12_RESOURCE_STATE_GENERIC_READ);
        D3D12_RANGE noRead{0, 0};
        void *cpu = nullptr;
        check(instance->Map(0, &noRead, &cpu), "map instance");
        std::memcpy(cpu, &one, sizeof(one));
        instance->Unmap(0, nullptr);
        tlas.InstanceDescs = instance->GetGPUVirtualAddress();

#if GSPH_KERNEL_TIMING
        check(queue->GetTimestampFrequency(&timestampFrequency), "read GPU clock frequency");
        if (!timestampFrequency) throw std::runtime_error("DXR timestamp frequency is zero.");
        D3D12_QUERY_HEAP_DESC heap{};
        heap.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        heap.Count = NumStamps;
#endif
        for (auto &slot : ring)
        {
#if GSPH_KERNEL_TIMING
            check(device->CreateQueryHeap(&heap, IID_PPV_ARGS(&slot.queries)), "allocate timestamp queries");
            slot.readback = buffer(NumStamps * sizeof(UINT64), D3D12_RESOURCE_STATE_COPY_DEST);
#endif
            check(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
                  IID_PPV_ARGS(&slot.allocator)), "create command allocator");
            for (unsigned i = 0; i < 3; ++i)
            {
                auto &list = slot.phases[i];
                check(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, slot.allocator.Get(),
                      pipeline[i].Get(), IID_PPV_ARGS(&list)), "create command list");
                record(slot, i, blas, tlas);
                check(list->Close(), "record command list");
            }
        }
    }

    void record(Slot &slot, unsigned stage, const Inputs &blas, const Inputs &tlas)
    {
        auto *cmd = slot.phases[stage].Get();
        constexpr auto common = D3D12_RESOURCE_STATE_COMMON;
        constexpr auto uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        constexpr auto read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        cmd->SetComputeRootSignature(root.Get());
        cmd->SetComputeRoot32BitConstants(0, sizeof(Constants) / 4, &c, 0);
        transition(cmd, exchange.Get(), common, uav);
        if (stage == Bounds)
        {
            transition(cmd, boxes.Get(), common, uav);
            cmd->SetComputeRootUnorderedAccessView(7, boxes->GetGPUVirtualAddress());
        }
        else
            cmd->SetComputeRootShaderResourceView(1, top->GetGPUVirtualAddress());
        for (unsigned i = 0; i < FieldCount; ++i)
            cmd->SetComputeRootUnorderedAccessView(2 + i, exchange->GetGPUVirtualAddress() + offset[i]);

        const unsigned groups = (c.count + 127u) / 128u;
#if GSPH_KERNEL_TIMING
        const auto stamp = [&](unsigned index) {
            cmd->EndQuery(slot.queries.Get(), D3D12_QUERY_TYPE_TIMESTAMP, index);
        };
        const unsigned at = stage == Bounds ? BoxesAt : (stage == Density ? DensityAt : ForceAt);
        stamp(at);
#endif
        cmd->Dispatch(std::min(groups, 65535u), (groups + 65534u) / 65535u, 1);
#if GSPH_KERNEL_TIMING
        stamp(at + 1);
#endif
        transition(cmd, exchange.Get(), uav, common);
        if (stage == Bounds)
        {
            transition(cmd, boxes.Get(), uav, read);
            transition(cmd, scratch.Get(), common, uav);
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC build{};
            build.ScratchAccelerationStructureData = scratch->GetGPUVirtualAddress();
            build.Inputs = blas;
            build.DestAccelerationStructureData = bottom->GetGPUVirtualAddress();
#if GSPH_KERNEL_TIMING
            stamp(BlasAt);
#endif
            cmd->BuildRaytracingAccelerationStructure(&build, 0, nullptr);
#if GSPH_KERNEL_TIMING
            stamp(BlasAt + 1);
#endif
            orderWrites(cmd);
            build.Inputs = tlas;
            build.DestAccelerationStructureData = top->GetGPUVirtualAddress();
#if GSPH_KERNEL_TIMING
            stamp(TlasAt);
#endif
            cmd->BuildRaytracingAccelerationStructure(&build, 0, nullptr);
#if GSPH_KERNEL_TIMING
            stamp(TlasAt + 1);
#endif
            orderWrites(cmd);
            transition(cmd, scratch.Get(), uav, common);
            transition(cmd, boxes.Get(), read, common);
        }
#if GSPH_KERNEL_TIMING
        if (stage == Force)
            cmd->ResolveQueryData(slot.queries.Get(), D3D12_QUERY_TYPE_TIMESTAMP,
                                  0, NumStamps, slot.readback.Get(), 0);
#endif
    }

    void submit(Stage stage)
    {
        auto &slot = ring[current];
        ID3D12CommandList *lists[] = {slot.phases[stage].Get()};
        queue->ExecuteCommandLists(1, lists);
        check(queue->Signal(fence.Get(), ++timeline), "signal DXR completion");
        cudaExternalSemaphoreWaitParams wait{};
        wait.params.fence.value = timeline;
        check(cudaWaitExternalSemaphoresAsync(&cudaFence, &wait, 1, cudaStreamPerThread),
              "wait for DXR");
        if (stage == Force)
        {
            slot.done = timeline;
            current = (current + 1) % depth;
        }
    }

    void start(ParticleBufferList buffers)
    {
        const auto completed = fence->GetCompletedValue();
        if (completed == UINT64_MAX) check(device->GetDeviceRemovedReason(), "device removed");
        if (completed < ring[current].done)
            check(fence->SetEventOnCompletion(ring[current].done, nullptr), "recycle command list");
#if GSPH_KERNEL_TIMING
        collect(ring[current]);
#endif
        out = buffers;
        const auto bytes = size_t(c.count) * sizeof(float4);
        check(cudaMemcpyAsync(mapped + offset[Position], out.position_d, bytes,
              cudaMemcpyDeviceToDevice, cudaStreamPerThread), "copy positions");
        check(cudaMemcpyAsync(mapped + offset[Velocity], out.evaluated_velocity, bytes,
              cudaMemcpyDeviceToDevice, cudaStreamPerThread), "copy velocities");
        cudaExternalSemaphoreSignalParams signal{};
        signal.params.fence.value = ++timeline;
        check(cudaSignalExternalSemaphoresAsync(&cudaFence, &signal, 1, cudaStreamPerThread),
              "signal input ready");
        check(queue->Wait(fence.Get(), timeline), "wait for CUDA inputs");
        submit(Bounds);
    }
};

DxrSystem::DxrSystem(unsigned count, const SystemParameter &p) : impl_(std::make_unique<Impl>())
{
    auto &d = *impl_;
    d.c = {count, p.kernel, p.kernel_2, p.mass,
           p.density_scale, p.self_density, p.inv_rest_density, p.rest_density,
           p.gas_constant, p.half_spiky_value, p.viscosity_visco_value, p.grad_color_scale,
           p.lplc_color_scale, p.surface_normal, p.surface_coe, 0.f};
    d.createDevice();
    d.createExchange();
    d.createShaders();
    d.createWork();
    std::cout << "RayTracedSPH DXR 1.1 inline RayQuery, two full traversals, native input order, "
                 "shared D3D12/CUDA buffer, radius " << p.kernel << ", dt " << p.time_step << std::endl;
}

DxrSystem::~DxrSystem() = default;

void DxrSystem::arrange(ParticleBufferObject &particles, ParticleBufferObject &)
{
    impl_->start(particles.get_buff_list());
}

void DxrSystem::density()
{
    impl_->submit(Density);
}

void DxrSystem::force()
{
    auto &d = *impl_;
    d.submit(Force);
    publishDxr(d.out, d.c.count, reinterpret_cast<const float2 *>(d.mapped + d.offset[Values]),
               reinterpret_cast<const float3 *>(d.mapped + d.offset[Acceleration]));
}

void DxrSystem::report() const
{
    const auto &d = *impl_;
    std::vector<unsigned> hits(d.c.count);
    check(cudaMemcpy(hits.data(), d.mapped + d.offset[Counts], hits.size() * sizeof(unsigned),
                     cudaMemcpyDeviceToHost), "read final counts");
#if GSPH_KERNEL_TIMING
    impl_->reportTimings();
#endif
    writeAuditCounts(hits);
    const auto total = std::accumulate(hits.begin(), hits.end(), std::uint64_t{0});
    const auto range = std::minmax_element(hits.begin(), hits.end());
    std::cout << "DXR directed neighbors: " << total << " (min " << *range.first
              << ", max " << *range.second << ")\n";
}

} // namespace sph
