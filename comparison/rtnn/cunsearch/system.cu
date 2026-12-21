#include "system.h"
#include "audit_counts.h"
#include "audit.cuh"
#include "gpu_timing.h"
#include "grid/sph_arrangement.h"
#include <string>
#if GSPH_CUNSEARCH
#include <cuNSearch.h>
#elif GSPH_TREENS_CUDA
#include "tree.h"
#elif GSPH_GRID_CSR
#include "grid_csr.h"
#endif
#include <iostream>
#include <stdexcept>

namespace sph {
using Offset = unsigned long long;

// The same one-warp-per-row SPH passes run on all three neighbor lists.
void granitDensity(ParticleBufferList, SystemParameter, unsigned, const Offset *,
                   const unsigned *, unsigned *, cudaStream_t);
void granitForce(ParticleBufferList, SystemParameter, unsigned, const Offset *,
                 const unsigned *, cudaStream_t);

namespace {
#if GSPH_CUNSEARCH
constexpr char kBackend[] = "cuNSearch";
__global__ void packPositions(const float4 *src, float *xyz, unsigned n)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float4 p = src[i];
    xyz[3ull * i] = p.x;
    xyz[3ull * i + 1] = p.y;
    xyz[3ull * i + 2] = p.z;
}
#elif GSPH_TREENS_CUDA
constexpr char kBackend[] = "TreeCUDA";
#else
constexpr char kBackend[] = "GridCSR";
#endif
} // namespace

struct CsrSystem::Impl
{
    unsigned n;
    SystemParameter s;
    audit::Rows audit{n};
#if !GSPH_GRID_CSR
    bool reorder = std::getenv("GSPH_CSR_REORDER") && std::string(std::getenv("GSPH_CSR_REORDER")) == "1";
    std::unique_ptr<Arrangement> sorter;
#endif
    ParticleBufferList buffers{};
    const Offset *offsets = nullptr;
    const unsigned *ids = nullptr;
    Offset edges = 0;
#if GSPH_CUNSEARCH
    // add_point_set retains a host pointer. Only the first upload uses it.
    std::vector<float> initial;
    cuNSearch::NeighborhoodSearch search;
    unsigned id;

    Impl(unsigned count, const SystemParameter &physics)
        : n(count), s(physics), initial(3ull * n), search(s.kernel)
    {
        search.set_host_neighbor_lists(false);
        id = search.add_point_set(initial.data(), n);
    }
#else
#if GSPH_TREENS_CUDA
    TreeCuda search;
#else
    GridCsr search;
#endif
    Impl(unsigned count, const SystemParameter &physics)
        : n(count), s(physics), search(n, physics) {}
#endif
};

CsrSystem::CsrSystem(unsigned count, const SystemParameter &physics)
    : impl_(std::make_unique<Impl>(count, physics)) {}
CsrSystem::~CsrSystem() = default;

void CsrSystem::arrange(ParticleBufferObject &particles, ParticleBufferObject &alternate)
{
    auto &g = *impl_;
    g.audit.before(particles.get_buff_list().position_d);
#if !GSPH_GRID_CSR
    // Equalize the physical layout across CSR backends. Each search still
    // builds its own index and lists. Include all sort work in Prepare.
    if (g.reorder)
    {
        if (!g.sorter)
            g.sorter = std::make_unique<Arrangement>(particles, alternate, g.n, g.n,
                                                       g.s.inv_cell_size, g.s.grid_size);
        g.sorter->sortParticlesMicroGrid();
    }
#endif
#if GSPH_CUNSEARCH
    auto &points = g.search.point_set(g.id);
    packPositions<<<1 + (g.n - 1) / 256, 256>>>(particles.get_buff_list().position_d,
                                                points.device_points(), g.n);
    CUDA_SAFE_CALL(cudaGetLastError());
    timing::phase(timing::Build);
    g.search.find_neighbors_device();
    const auto list = points.device_neighbor_list(g.id);
    if (list.n_points != g.n)
        throw std::runtime_error("cuNSearch returned an incomplete point set");
    g.offsets = list.offsets;
    g.ids = list.neighbors;
    g.edges = list.n_total;
#else
#if GSPH_TREENS_CUDA
    g.search.search(particles.get_buff_list().position_d);
#else
    g.search.search(particles, alternate);
#endif
    g.offsets = g.search.offsets();
    g.ids = g.search.ids();
    g.edges = g.search.edges();
#endif
    g.buffers = particles.get_buff_list();
    g.audit.after(g.buffers.position_d);
    if (!g.offsets || (!g.ids && g.edges) || g.edges > Offset(g.n) * (g.n - 1))
        throw std::runtime_error("Invalid CSR storage");
}

void CsrSystem::density()
{
    const auto &g = *impl_;
    granitDensity(g.buffers, g.s, g.n, g.offsets, g.ids, nullptr, cudaStreamPerThread);
}

void CsrSystem::force()
{
    const auto &g = *impl_;
    granitForce(g.buffers, g.s, g.n, g.offsets, g.ids, cudaStreamPerThread);
}

void CsrSystem::report() const
{
    const auto &g = *impl_;
    std::cout << kBackend << " GPU CSR, FP32, 64-bit offsets, warp gather\n"
              << kBackend << " directed neighbors: " << g.edges << '\n';
#if !GSPH_GRID_CSR
    std::cout << "CSR physical reordering: " << int(g.reorder) << '\n';
#endif
    g.audit.write(g.offsets, g.ids);
    if (!_wgetenv(L"GSPH_AUDIT_COUNTS")) return;
    std::vector<Offset> offsets(size_t(g.n) + 1);
    CUDA_SAFE_CALL(cudaMemcpy(offsets.data(), g.offsets, offsets.size() * sizeof(Offset),
                              cudaMemcpyDeviceToHost));
    if (offsets[0] || offsets.back() != g.edges)
        throw std::runtime_error("Invalid CSR end offsets");
    std::vector<unsigned> counts(g.n);
    for (unsigned i = 0; i < g.n; ++i)
    {
        const auto count = offsets[i + 1] - offsets[i];
        if (count >= g.n) throw std::runtime_error("Invalid CSR row size");
        counts[i] = static_cast<unsigned>(count);
    }
    writeAuditCounts(counts);
}

} // namespace sph
