#include "cunsearch/system.h"
#include "cunsearch/audit.cuh"
#include "audit_counts.h"
#include "grid/sph_arrangement.h"
#include "morton.h"
#include "direct.cuh"

#include <iostream>
#include <string>

namespace sph {

void granitDensity(ParticleBufferList, SystemParameter, unsigned, const unsigned long long *,
                   const unsigned *, unsigned *, cudaStream_t);
void granitForce(ParticleBufferList, SystemParameter, unsigned, const unsigned long long *,
                 const unsigned *, cudaStream_t);

namespace {
std::string setting(const char *name, const char *fallback)
{
    const char *value = std::getenv(name);
    return value ? value : fallback;
}
} // namespace

struct CsrSystem::Impl
{
    unsigned n;
    SystemParameter s;
    std::string path = setting("GSPH_PERI_PATH", "csr");
    std::string order = setting("GSPH_PERI_ORDER", "morton");
    bool timed = setting("GSPH_PERI_TIMED", "0") == "1";
    PeriHash hash;
    ParticleBufferList b{};
    std::unique_ptr<PeriMorton> morton;
    std::unique_ptr<Arrangement> micro;
    audit::Rows audit;
    audit::Row *rows = nullptr;

    Impl(unsigned count, const SystemParameter &physics)
        : n(count), s(physics), hash(n, s), audit(n)
    {
        if (path != "csr" && path != "direct" && path != "tiled")
            throw std::invalid_argument("Expected GSPH_PERI_PATH=csr, direct or tiled");
        if (order == "morton") morton = std::make_unique<PeriMorton>(n);
        else if (order != "micro" && order != "none")
            throw std::invalid_argument("Expected GSPH_PERI_ORDER=morton, micro or none");
        if (timed && (audit.input() || _wgetenv(L"GSPH_AUDIT_COUNTS")))
            throw std::invalid_argument("Run PeriDyno diagnostics apart from timing");
        if (path != "csr" && !timed) CUDA_SAFE_CALL(cudaMalloc(&rows, n * sizeof(audit::Row)));
    }
    ~Impl() { if (rows) cudaFree(rows); }

    template<bool Force, bool Audit>
    void gather() const
    {
        if (path == "tiled")
            peri::gather<Force, Audit, true><<<1 + (n - 1) / 128, 128>>>(
                b, s, n, hash.grid(), audit.input(), rows);
        else
            peri::gather<Force, Audit, false><<<1 + (n - 1) / 64, 64>>>(
                b, s, n, hash.grid(), audit.input(), rows);
        CUDA_SAFE_CALL(cudaGetLastError());
    }
};

CsrSystem::CsrSystem(unsigned n, const SystemParameter &s)
    : impl_(std::make_unique<Impl>(n, s)) {}
CsrSystem::~CsrSystem() = default;

void CsrSystem::arrange(ParticleBufferObject &particles, ParticleBufferObject &alternate)
{
    auto &g = *impl_;
    g.audit.before(particles.get_buff_list().position_d);
    if (g.morton) g.morton->sort(particles, alternate);
    if (g.order == "micro")
    {
        if (!g.micro)
            g.micro = std::make_unique<Arrangement>(particles, alternate, g.n, g.n,
                                                    g.s.inv_cell_size, g.s.grid_size);
        g.micro->sortParticlesMicroGrid();
    }
    g.b = particles.get_buff_list();
    g.audit.after(g.b.position_d);
    if (g.path == "csr") g.hash.search(g.b.position_d);
    else g.hash.build(g.b.position_d);
}

void CsrSystem::density()
{
    const auto &g = *impl_;
    if (g.path == "csr")
        granitDensity(g.b, g.s, g.n, g.hash.offsets(), g.hash.ids(), nullptr, cudaStreamPerThread);
    else if (g.rows) g.gather<false, true>();
    else g.gather<false, false>();
}

void CsrSystem::force()
{
    const auto &g = *impl_;
    if (g.path == "csr")
        granitForce(g.b, g.s, g.n, g.hash.offsets(), g.hash.ids(), cudaStreamPerThread);
    else g.gather<true, false>();
}

void CsrSystem::report() const
{
    const auto &g = *impl_;
    std::cout << "PeriDyno UNIFORM FP32 path " << g.path << " order " << g.order
              << " timed " << int(g.timed) << " guarded 1\n";
    if (g.path != "csr" && !g.rows) return;
    unsigned long long total = 0;
    std::vector<unsigned> counts;
    if (g.rows)
    {
        std::vector<audit::Row> rows(g.n);
        CUDA_SAFE_CALL(cudaMemcpy(rows.data(), g.rows, rows.size() * sizeof(audit::Row), cudaMemcpyDeviceToHost));
        g.audit.writeRows(rows);
        counts.reserve(g.n);
        for (const auto &row : rows)
        {
            total += row.count;
            counts.push_back(row.count);
        }
    }
    else
    {
        total = g.hash.edges();
        g.audit.write(g.hash.offsets(), g.hash.ids());
        if (_wgetenv(L"GSPH_AUDIT_COUNTS"))
        {
            std::vector<unsigned long long> offsets(size_t(g.n) + 1);
            CUDA_SAFE_CALL(cudaMemcpy(offsets.data(), g.hash.offsets(), offsets.size() * sizeof(offsets[0]),
                                      cudaMemcpyDeviceToHost));
            counts.resize(g.n);
            for (unsigned i = 0; i < g.n; ++i)
                counts[i] = static_cast<unsigned>(offsets[i + 1] - offsets[i]);
        }
    }
    writeAuditCounts(counts);
    std::cout << "PeriDyno directed neighbors: " << total << '\n';
}

} // namespace sph
