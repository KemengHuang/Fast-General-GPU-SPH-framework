#include "grid_csr.h"
#include "grid_range.h"
#include "gpu_timing.h"

#include <cub/device/device_scan.cuh>
#include <climits>
#include <stdexcept>

namespace sph {

GridCsr::GridCsr(unsigned n, const SystemParameter &physics)
    : n_(n), invCellSize_(physics.inv_cell_size), gridSize_(physics.grid_size)
{
    if (!n_ || n_ > INT_MAX)
        throw std::invalid_argument("Grid CSR requires a positive, signed 32-bit particle count.");

    // Keep the leading zero and scan the other n entries in place. The
    // default lattice already has more than 2^32 directed neighbors.
    CUDA_SAFE_CALL(cudaMalloc(&offsets_, (std::size_t(n_) + 1) * sizeof(*offsets_)));
    CUDA_SAFE_CALL(cudaMemset(offsets_, 0, sizeof(*offsets_)));
    CUDA_SAFE_CALL(cub::DeviceScan::InclusiveSum(
        nullptr, scanBytes_, offsets_ + 1, offsets_ + 1, static_cast<int>(n_)));
    CUDA_SAFE_CALL(cudaMalloc(&scanTemp_, scanBytes_));
}

GridCsr::~GridCsr()
{
    if (ids_) CUDA_SAFE_CALL(cudaFree(ids_));
    CUDA_SAFE_CALL(cudaFree(offsets_));
    CUDA_SAFE_CALL(cudaFree(scanTemp_));
}

void GridCsr::search(ParticleBufferObject &particles, ParticleBufferObject &alternate)
{
    // Arrangement holds references to the two owners. Its counting sort
    // swaps their underlying buffer lists as part of arrangeHybridFrame().
    if (&particles != particles_ || &alternate != alternate_)
    {
        if (&particles == &alternate || particles.get_capacity() < n_ || alternate.get_capacity() < n_)
            throw std::invalid_argument("Grid CSR needs two distinct particle buffers of sufficient size.");
        grid_ = std::make_unique<Arrangement>(
            particles, alternate, n_, n_, invCellSize_, gridSize_);
        particles_ = &particles;
        alternate_ = &alternate;
    }

    timing::phase(timing::Build);
    grid_->arrangeHybridFrame();
    const auto buffers = particles.get_buff_list();

    timing::phase(timing::Count);
    gridCountCsr(*grid_, buffers, n_, offsets_ + 1);

    timing::phase(timing::Scan);
    CUDA_SAFE_CALL(cub::DeviceScan::InclusiveSum(
        scanTemp_, scanBytes_, offsets_ + 1, offsets_ + 1, static_cast<int>(n_)));
    CUDA_SAFE_CALL(cudaMemcpy(&edges_, offsets_ + n_, sizeof(edges_), cudaMemcpyDeviceToHost));
    if (edges_ > capacity_)
    {
        // Only the current frame uses this output. Release the old list
        // before growing and leave room for small changes in occupancy.
        if (ids_) CUDA_SAFE_CALL(cudaFree(ids_));
        capacity_ = edges_ + edges_ / 16;
        CUDA_SAFE_CALL(cudaMalloc(&ids_, capacity_ * sizeof(*ids_)));
    }

    timing::phase(timing::Scatter);
    if (edges_) gridFillCsr(*grid_, buffers, n_, offsets_, ids_);
}

} // namespace sph
