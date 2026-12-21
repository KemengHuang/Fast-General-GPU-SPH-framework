#pragma once

#include "particle/particle_buffer.h"
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

namespace sph {

// Local exchange format for compare.py. Snapshot the exact FP32 inputs of
// arrange/density/force. The force stage overwrites every acceleration.
inline void transferSnapshot(const wchar_t *path, ParticleBufferList buffers,
                             unsigned int count, bool capture)
{
    using File = std::unique_ptr<std::FILE, decltype(&std::fclose)>;
    File file(_wfopen(path, capture ? L"wbx" : L"rb"), &std::fclose);
    if (!file) throw std::runtime_error("Cannot open benchmark snapshot.");
    std::vector<char> host(sizeof(float4) * count);
    auto transfer = [&](auto *data) {
        const size_t bytes = sizeof(*data) * count;
        if (capture)
        {
            CUDA_SAFE_CALL(cudaMemcpy(host.data(), data, bytes, cudaMemcpyDeviceToHost));
            if (std::fwrite(host.data(), 1, bytes, file.get()) != bytes)
                throw std::runtime_error("Cannot write benchmark snapshot.");
        }
        else
        {
            if (std::fread(host.data(), 1, bytes, file.get()) != bytes)
                throw std::runtime_error("Incomplete benchmark snapshot.");
            CUDA_SAFE_CALL(cudaMemcpy(data, host.data(), bytes, cudaMemcpyHostToDevice));
        }
    };
    transfer(buffers.position_d);
    transfer(buffers.velocity);
    transfer(buffers.evaluated_velocity);
    if (!capture && std::fgetc(file.get()) != EOF)
        throw std::runtime_error("Unexpected benchmark snapshot size.");
    if (std::fclose(file.release()) != 0)
        throw std::runtime_error("Cannot close benchmark snapshot.");
}

inline void restoreSnapshot(ParticleBufferList source, ParticleBufferList dest, unsigned int n)
{
    auto copy = [&](auto *from, auto *to) {
        CUDA_SAFE_CALL(cudaMemcpy(to, from, sizeof(*from) * n, cudaMemcpyDeviceToDevice));
    };
    copy(source.position_d, dest.position_d);
    copy(source.velocity, dest.velocity);
    copy(source.evaluated_velocity, dest.evaluated_velocity);
    CUDA_SAFE_CALL(cudaDeviceSynchronize());
}

} // namespace sph
