#pragma once

#include <cuda_runtime.h>
#include <memory>

namespace sph {

struct GranitParams;

class GranitLbvh
{
public:
    explicit GranitLbvh(unsigned count);
    ~GranitLbvh();
    void build(const GranitParams &params, bool refit, cudaStream_t stream);
    void launch(const GranitParams &params, cudaStream_t stream);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace sph
