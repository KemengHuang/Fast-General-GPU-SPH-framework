//
// device_context.cu
// CUDA context symbols and kernel management helpers.
//

#include "solver/device_context.cuh"

namespace sph {

__constant__ SystemParameter kDevSysPara;

void transSysParaToDevice(const SystemParameter *host_para)
{
    CUDA_SAFE_CALL(cudaMemcpyToSymbol(kDevSysPara, host_para, sizeof(SystemParameter)));
}

void initializeKernel()
{
}

void releaseKernel()
{
}

}
