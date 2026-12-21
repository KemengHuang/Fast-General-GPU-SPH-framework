#include "gpu_timing.h"
#include <cupti.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

// CUDA 13.2 activity ABI. Read device execution timestamps, not CPU API times.
namespace sph::timing {
namespace {

struct Kernel
{
    uint64_t begin, end;
    std::string name;
};

struct Collector
{
    std::mutex mutex;
    std::vector<Kernel> kernels;
    size_t lost = 0;
};
Collector collector;

void check(CUptiResult rc)
{
    if (rc == CUPTI_SUCCESS) return;
    const char *text = nullptr;
    cuptiGetResultString(rc, &text);
    std::fprintf(stderr, "CUPTI: %s\n", text ? text : "unknown error");
    std::abort();
}

void CUPTIAPI request(uint8_t **data, size_t *size, size_t *limit)
{
    *limit = 0;
    *size = 4u * 1024u * 1024u;
    *data = static_cast<uint8_t *>(std::malloc(*size));
    if (!*data) std::abort();
}

void CUPTIAPI complete(CUcontext context, uint32_t stream, uint8_t *data, size_t, size_t valid)
{
    std::lock_guard<std::mutex> lock(collector.mutex);
    CUpti_Activity *record = nullptr;
    while (valid)
    {
        auto rc = cuptiActivityGetNextRecord(data, valid, &record);
        if (rc == CUPTI_ERROR_MAX_LIMIT_REACHED) break;
        check(rc);
        if (record->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL &&
            record->kind != CUPTI_ACTIVITY_KIND_KERNEL) continue;
        auto *k = reinterpret_cast<CUpti_ActivityKernel11 *>(record);
        collector.kernels.push_back({k->start, k->end, k->name ? k->name : ""});
    }
    size_t lost = 0;
    check(cuptiActivityGetNumDroppedRecords(context, stream, &lost));
    collector.lost += lost;
    std::free(data);
}
} // namespace

void start()
{
    check(cuptiActivityRegisterCallbacks(request, complete));
    check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
}

void finish()
{
    check(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED));
    check(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
    std::lock_guard<std::mutex> lock(collector.mutex);
    if (collector.lost) throw std::runtime_error("CUPTI dropped kernel activity");
    auto &items = collector.kernels;
    std::sort(items.begin(), items.end(), [](const auto &a, const auto &b) {return a.begin < b.begin;});
    std::string label;
    int frame = 0;
    uint64_t prior = 0;
    for (const auto &k : items)
    {
        if (!k.begin || k.end < k.begin) throw std::runtime_error("Missing GPU timestamps");
        if (k.name.rfind("gsphMark", 0) == 0)
        {
            label = k.name.substr(8);
            if (label == "Prepare") ++frame;
            if (label == "End") label.clear();
            continue;
        }
        if (label.empty()) continue;
        // Timed CUDA work runs on one stream. Reject overlapping records
        // rather than silently counting any execution interval twice.
        if (prior > k.begin) throw std::runtime_error("Unexpected overlapping CUDA kernels");
        prior = k.end;
        std::printf("GPU_KERNEL %d %s %llu %s\n", frame, label.c_str(),
                    static_cast<unsigned long long>(k.end - k.begin), k.name.c_str());
    }
    if (frame == 0 || !label.empty()) throw std::runtime_error("No complete CUDA marker trace");
    std::printf("GPU_TRACE_FRAMES %d\n", frame);
}

} // namespace sph::timing
