#pragma once

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <vector>

namespace basic {

// Validate only after timing. Rows may be in any order and any K valid
// neighbors are allowed if the open ball contains more than K points.
class Validation
{
    struct Row { float x, y, z; unsigned count; };
    static_assert(sizeof(Row) == 16);

    const unsigned limit_;
    const float radius2_;
    std::vector<unsigned> last_;
    std::vector<Row> rows_;

public:
    Validation(unsigned n, unsigned k, float radius)
        : limit_(k), radius2_(radius * radius), last_(n, UINT_MAX)
    {
        rows_.reserve(n);
    }

    template<class Point>
    unsigned add(Point query, const Point *points, const unsigned *ids)
    {
        const unsigned index = static_cast<unsigned>(rows_.size());
        unsigned hits = 0;
        for (unsigned i = 0; i < limit_; ++i)
        {
            const unsigned j = ids[i];
            if (j == UINT_MAX) continue;
            if (j >= last_.size() || last_[j] == index || hits != i)
                throw std::runtime_error("Out-of-bounds, repeated or non-contiguous result.");
            last_[j] = index;
            const auto p = points[j];
            const float x = query.x - p.x, y = query.y - p.y, z = query.z - p.z;
            if (!(x*x + y*y + z*z < radius2_))
                throw std::runtime_error("Result outside the requested open ball.");
            ++hits;
        }
        rows_.push_back({query.x, query.y, query.z, hits});
        return hits;
    }

    void finish() const
    {
        if (const auto *path = _wgetenv(L"RTNN_ROWS"))
        {
            using File = std::unique_ptr<std::FILE, decltype(&std::fclose)>;
            File f(_wfopen(path, L"wbx"), &std::fclose);
            if (!f || std::fwrite(rows_.data(), sizeof(Row), rows_.size(), f.get()) != rows_.size()
                || std::fclose(f.release()) != 0)
                throw std::runtime_error("Cannot write validation rows to a new file.");
        }
    }
};

} // namespace basic
