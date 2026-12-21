#pragma once

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <vector>

namespace sph {

// Called only in report(), after the measured interval. Native-order
// backends map a row to the same particle in the replayed snapshot.
inline void writeAuditCounts(const std::vector<unsigned> &values)
{
    const auto *path = _wgetenv(L"GSPH_AUDIT_COUNTS");
    if (!path) return;
    using File = std::unique_ptr<std::FILE, decltype(&std::fclose)>;
    File file(_wfopen(path, L"wbx"), &std::fclose);
    if (!file || std::fwrite(values.data(), sizeof(unsigned), values.size(), file.get()) != values.size()
        || std::fclose(file.release()) != 0)
        throw std::runtime_error("Cannot write audit counts to a new file.");
}

} // namespace sph
