#ifndef GSPH_CORE_RUNTIME_PATH_H_
#define GSPH_CORE_RUNTIME_PATH_H_

#include <filesystem>
#include <string>
#include <system_error>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace sph
{

// Resolves relative runtime paths (such as "assets/scene_default.json" or
// "assets/ball32.png") against the project source root first during local
// development, falling back to the current working directory and finally the
// executable directory for standalone packaged builds.
inline std::string resolveRuntimePath(const std::string &raw_path)
{
    if (raw_path.empty()) return raw_path;

    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path input_path(raw_path);
    if (input_path.is_absolute())
    {
        return raw_path;
    }

#ifdef GSPH_PROJECT_ROOT_DIR
    const fs::path project_candidate =
        fs::path(GSPH_PROJECT_ROOT_DIR) / input_path;
    if (fs::exists(project_candidate, ec) && !ec)
    {
        return project_candidate.lexically_normal().string();
    }
    ec.clear();
#endif

    if (fs::exists(input_path, ec) && !ec)
    {
        return raw_path;
    }
    ec.clear();

#ifdef _WIN32
    wchar_t module_buffer[MAX_PATH] = {};
    const DWORD length = GetModuleFileNameW(nullptr, module_buffer, MAX_PATH);
    if (length > 0 && length < MAX_PATH)
    {
        const fs::path exe_candidate =
            fs::path(module_buffer).parent_path() / input_path;
        if (fs::exists(exe_candidate, ec) && !ec)
        {
            return exe_candidate.lexically_normal().string();
        }
    }
#endif

    return raw_path;
}

} // namespace sph

#endif // GSPH_CORE_RUNTIME_PATH_H_
