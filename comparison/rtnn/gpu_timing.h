#pragma once

namespace sph::timing {
enum Phase { Prepare, Build, Count, Scan, Scatter, Density, Force, Integrate, Auxiliary, End };
#if GSPH_KERNEL_TIMING
void start();
void phase(Phase id);
void finish();
#else
inline void start() {}
inline void phase(Phase) {}
inline void finish() {}
#endif
} // namespace sph::timing
