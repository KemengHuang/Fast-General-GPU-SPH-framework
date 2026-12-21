#ifndef GSPH_COMPILE_CONFIG_H_
#define GSPH_COMPILE_CONFIG_H_

// Only the main solver opts in. Comparison targets retain their original
// indexing, including standalone sort and frozen control paths.
#ifndef GSPH_ADAPTIVE_GRID
#define GSPH_ADAPTIVE_GRID 0
#endif

#ifndef GSPH_HEADLESS
#define GSPH_HEADLESS 0
#endif

#ifndef GSPH_USE_REGISTER_SMS
#define GSPH_USE_REGISTER_SMS 1
#endif

#ifndef GSPH_ENABLE_HISTORICAL_ISSAME
#define GSPH_ENABLE_HISTORICAL_ISSAME 1
#endif

#ifndef GSPH_ENABLE_SMS_LOCAL_MERGE
#define GSPH_ENABLE_SMS_LOCAL_MERGE 1
#endif

#ifndef GSPH_ENABLE_SMS_LOCAL_MERGE_FORCE
#define GSPH_ENABLE_SMS_LOCAL_MERGE_FORCE 0
#endif

#ifndef GSPH_ENABLE_SAME_CELL_PAIR_FORCE
#define GSPH_ENABLE_SAME_CELL_PAIR_FORCE 0
#endif

// The experimental force iterators own exactly two tasks per CTA. Keep this
// decision identical in the scheduler, host launch code and CUDA kernels.
#define GSPH_USE_EXPERIMENTAL_FORCE \
    (GSPH_ENABLE_SAME_CELL_PAIR_FORCE || \
     (GSPH_USE_REGISTER_SMS && GSPH_ENABLE_SMS_LOCAL_MERGE && GSPH_ENABLE_SMS_LOCAL_MERGE_FORCE))

#endif // GSPH_COMPILE_CONFIG_H_
