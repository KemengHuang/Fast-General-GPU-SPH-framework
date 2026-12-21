//
// sph_arrangement.cuh
// Hybrid_Parallel_SPH
//
// created by kmhuang and ruanjm on 2018/09/01
// Copyright (c) 2019 kmhuang and ruanjm. All rights reserved.
//

#ifndef _SPH_ARRANGEMENT_H
#define _SPH_ARRANGEMENT_H

#include "particle/particle_buffer.h"
#include "core/search_grid.h"

namespace sph
{

struct SmsTaskPairStats
{
    int tra_particles = 0;
    int sms_tasks = 0;
    int total_pairs = 0;
    int same_cell_pairs = 0;
    int is_same_pairs = 0;
    int full_is_same_pairs = 0;
    int partial_is_same_pairs = 0;
    int compact_is_same_pairs = 0;
    int widened_is_same_pairs = 0;
};

class Arrangement
{
public:
    Arrangement(ParticleBufferObject &buff_list,
                ParticleBufferObject &buff_temp,
                unsigned int nump,
                unsigned int nump_capacity,
                float inv_cell_size,
                ushort3 grid_size);

    ~Arrangement();
    Arrangement(const Arrangement &) = delete;
    Arrangement &operator=(const Arrangement &) = delete;

    // Live per-frame arrangement path.
    void arrangeHybridFrame();
    SearchGrid searchGrid() const { return {origin_, grid_size_}; }
    unsigned gridCapacity() const { return cell_capacity_; }
    unsigned gridRetries() const { return grid_retries_; }
    // Sort and swap the particle buffers without constructing solver tasks.
    void sortParticlesMicroGrid();
    int getSmsTaskCount() const;
    int smsTaskUpperBound() const;
    SmsTaskPairStats getSmsTaskPairStats() const;
    const BlockTask *getSmsTasks() const;
    SameCellForceAccum *getSameCellForceAccum() const {
        return d_same_cell_force_accum_;
    }

    int *getDevCellOffset() { return d_cell_offset_; }
    int *getDevCellOffsetM() { return d_cell_offset_M; }
    int *getDevCellIndex() { return d_index_; }
    int *getDevCellNumP() { return d_cell_nump_; }

    const int *getDeviceSmsTaskCount() const { return d_num_cta_; }
    const int *getSmsSelfIndices() const { return d_index_alt_; }
    const int *getDeviceTraParticleCount() const { return d_middle_value_; }
    int getTraParticleCount() const { return middle_value_; }
    unsigned int getNumC() const { return numc_; }

    void resetNumParticle(unsigned int nump);

    // Legacy arrangement entry points retained for inactive solver variants.
    int arrangeTRAMode();
    void arrangeSMSMode();
    int arrangeHybridMode();
    int arrangeHybridMode9();
    void test();

    void sortParticles();
    void assignTasksFixedCTA();

    int *getDevCellStartIdx();
    int *getDevCellEndIdx();
    int *getDevOffsetData() { return d_cell_offset_data; }

    void CountingSortCUDA();
    void CountingSort_O();

    void CountingSortCUDA_Two();
    void CountingSortCUDA_Two9();
    void countNum();

    void CountingSort_O_M();
    void CountingSortCUDA_Two9_M();

private:
    void calculateHash();
    void calculateHashWithBlockReq();
    void sortHash();
    void sortIndexByHash();
    void reindexParticles();    // use index sorted by hash to reindex
    void reindexParticles2();   // use "particle offset in cell" and "prefix summed cell offset" to reindex
    void findCellRange();
    void findCellRangeAndHybridModeMiddleValue();
    void insertParticles();
    void arrangeBlockTasks();

    void CSInsertParticles();
    void CSCountingSortFull();
    void arrangeSmsTasks(
        const int *micro_cell_offsets, const int *cell_offsets,
        const int *cell_particle_counts, BlockTask *tasks,
        const int *cell_task_counts, const int *cell_task_offsets);
    void arrangeBlockTasksFixed(BlockTask* d_task_array, int* d_cta_reqs,
                                int* d_task_array_offset, int cta_size);
    void arrangeBlockTasksFloat();
    void reserveCells(unsigned count);
    void buildHybridGrid();
    void sortCurrentGrid();
#if GSPH_ADAPTIVE_GRID
    void measureGrid();
    void selectGrid(SearchGrid grid);
    SearchGrid occupiedWindow() const;
    bool touchesInteriorEdge() const;
#endif
    void allocateCubTempStorage();
    void allocateParticleStorage();
    void freeParticleStorage();
    void ensureLegacyBuffersAllocated();

    void CSCalculateRequiredCTAsFixed(int *cat_offset, int* d_cta_reqs, int cta_size);

    ParticleBufferObject &buff_list_; // particle device buffer
    ParticleBufferObject &buff_temp_; // particle device buffer for replacement 
    unsigned int nump_ = 0U;        // #particles
    unsigned int nump_capacity_ = 0U;
    unsigned int numc_ = 0U;        // #cells
    float inv_cell_size_ = 0.0f;
    const ushort3 world_grid_size_;
    ushort3 grid_size_{};
    ushort3 origin_{};
    unsigned cell_capacity_ = 0;
    unsigned grid_retries_ = 0;
#if GSPH_ADAPTIVE_GRID
    SearchGrid next_grid_{};
#endif
    int middle_value_ = 0;
    int* h_middle_value_pinned_ = nullptr; // [1] pinned host buffer for async D2H of middle_value_
    int* h_hybrid_counts_pinned_ = nullptr; // launch counts and optional occupied-cell bounds

    int  h_num_cta_ = 0;
    int* h_num_cta_pinned_ = nullptr;      // [1] pinned host buffer for async D2H of d_num_cta_

    int* d_num_cta_ = nullptr;
    int* d_num_sms_cells_ = nullptr;
    int* d_hybrid_counts_ = nullptr; // TRA, tasks, SMS cells, optional bounds and scratch
    cudaEvent_t counts_ready_event_ = nullptr;
    int* d_cell_offset_ = nullptr;   // [numc + 1] offset in memory of particles in each cell
    int* d_cell_nump_ = nullptr;     // [numc] number of particles in each cell
    // Owns one scratch allocation. After scatter its two halves hold the TRA
    // and SMS indices. Only the owner is freed, even if radix sort swaps views.
    uint2* d_sort_pairs_ = nullptr;
    int* d_active_sms_cells_ = nullptr; // [numc] compact non-empty SMS coarse cells
    int* d_p_offset_ = nullptr;      // lazy legacy buffer

    int* d_p_offset_p = nullptr;
    int* d_cell_offset_data = nullptr;

    int *d_start_index_ = nullptr;   // [numc] device buffer, cell start index
    int *d_end_index_ = nullptr;     // [numc] device buffer, cell end index
    int *d_hash_ = nullptr;          // [nump_capacity] lazy legacy buffer
    int *d_index_ = nullptr;         // [nump_capacity]
    int *d_index_alt_ = nullptr;     // persistent CUB SortPairs / Hilbert SMS self index output

    int *hashp = nullptr;            // [nump_capacity] lazy legacy buffer
    int *d_hash_p = nullptr;         // [nump_capacity] lazy legacy buffer
    int *cell_num_ = nullptr;
    int *cell_num_two = nullptr;     // lazy legacy buffer
    int *cell_type = nullptr;        // lazy legacy buffer
    int* d_cell_offset_M = nullptr; // owns micro offsets and the coarse arrays

    int* d_task_array_offset_32_ = nullptr; // [numc] result of prescan
    int *d_block_reqs_ = nullptr;           // [numc] for SMS Mode
    int *d_breqs_offset_ = nullptr;         // [numc] lazy legacy buffer
    int *d_num_block_ = nullptr;            // [1] lazy legacy buffer
    int h_num_block_ = 0;
    BlockTask *d_block_task_ = nullptr;     // [task_capacity]
    SameCellForceAccum *d_same_cell_force_accum_ = nullptr;

    int *d_middle_value_ = nullptr;         // [1] for Hybrid Mode
    bool legacy_prescan_allocated_ = false;

    // One persistent device allocation shared by CUB scans and radix sorts.
    void *d_cub_temp_ = nullptr;
    size_t cub_temp_bytes_ = 0;

};

}

#endif/*_SPH_ARRANGEMENT_CUH*/
