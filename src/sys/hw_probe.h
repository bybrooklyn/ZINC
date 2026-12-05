#ifndef QWEN4_HW_PROBE_H
#define QWEN4_HW_PROBE_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    bool     gpu_available;
    char     gpu_name[128];
    int      cc_major, cc_minor, driver_version;
    uint64_t vram_total_bytes, vram_free_bytes, vram_used_bytes;
    double   pcie_h2d_gbs, vram_d2d_gbs;
} Qwen4CudaProbe;

typedef struct {
    bool has_avx512f, has_avx512bw, has_avx512vnni, has_avx512vbmi2, has_avx512bf16, has_gfni, has_f16c;
} Qwen4CpuFlags;

typedef struct {
    double   nvme_read_gbs;
    bool     used_odirect;
    uint64_t disk_free_bytes;
} Qwen4StorageProbe;

typedef struct {
    bool hugepage_2m_available, madv_collapse_ok;
} Qwen4HugepageProbe;

void   qwen4_probe_cpu_flags(Qwen4CpuFlags *out);
void   qwen4_probe_cuda(Qwen4CudaProbe *out, bool run_bench);
void   qwen4_bench_ddr(uint32_t nthreads, const int *cpu_ids, double *out_triad_gbs, double *out_read_gbs);
void   qwen4_probe_storage(Qwen4StorageProbe *out, bool run_bench);
void   qwen4_probe_hugepages(Qwen4HugepageProbe *out);
bool   qwen4_set_high_priority(int target_nice, int *out_actual_nice);
void   qwen4_pin_thread_cpu(int cpu_id);
double qwen4_now_sec(void);

#endif
