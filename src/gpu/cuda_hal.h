#ifndef QWEN4_CUDA_HAL_H
#define QWEN4_CUDA_HAL_H

#include <stddef.h>
#include <stdint.h>

typedef uint64_t Qwen4DevPtr;
typedef void    *Qwen4Stream;
typedef void    *Qwen4Event;
typedef void    *Qwen4Module;
typedef void    *Qwen4Func;

typedef struct {
    char     name[128];
    uint64_t vram_total;
    uint64_t vram_free;
    int      cc_major, cc_minor, sm_count, warp_size;
    bool     has_int8_dot, has_fp16_mma;
} Qwen4DevInfo;

typedef struct {
    void        *host_ptr;
    Qwen4DevPtr  dev_ptr;
    size_t       bytes;
} Qwen4HostRing;

bool qwen4_cuda_init(int device_ordinal);
int  qwen4_cuda_device_count(void);
bool qwen4_cuda_set_device(int device_ordinal);
void qwen4_cuda_shutdown(void);
bool qwen4_cuda_dev_info(Qwen4DevInfo *out);
bool qwen4_cuda_mem_info(uint64_t *out_free, uint64_t *out_total);

Qwen4DevPtr qwen4_cuda_buf_alloc(size_t bytes);
void        qwen4_cuda_buf_free(Qwen4DevPtr ptr);
bool        qwen4_cuda_buf_upload(Qwen4DevPtr dst, const void *src, size_t bytes, Qwen4Stream stream);
bool        qwen4_cuda_buf_download(void *dst, Qwen4DevPtr src, size_t bytes, Qwen4Stream stream);
bool        qwen4_cuda_buf_copy(Qwen4DevPtr dst, Qwen4DevPtr src, size_t bytes, Qwen4Stream stream);

Qwen4Stream qwen4_cuda_stream_create(void);
void        qwen4_cuda_stream_destroy(Qwen4Stream s);
bool        qwen4_cuda_stream_sync(Qwen4Stream s);

Qwen4Event  qwen4_cuda_event_create(void);
Qwen4Event  qwen4_cuda_event_create_timed(void);
bool        qwen4_cuda_event_elapsed(Qwen4Event a, Qwen4Event b, float *ms);
void        qwen4_cuda_event_destroy(Qwen4Event e);
bool        qwen4_cuda_event_record(Qwen4Event e, Qwen4Stream s);
bool        qwen4_cuda_event_sync(Qwen4Event e);

bool qwen4_cuda_host_ring_alloc(size_t bytes, Qwen4HostRing *out);
void qwen4_cuda_host_ring_free(Qwen4HostRing *ring);

/* Load PTX directly via CUDA Driver API (works without nvcc). */
Qwen4Module qwen4_cuda_load_ptx(const char *ptx_src);
void        qwen4_cuda_unload_module(Qwen4Module mod);
Qwen4Func   qwen4_cuda_get_func(Qwen4Module mod, const char *name);
bool        qwen4_cuda_launch(Qwen4Func fn,
                              uint32_t gx, uint32_t gy, uint32_t gz,
                              uint32_t bx, uint32_t by, uint32_t bz,
                              uint32_t smem_bytes, Qwen4Stream stream,
                              void **kernel_params);

#endif
