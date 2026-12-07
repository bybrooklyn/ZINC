#define _GNU_SOURCE
#include "cuda_hal.h"

#include <dlfcn.h>
#include <string.h>

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;

#define Q4Z_MAX_CUDA_DEVS 16

static struct {
    void     *lib;
    CUdevice  devs[Q4Z_MAX_CUDA_DEVS];
    CUcontext ctxs[Q4Z_MAX_CUDA_DEVS];
    int       dev_count;
    int       cur_dev;
    CUdevice  dev;
    CUcontext ctx;
    bool      ready;

    CUresult (*cuInit)(unsigned);
    CUresult (*cuDeviceGetCount)(int *);
    CUresult (*cuDeviceGet)(CUdevice *, int);
    CUresult (*cuDeviceGetName)(char *, int, CUdevice);
    CUresult (*cuDeviceGetAttribute)(int *, int, CUdevice);
    CUresult (*cuCtxCreate)(CUcontext *, unsigned, CUdevice);
    CUresult (*cuCtxSetCurrent)(CUcontext);
    CUresult (*cuCtxDestroy)(CUcontext);
    CUresult (*cuMemGetInfo)(size_t *, size_t *);
    CUresult (*cuMemAlloc)(uint64_t *, size_t);
    CUresult (*cuMemFree)(uint64_t);
    CUresult (*cuMemcpyHtoD)(uint64_t, const void *, size_t);
    CUresult (*cuMemcpyHtoDAsync)(uint64_t, const void *, size_t, void *);
    CUresult (*cuMemcpyDtoH)(void *, uint64_t, size_t);
    CUresult (*cuMemcpyDtoHAsync)(void *, uint64_t, size_t, void *);
    CUresult (*cuMemcpyDtoDAsync)(uint64_t, uint64_t, size_t, void *);
    CUresult (*cuStreamCreate)(void **, unsigned);
    CUresult (*cuStreamDestroy)(void *);
    CUresult (*cuStreamSynchronize)(void *);
    CUresult (*cuEventCreate)(void **, unsigned);
    CUresult (*cuEventDestroy)(void *);
    CUresult (*cuEventRecord)(void *, void *);
    CUresult (*cuEventSynchronize)(void *);
    CUresult (*cuEventElapsedTime)(float *, void *, void *);
    CUresult (*cuMemHostAlloc)(void **, size_t, unsigned);
    CUresult (*cuMemFreeHost)(void *);
    CUresult (*cuMemHostGetDevicePointer)(uint64_t *, void *, unsigned);
    CUresult (*cuModuleLoadData)(void **, const void *);
    CUresult (*cuModuleUnload)(void *);
    CUresult (*cuModuleGetFunction)(void **, void *, const char *);
    CUresult (*cuLaunchKernel)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **);
    CUresult (*cuStreamBeginCapture)(void *, int);
    CUresult (*cuStreamEndCapture)(void *, void **);
    CUresult (*cuGraphInstantiate)(void **, void *, unsigned long long);
    CUresult (*cuGraphLaunch)(void *, void *);
    CUresult (*cuGraphExecDestroy)(void *);
    CUresult (*cuGraphDestroy)(void *);
} G = {0};

// A context is current only on the thread that made it current; serve's connection
// threads call in too, so each entry point binds it once per thread.
static __thread CUcontext tl_ctx;
static void bind(void) {
    if (G.ctx && tl_ctx != G.ctx && G.cuCtxSetCurrent && G.cuCtxSetCurrent(G.ctx) == 0) tl_ctx = G.ctx;
}

bool qwen4_cuda_init(int device_ordinal) {
    if (device_ordinal < 0 || device_ordinal >= Q4Z_MAX_CUDA_DEVS) return false;
    if (!G.lib) {
        G.lib = dlopen("libcuda.so.1", RTLD_LAZY);
        if (!G.lib) G.lib = dlopen("libcuda.so", RTLD_LAZY);
        if (!G.lib) return false;

        G.cuInit                    = dlsym(G.lib, "cuInit");
        G.cuDeviceGetCount          = dlsym(G.lib, "cuDeviceGetCount");
        G.cuDeviceGet               = dlsym(G.lib, "cuDeviceGet");
        G.cuDeviceGetName           = dlsym(G.lib, "cuDeviceGetName");
        G.cuDeviceGetAttribute      = dlsym(G.lib, "cuDeviceGetAttribute");
        G.cuCtxCreate               = dlsym(G.lib, "cuCtxCreate_v2");
        G.cuCtxSetCurrent           = dlsym(G.lib, "cuCtxSetCurrent");
        G.cuCtxDestroy              = dlsym(G.lib, "cuCtxDestroy_v2");
        G.cuMemGetInfo              = dlsym(G.lib, "cuMemGetInfo_v2");
        G.cuMemAlloc                = dlsym(G.lib, "cuMemAlloc_v2");
        G.cuMemFree                 = dlsym(G.lib, "cuMemFree_v2");
        G.cuMemcpyHtoD              = dlsym(G.lib, "cuMemcpyHtoD_v2");
        G.cuMemcpyHtoDAsync         = dlsym(G.lib, "cuMemcpyHtoDAsync_v2");
        G.cuMemcpyDtoH              = dlsym(G.lib, "cuMemcpyDtoH_v2");
        G.cuMemcpyDtoHAsync         = dlsym(G.lib, "cuMemcpyDtoHAsync_v2");
        G.cuMemcpyDtoDAsync         = dlsym(G.lib, "cuMemcpyDtoDAsync_v2");
        G.cuStreamCreate            = dlsym(G.lib, "cuStreamCreate");
        G.cuStreamDestroy           = dlsym(G.lib, "cuStreamDestroy_v2");
        G.cuStreamSynchronize       = dlsym(G.lib, "cuStreamSynchronize");
        G.cuEventCreate             = dlsym(G.lib, "cuEventCreate");
        G.cuEventDestroy            = dlsym(G.lib, "cuEventDestroy_v2");
        G.cuEventRecord             = dlsym(G.lib, "cuEventRecord");
        G.cuEventSynchronize        = dlsym(G.lib, "cuEventSynchronize");
        G.cuEventElapsedTime        = dlsym(G.lib, "cuEventElapsedTime");
        G.cuMemHostAlloc            = dlsym(G.lib, "cuMemHostAlloc");
        G.cuMemFreeHost             = dlsym(G.lib, "cuMemFreeHost");
        G.cuMemHostGetDevicePointer = dlsym(G.lib, "cuMemHostGetDevicePointer_v2");
        G.cuModuleLoadData          = dlsym(G.lib, "cuModuleLoadData");
        G.cuModuleUnload            = dlsym(G.lib, "cuModuleUnload");
        G.cuModuleGetFunction       = dlsym(G.lib, "cuModuleGetFunction");
        G.cuLaunchKernel            = dlsym(G.lib, "cuLaunchKernel");
        G.cuStreamBeginCapture      = dlsym(G.lib, "cuStreamBeginCapture_v2");
        G.cuStreamEndCapture        = dlsym(G.lib, "cuStreamEndCapture");
        G.cuGraphInstantiate        = dlsym(G.lib, "cuGraphInstantiateWithFlags");
        G.cuGraphLaunch             = dlsym(G.lib, "cuGraphLaunch");
        G.cuGraphExecDestroy        = dlsym(G.lib, "cuGraphExecDestroy");
        G.cuGraphDestroy            = dlsym(G.lib, "cuGraphDestroy");

        int count = 0;
        if (!G.cuInit || !G.cuDeviceGetCount || !G.cuDeviceGet || !G.cuCtxCreate ||
            G.cuInit(0) != 0 || G.cuDeviceGetCount(&count) != 0 || count <= 0) {
            dlclose(G.lib);
            memset(&G, 0, sizeof(G));
            return false;
        }
        G.dev_count = count < Q4Z_MAX_CUDA_DEVS ? count : Q4Z_MAX_CUDA_DEVS;
    }

    if (device_ordinal >= G.dev_count) return false;
    if (!G.ctxs[device_ordinal]) {
        if (G.cuDeviceGet(&G.devs[device_ordinal], device_ordinal) != 0 ||
            G.cuCtxCreate(&G.ctxs[device_ordinal], 0x08 /* CU_CTX_MAP_HOST */, G.devs[device_ordinal]) != 0) {
            return false;
        }
    } else if (G.cuCtxSetCurrent) {
        if (G.cuCtxSetCurrent(G.ctxs[device_ordinal]) != 0) return false;
    }
    G.cur_dev = device_ordinal;
    G.dev = G.devs[device_ordinal];
    G.ctx = G.ctxs[device_ordinal];
    tl_ctx = G.ctx;
    G.ready = true;
    return true;
}

int qwen4_cuda_device_count(void) {
    if (!G.ready && !qwen4_cuda_init(0)) return 0;
    return G.dev_count;
}

bool qwen4_cuda_set_device(int device_ordinal) {
    return qwen4_cuda_init(device_ordinal);
}

void qwen4_cuda_shutdown(void) {
    bind();
    if (!G.ready) return;
    if (G.cuCtxDestroy) {
        for (int i = 0; i < Q4Z_MAX_CUDA_DEVS; i++) {
            if (G.ctxs[i]) G.cuCtxDestroy(G.ctxs[i]);
        }
    }
    if (G.lib) dlclose(G.lib);
    memset(&G, 0, sizeof(G));
}

bool qwen4_cuda_mem_info(uint64_t *out_free, uint64_t *out_total) {
    bind();
    if (!G.ready || !G.cuMemGetInfo) return false;
    size_t f = 0, t = 0;
    if (G.cuMemGetInfo(&f, &t) != 0) return false;
    if (out_free) *out_free = f;
    if (out_total) *out_total = t;
    return true;
}

bool qwen4_cuda_dev_info(Qwen4DevInfo *out) {
    bind();
    if (!G.ready || !out) return false;
    memset(out, 0, sizeof(*out));
    if (G.cuDeviceGetName) G.cuDeviceGetName(out->name, (int)sizeof(out->name), G.dev);
    qwen4_cuda_mem_info(&out->vram_free, &out->vram_total);
    if (G.cuDeviceGetAttribute) {
        G.cuDeviceGetAttribute(&out->warp_size, 10, G.dev); // CU_DEVICE_ATTRIBUTE_WARP_SIZE
        G.cuDeviceGetAttribute(&out->sm_count, 16, G.dev);  // CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
        G.cuDeviceGetAttribute(&out->cc_major, 75, G.dev);
        G.cuDeviceGetAttribute(&out->cc_minor, 76, G.dev);
    }
    out->has_int8_dot = (out->cc_major > 6) || (out->cc_major == 6 && out->cc_minor >= 1);
    out->has_fp16_mma = (out->cc_major >= 7);
    return true;
}

Qwen4DevPtr qwen4_cuda_buf_alloc(size_t bytes) {
    bind();
    if (!G.ready || !G.cuMemAlloc || bytes == 0) return 0;
    uint64_t ptr = 0;
    return G.cuMemAlloc(&ptr, bytes) == 0 ? ptr : 0;
}

void qwen4_cuda_buf_free(Qwen4DevPtr ptr) {
    bind();
    if (G.ready && G.cuMemFree && ptr) G.cuMemFree(ptr);
}

bool qwen4_cuda_buf_upload(Qwen4DevPtr dst, const void *src, size_t bytes, Qwen4Stream stream) {
    bind();
    if (!G.ready) return false;
    if (stream && G.cuMemcpyHtoDAsync) return G.cuMemcpyHtoDAsync(dst, src, bytes, stream) == 0;
    return G.cuMemcpyHtoD && G.cuMemcpyHtoD(dst, src, bytes) == 0;
}

bool qwen4_cuda_buf_download(void *dst, Qwen4DevPtr src, size_t bytes, Qwen4Stream stream) {
    bind();
    if (!G.ready) return false;
    if (stream && G.cuMemcpyDtoHAsync) return G.cuMemcpyDtoHAsync(dst, src, bytes, stream) == 0;
    return G.cuMemcpyDtoH && G.cuMemcpyDtoH(dst, src, bytes) == 0;
}

bool qwen4_cuda_buf_copy(Qwen4DevPtr dst, Qwen4DevPtr src, size_t bytes, Qwen4Stream stream) {
    if (!G.ready || !G.cuMemcpyDtoDAsync) return false;
    return G.cuMemcpyDtoDAsync(dst, src, bytes, stream) == 0;
}

Qwen4Stream qwen4_cuda_stream_create(void) {
    bind();
    void *s = nullptr;
    if (!G.ready || !G.cuStreamCreate) return nullptr;
    return G.cuStreamCreate(&s, 1 /* CU_STREAM_NON_BLOCKING */) == 0 ? s : nullptr;
}

void qwen4_cuda_stream_destroy(Qwen4Stream s) {
    bind();
    if (G.ready && G.cuStreamDestroy && s) G.cuStreamDestroy(s);
}

bool qwen4_cuda_stream_sync(Qwen4Stream s) {
    bind();
    return G.ready && G.cuStreamSynchronize && G.cuStreamSynchronize(s) == 0;
}

Qwen4Event qwen4_cuda_event_create(void) {
    bind();
    void *e = nullptr;
    if (!G.ready || !G.cuEventCreate) return nullptr;
    return G.cuEventCreate(&e, 2 /* CU_EVENT_DISABLE_TIMING */) == 0 ? e : nullptr;
}

/* an event that records time (for the kernel profiler) */
Qwen4Event qwen4_cuda_event_create_timed(void) {
    bind();
    void *e = nullptr;
    if (!G.ready || !G.cuEventCreate) return nullptr;
    return G.cuEventCreate(&e, 0) == 0 ? e : nullptr;
}

bool qwen4_cuda_event_elapsed(Qwen4Event a, Qwen4Event b, float *ms) {
    bind();
    return G.ready && G.cuEventElapsedTime && G.cuEventElapsedTime(ms, a, b) == 0;
}

void qwen4_cuda_event_destroy(Qwen4Event e) {
    bind();
    if (G.ready && G.cuEventDestroy && e) G.cuEventDestroy(e);
}

bool qwen4_cuda_event_record(Qwen4Event e, Qwen4Stream s) {
    bind();
    return G.ready && G.cuEventRecord && G.cuEventRecord(e, s) == 0;
}

bool qwen4_cuda_event_sync(Qwen4Event e) {
    bind();
    return G.ready && G.cuEventSynchronize && G.cuEventSynchronize(e) == 0;
}

bool qwen4_cuda_host_ring_alloc(size_t bytes, Qwen4HostRing *out) {
    bind();
    if (!G.ready || !out || !G.cuMemHostAlloc || !G.cuMemHostGetDevicePointer) return false;
    memset(out, 0, sizeof(*out));
    void *hp = nullptr;
    uint64_t dp = 0;
    /* CU_MEMHOSTALLOC_PORTABLE (1) | CU_MEMHOSTALLOC_DEVICEMAP (2) */
    if (G.cuMemHostAlloc(&hp, bytes, 3) != 0) return false;
    if (G.cuMemHostGetDevicePointer(&dp, hp, 0) != 0) {
        G.cuMemFreeHost(hp);
        return false;
    }
    memset(hp, 0, bytes);
    out->host_ptr = hp;
    out->dev_ptr  = dp;
    out->bytes    = bytes;
    return true;
}

void qwen4_cuda_host_ring_free(Qwen4HostRing *ring) {
    bind();
    if (G.ready && ring && ring->host_ptr && G.cuMemFreeHost) {
        G.cuMemFreeHost(ring->host_ptr);
        memset(ring, 0, sizeof(*ring));
    }
}

Qwen4Module qwen4_cuda_load_ptx(const char *ptx_src) {
    bind();
    void *mod = nullptr;
    if (!G.ready || !G.cuModuleLoadData || !ptx_src) return nullptr;
    return G.cuModuleLoadData(&mod, ptx_src) == 0 ? mod : nullptr;
}

void qwen4_cuda_unload_module(Qwen4Module mod) {
    bind();
    if (G.ready && G.cuModuleUnload && mod) G.cuModuleUnload(mod);
}

Qwen4Func qwen4_cuda_get_func(Qwen4Module mod, const char *name) {
    bind();
    void *fn = nullptr;
    if (!G.ready || !G.cuModuleGetFunction || !mod || !name) return nullptr;
    return G.cuModuleGetFunction(&fn, mod, name) == 0 ? fn : nullptr;
}

bool qwen4_cuda_launch(Qwen4Func fn,
                       uint32_t gx, uint32_t gy, uint32_t gz,
                       uint32_t bx, uint32_t by, uint32_t bz,
                       uint32_t smem_bytes, Qwen4Stream stream,
                       void **kernel_params) {
    bind();
    if (!G.ready || !G.cuLaunchKernel || !fn) return false;
    return G.cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, smem_bytes, stream, kernel_params, nullptr) == 0;
}

// CUDA graphs: record a stream's launches once, replay them with one call.
bool qwen4_cuda_graphs_available(void) {
    bind();
    return G.ready && G.cuStreamBeginCapture && G.cuStreamEndCapture && G.cuGraphInstantiate && G.cuGraphLaunch;
}

bool qwen4_cuda_capture_begin(Qwen4Stream stream) {
    bind();
    return qwen4_cuda_graphs_available() && G.cuStreamBeginCapture(stream, 2 /* RELAXED */) == 0;
}

// Ends the capture and instantiates it; *exec is null on failure.
bool qwen4_cuda_capture_end(Qwen4Stream stream, void **exec) {
    bind();
    *exec = nullptr;
    void *graph = nullptr;
    if (G.cuStreamEndCapture(stream, &graph) != 0 || !graph) return false;
    bool ok = G.cuGraphInstantiate(exec, graph, 0) == 0;
    G.cuGraphDestroy(graph);
    return ok;
}

bool qwen4_cuda_graph_launch(void *exec, Qwen4Stream stream) {
    bind();
    return G.cuGraphLaunch(exec, stream) == 0;
}

void qwen4_cuda_graph_destroy(void *exec) {
    bind();
    if (exec && G.cuGraphExecDestroy) G.cuGraphExecDestroy(exec);
}
