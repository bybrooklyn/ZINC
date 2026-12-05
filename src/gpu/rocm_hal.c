#include <dlfcn.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* Runtime-loaded AMD ROCm HIP backend (zero compile-time ROCm SDK dependency). */

typedef int hipError_t;
typedef struct {
    char   name[256];
    size_t totalGlobalMem;
    size_t sharedMemPerBlock;
    int    regsPerBlock;
    int    warpSize;
    int    maxThreadsPerBlock;
    int    maxThreadsDim[3];
    int    maxGridSize[3];
    int    clockRate;
    int    memoryClockRate;
    int    memoryBusWidth;
    size_t totalConstMem;
    int    major;
    int    minor;
    int    multiProcessorCount;
    char   _pad[1024];
} hipDeviceProp_t;

typedef struct {
    char     name[128];
    uint64_t vram_total;
    uint64_t vram_free;
    int      cc_major;
    int      cc_minor;
    int      cu_count;
    int      warp_size;
} Q4zRocmDev;

typedef hipError_t (*pfn_hipGetDeviceCount)(int *);
typedef hipError_t (*pfn_hipSetDevice)(int);
typedef hipError_t (*pfn_hipGetDeviceProperties)(hipDeviceProp_t *, int);
typedef hipError_t (*pfn_hipMemGetInfo)(size_t *, size_t *);

static void *g_hip_lib = NULL;
static pfn_hipGetDeviceCount g_hipGetDeviceCount = NULL;
static pfn_hipSetDevice g_hipSetDevice = NULL;
static pfn_hipGetDeviceProperties g_hipGetDeviceProperties = NULL;
static pfn_hipMemGetInfo g_hipMemGetInfo = NULL;

static bool load_hip(void) {
    if (g_hip_lib) return true;
    g_hip_lib = dlopen("libamdhip64.so", RTLD_LAZY);
    if (!g_hip_lib) g_hip_lib = dlopen("libamdhip64.so.6", RTLD_LAZY);
    if (!g_hip_lib) return false;
    g_hipGetDeviceCount = (pfn_hipGetDeviceCount)dlsym(g_hip_lib, "hipGetDeviceCount");
    g_hipSetDevice = (pfn_hipSetDevice)dlsym(g_hip_lib, "hipSetDevice");
    g_hipGetDeviceProperties = (pfn_hipGetDeviceProperties)dlsym(g_hip_lib, "hipGetDeviceProperties");
    g_hipMemGetInfo = (pfn_hipMemGetInfo)dlsym(g_hip_lib, "hipMemGetInfo");
    if (!g_hipGetDeviceCount || !g_hipSetDevice || !g_hipGetDeviceProperties || !g_hipMemGetInfo) {
        dlclose(g_hip_lib);
        g_hip_lib = NULL;
        return false;
    }
    return true;
}

int q4z_rocm_device_count(void) {
    if (!load_hip()) return 0;
    int n = 0;
    if (g_hipGetDeviceCount(&n) != 0 || n <= 0) return 0;
    return n;
}

bool q4z_rocm_device_info(int ordinal, Q4zRocmDev *out) {
    if (!load_hip() || !out) return false;
    memset(out, 0, sizeof(*out));
    if (g_hipSetDevice(ordinal) != 0) return false;
    hipDeviceProp_t prop;
    memset(&prop, 0, sizeof(prop));
    if (g_hipGetDeviceProperties(&prop, ordinal) != 0) return false;
    size_t f = 0, t = prop.totalGlobalMem;
    g_hipMemGetInfo(&f, &t);
    snprintf(out->name, sizeof(out->name), "%s", prop.name);
    out->vram_total = (uint64_t)t;
    out->vram_free  = (uint64_t)f;
    out->cc_major   = prop.major;
    out->cc_minor   = prop.minor;
    out->cu_count   = prop.multiProcessorCount;
    out->warp_size  = prop.warpSize;
    return true;
}
