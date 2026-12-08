/* Vulkan backend (AMD, Intel, any Vulkan 1.2 GPU): the loader is opened at run time, so
 * building needs no SDK. Device pointers are buffer device addresses; a kernel's CUDA
 * parameters are its push constants (layout read from the SPIR-V). A stream records into a
 * command buffer with a barrier before each command (CUDA's in-order streams) and submits
 * every 64 commands or at a sync; its timeline semaphore counts submissions. */
#if !defined(__APPLE__)
#define _GNU_SOURCE
#include "vk_defs.h"
#include <dlfcn.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef VkCommandBuffer CB;
typedef VkPhysicalDevice PD;
typedef const void *A; /* allocation callbacks (always NULL) */
#define FNS(X)                                                                                                         \
    X(void, vkGetPhysicalDeviceProperties2, (PD, VkPhysicalDeviceProperties2 *))                                       \
    X(void, vkGetPhysicalDeviceFeatures2, (PD, VkPhysicalDeviceFeatures2 *))                                           \
    X(void, vkGetPhysicalDeviceMemoryProperties2, (PD, VkPhysicalDeviceMemoryProperties2 *))                           \
    X(void, vkGetPhysicalDeviceQueueFamilyProperties, (PD, uint32_t *, VkQueueFamilyProperties *))                     \
    X(VkResult, vkEnumerateDeviceExtensionProperties, (PD, const char *, uint32_t *, VkExtensionProperties *))         \
    X(VkResult, vkEnumeratePhysicalDevices, (VkInstance, uint32_t *, PD *))                                            \
    X(VkResult, vkCreateDevice, (PD, const VkDeviceCreateInfo *, A, VkDevice *))                                       \
    X(PFN_vkVoid, vkGetDeviceProcAddr, (VkDevice, const char *))
#define DFNS(X)                                                                                                        \
    X(void, vkGetDeviceQueue, (VkDevice, uint32_t, uint32_t, VkQueue *))                                               \
    X(VkResult, vkCreateBuffer, (VkDevice, const VkBufferCreateInfo *, A, VkBuffer *))                                 \
    X(void, vkDestroyBuffer, (VkDevice, VkBuffer, A))                                                                  \
    X(void, vkGetBufferMemoryRequirements, (VkDevice, VkBuffer, VkMemoryRequirements *))                               \
    X(VkResult, vkAllocateMemory, (VkDevice, const VkMemoryAllocateInfo *, A, VkDeviceMemory *))                       \
    X(void, vkFreeMemory, (VkDevice, VkDeviceMemory, A))                                                               \
    X(VkResult, vkBindBufferMemory, (VkDevice, VkBuffer, VkDeviceMemory, uint64_t))                                    \
    X(VkResult, vkMapMemory, (VkDevice, VkDeviceMemory, uint64_t, uint64_t, uint32_t, void **))                        \
    X(uint64_t, vkGetBufferDeviceAddress, (VkDevice, const VkBufferDeviceAddressInfo *))                               \
    X(VkResult, vkCreateShaderModule, (VkDevice, const VkShaderModuleCreateInfo *, A, VkShaderModule *))               \
    X(VkResult, vkCreatePipelineLayout, (VkDevice, const VkPipelineLayoutCreateInfo *, A, VkPipelineLayout *))         \
    X(VkResult, vkCreateComputePipelines, (VkDevice, uint64_t, uint32_t, const VkComputePipelineCreateInfo *, A, VkPipeline *)) \
    X(VkResult, vkCreateCommandPool, (VkDevice, const VkCommandPoolCreateInfo *, A, VkCommandPool *))                  \
    X(VkResult, vkAllocateCommandBuffers, (VkDevice, const VkCommandBufferAllocateInfo *, CB *))                       \
    X(VkResult, vkBeginCommandBuffer, (CB, const VkCommandBufferBeginInfo *))                                          \
    X(VkResult, vkEndCommandBuffer, (CB))                                                                              \
    X(VkResult, vkResetCommandBuffer, (CB, uint32_t))                                                                  \
    X(void, vkCmdBindPipeline, (CB, uint32_t, VkPipeline))                                                             \
    X(void, vkCmdPushConstants, (CB, VkPipelineLayout, uint32_t, uint32_t, uint32_t, const void *))                    \
    X(void, vkCmdDispatch, (CB, uint32_t, uint32_t, uint32_t))                                                         \
    X(void, vkCmdPipelineBarrier, (CB, uint32_t, uint32_t, uint32_t, uint32_t, const VkMemoryBarrier *, uint32_t, A, uint32_t, A)) \
    X(void, vkCmdCopyBuffer, (CB, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy *))                                 \
    X(VkResult, vkQueueSubmit, (VkQueue, uint32_t, const VkSubmitInfo *, uint64_t))                                    \
    X(VkResult, vkCreateSemaphore, (VkDevice, const VkSemaphoreCreateInfo *, A, VkSemaphore *))                        \
    X(VkResult, vkGetSemaphoreCounterValue, (VkDevice, VkSemaphore, uint64_t *))                                       \
    X(VkResult, vkCreateQueryPool, (VkDevice, const VkQueryPoolCreateInfo *, A, VkQueryPool *))                        \
    X(void, vkCmdResetQueryPool, (CB, VkQueryPool, uint32_t, uint32_t))                                                \
    X(void, vkCmdWriteTimestamp, (CB, uint32_t, VkQueryPool, uint32_t))                                                \
    X(VkResult, vkGetQueryPoolResults, (VkDevice, VkQueryPool, uint32_t, uint32_t, size_t, void *, uint64_t, uint32_t)) \
    X(void, vkDestroyQueryPool, (VkDevice, VkQueryPool, A)) \
    X(VkResult, vkGetMemoryHostPointerPropertiesEXT, (VkDevice, uint32_t, const void *, VkMemoryHostPointerPropertiesEXT *))
#define DECL(r, f, args) static r(*f) args;
FNS(DECL)
DFNS(DECL)
static PFN_vkVoid (*getInstanceProcAddr)(VkInstance, const char *);
static VkResult (*createInstance)(const VkInstanceCreateInfo *, const void *, VkInstance *);

static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static VkInstance inst;
static VkPhysicalDevice pds[16], pd;
static int npd, cur = -1;
static VkDevice dev;
static VkQueue queue;
static uint32_t qfam, ts_bits;
static VkPhysicalDeviceProperties2 props;
static VkPhysicalDeviceMemoryProperties2 memp;
static uint32_t sg_min, sg_max, sg_size;
static bool has_dot, has_sgctl, has_budget, has_coop, has_hostmem, sg32;
static uint64_t host_align;
static char driver[256];
static int eager = 4; /* ZINC_VK_EAGER: commands before an early submit (0: none) */

static double mono_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}
static double wait_limit_s(void) {
    const char *v = getenv("ZINC_GPU_TIMEOUT_S");
    double l = v ? atof(v) : 120.0;
    return l <= 0 ? 1e18 : l;
}

/* ---- device choice: discrete GPUs first, then integrated; ZINC_VK_DEVICE=index or name ---- */
static bool has_ext(VkPhysicalDevice p, const char *name) {
    uint32_t n = 0;
    vkEnumerateDeviceExtensionProperties(p, NULL, &n, NULL);
    VkExtensionProperties *e = calloc(n ? n : 1, sizeof *e);
    vkEnumerateDeviceExtensionProperties(p, NULL, &n, e);
    bool ok = false;
    for (uint32_t i = 0; i < n && !ok; i++) ok = !strcmp(e[i].extensionName, name);
    free(e);
    return ok;
}

static void dev_props(VkPhysicalDevice p, VkPhysicalDeviceProperties2 *o) {
    memset(o, 0, sizeof *o);
    o->sType = ST_PROPERTIES_2;
    vkGetPhysicalDeviceProperties2(p, o);
}

static bool open_instance(void) {
    if (inst) return true;
    if (getenv("ZINC_GPU") && !strcmp(getenv("ZINC_GPU"), "cpu")) return false;
    void *lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) lib = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) return false;
    getInstanceProcAddr = (PFN_vkVoid(*)(VkInstance, const char *))dlsym(lib, "vkGetInstanceProcAddr");
    if (!getInstanceProcAddr) return false;
    createInstance = (VkResult(*)(const VkInstanceCreateInfo *, const void *, VkInstance *))getInstanceProcAddr(NULL, "vkCreateInstance");
    VkApplicationInfo app = { ST_APPLICATION_INFO, NULL, "zn", 1, "ZInC", 1, VK_API(1, 2) };
    const char *layer = "VK_LAYER_KHRONOS_validation";
    bool val = getenv("ZINC_VK_VALIDATE") != NULL;
    VkInstanceCreateInfo ci = { ST_INSTANCE_CREATE_INFO, NULL, 0, &app, val ? 1u : 0u, &layer, 0, NULL };
    if (!createInstance || createInstance(&ci, NULL, &inst) != 0) return inst = NULL, false;
#define LOAD(r, f, args) f = (r(*) args)getInstanceProcAddr(inst, #f);
    FNS(LOAD)
    uint32_t n = 16;
    VkPhysicalDevice all[16];
    if (!vkEnumeratePhysicalDevices || vkEnumeratePhysicalDevices(inst, &n, all) < 0) return false;
    for (int pass = 0; pass < 3; pass++) /* discrete, integrated, the rest */
        for (uint32_t i = 0; i < n; i++) {
            VkPhysicalDeviceProperties2 p;
            dev_props(all[i], &p);
            uint32_t t = p.properties.deviceType;
            int k = t == DEVICE_DISCRETE ? 0 : t == DEVICE_INTEGRATED ? 1 : 2;
            if (k == pass && p.properties.apiVersion >= VK_API(1, 2)) pds[npd++] = all[i];
        }
    const char *want = getenv("ZINC_VK_DEVICE");
    if (want && *want) { /* move the named device to the front */
        int hit = -1;
        char *end;
        long idx = strtol(want, &end, 10);
        if (!*end && idx >= 0 && idx < npd) hit = (int)idx;
        for (int i = 0; i < npd && hit < 0; i++) {
            VkPhysicalDeviceProperties2 p;
            dev_props(pds[i], &p);
            if (strcasestr(p.properties.deviceName, want)) hit = i;
        }
        if (hit > 0) {
            VkPhysicalDevice h = pds[hit];
            memmove(pds + 1, pds, (size_t)hit * sizeof *pds);
            pds[0] = h;
        }
    }
    return npd > 0;
}

int zinc_vk_device_count(void) {
    pthread_mutex_lock(&mu);
    int n = open_instance() ? npd : 0;
    pthread_mutex_unlock(&mu);
    return n;
}

static uint32_t pick_type(uint32_t bits, uint32_t want, uint32_t prefer) {
    VkPhysicalDeviceMemoryProperties *m = &memp.memoryProperties;
    for (int pass = 0; pass < 2; pass++)
        for (uint32_t i = 0; i < m->memoryTypeCount; i++) {
            uint32_t f = m->memoryTypes[i].propertyFlags;
            if ((bits >> i & 1) && (f & want) == want && (pass || (f & prefer) == prefer)) return i;
        }
    return UINT32_MAX;
}

static bool make_device(void) {
    VkPhysicalDeviceVulkan11Features f11 = { ST_VULKAN_1_1_FEATURES, NULL, {0} };
    VkPhysicalDeviceVulkan12Features f12 = { ST_VULKAN_1_2_FEATURES, &f11, {0} };
    VkPhysicalDeviceVulkan13Features f13 = { ST_VULKAN_1_3_FEATURES, &f12, {0} };
    VkPhysicalDeviceFeatures2 f = { ST_FEATURES_2, NULL, {0} };
    bool v13 = props.properties.apiVersion >= VK_API(1, 3);
    f.pNext = v13 ? (void *)&f13 : (void *)&f12;
    vkGetPhysicalDeviceFeatures2(pd, &f);
    if (!f12.f[F12_bufferDeviceAddress] || !f12.f[F12_timelineSemaphore] || !f12.f[F12_storageBuffer8BitAccess] ||
        !f11.f[F11_storageBuffer16BitAccess] || !f12.f[F12_shaderInt8] || !f.f[F_shaderInt64] || !f12.f[F12_shaderFloat16]) {
        fprintf(stderr, "zn: Vulkan device %s lacks a needed feature (device addresses, timeline semaphores, 8/16-bit storage, int8/int64/fp16)\n", props.properties.deviceName);
        return false;
    }
    has_dot = v13 && f13.f[F13_shaderIntegerDotProduct] && !getenv("ZINC_VK_NO_DOT");
    has_sgctl = v13 && f13.f[F13_subgroupSizeControl];
    /* enable only what the kernels use */
    VkPhysicalDeviceFeatures2 e = { ST_FEATURES_2, NULL, {0} };
    VkPhysicalDeviceVulkan11Features e11 = { ST_VULKAN_1_1_FEATURES, NULL, {0} };
    VkPhysicalDeviceVulkan12Features e12 = { ST_VULKAN_1_2_FEATURES, &e11, {0} };
    VkPhysicalDeviceVulkan13Features e13 = { ST_VULKAN_1_3_FEATURES, &e12, {0} };
    e.pNext = v13 ? (void *)&e13 : (void *)&e12;
    e.f[F_shaderInt64] = 1, e.f[F_shaderInt16] = f.f[F_shaderInt16];
    e11.f[F11_storageBuffer16BitAccess] = 1;
    e12.f[F12_storageBuffer8BitAccess] = 1, e12.f[F12_shaderFloat16] = 1, e12.f[F12_shaderInt8] = 1;
    e12.f[F12_timelineSemaphore] = 1, e12.f[F12_bufferDeviceAddress] = 1, e12.f[F12_hostQueryReset] = f12.f[F12_hostQueryReset];
    e13.f[F13_subgroupSizeControl] = has_sgctl, e13.f[F13_computeFullSubgroups] = v13 && f13.f[F13_computeFullSubgroups];
    e13.f[F13_shaderIntegerDotProduct] = has_dot;
    const char *exts[4];
    uint32_t ne = 0;
    if ((has_budget = has_ext(pd, "VK_EXT_memory_budget"))) exts[ne++] = "VK_EXT_memory_budget";
    has_coop = has_ext(pd, "VK_KHR_cooperative_matrix");
    if ((has_hostmem = has_ext(pd, "VK_EXT_external_memory_host") && !getenv("ZINC_VK_NO_IMPORT"))) {
        exts[ne++] = "VK_EXT_external_memory_host";
        VkPhysicalDeviceExternalMemoryHostPropertiesEXT hp = { ST_EXTERNAL_MEMORY_HOST_PROPERTIES, NULL, 0 };
        VkPhysicalDeviceProperties2 p2 = { ST_PROPERTIES_2, &hp, {0} };
        vkGetPhysicalDeviceProperties2(pd, &p2);
        host_align = hp.minImportedHostPointerAlignment ? hp.minImportedHostPointerAlignment : 4096;
    }
    /* queue: a compute family, the universal one first (lowest latency) */
    uint32_t nq = 16;
    VkQueueFamilyProperties qf[16];
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qf);
    qfam = UINT32_MAX;
    for (int pass = 0; pass < 2 && qfam == UINT32_MAX; pass++)
        for (uint32_t i = 0; i < nq; i++)
            if ((qf[i].queueFlags & QUEUE_COMPUTE) && (pass || (qf[i].queueFlags & QUEUE_GRAPHICS))) {
                qfam = i;
                break;
            }
    if (qfam == UINT32_MAX) return false;
    ts_bits = qf[qfam].timestampValidBits;
    float prio = 1.f;
    VkDeviceQueueCreateInfo qi = { ST_DEVICE_QUEUE_CREATE_INFO, NULL, 0, qfam, 1, &prio };
    VkDeviceCreateInfo di = { ST_DEVICE_CREATE_INFO, &e, 0, 1, &qi, 0, NULL, ne, exts, NULL };
    if (vkCreateDevice(pd, &di, NULL, &dev) != 0) return dev = NULL, false;
#define DLOAD(r, fn, args) fn = (r(*) args)vkGetDeviceProcAddr(dev, #fn);
    DFNS(DLOAD)
    vkGetDeviceQueue(dev, qfam, 0, &queue);
    return true;
}

/* ---- buffers: sorted by device address; a pointer resolves to the buffer holding it ---- */
typedef struct { uint64_t addr, size; VkBuffer buf; VkDeviceMemory mem; void *map; } Buf;
static Buf *bufs;
static size_t nbufs, capbufs;
static uint64_t used_bytes;

static Buf *find(uint64_t p) {
    size_t lo = 0, hi = nbufs;
    while (lo < hi) {
        size_t m = (lo + hi) / 2;
        if (bufs[m].addr <= p) lo = m + 1; else hi = m;
    }
    return lo && p < bufs[lo - 1].addr + bufs[lo - 1].size ? &bufs[lo - 1] : NULL;
}

static bool make_buf(uint64_t bytes, bool host, Buf *o) {
    memset(o, 0, sizeof *o);
    bytes = (bytes + 255) & ~(uint64_t)255;
    VkBufferCreateInfo bi = { ST_BUFFER_CREATE_INFO, NULL, 0, bytes, USAGE_STORAGE | USAGE_TRANSFER_SRC | USAGE_TRANSFER_DST | USAGE_DEVICE_ADDRESS, 0, 0, NULL };
    if (vkCreateBuffer(dev, &bi, NULL, &o->buf) != 0) return false;
    VkMemoryRequirements rq;
    vkGetBufferMemoryRequirements(dev, o->buf, &rq);
    uint32_t t = host ? pick_type(rq.memoryTypeBits, MEM_HOST_VISIBLE | MEM_HOST_COHERENT, MEM_HOST_CACHED)
                      : pick_type(rq.memoryTypeBits, MEM_DEVICE_LOCAL, 0);
    VkMemoryAllocateFlagsInfo fl = { ST_MEMORY_ALLOCATE_FLAGS_INFO, NULL, ALLOC_DEVICE_ADDRESS, 0 };
    VkMemoryAllocateInfo ai = { ST_MEMORY_ALLOCATE_INFO, &fl, rq.size, t };
    if (t == UINT32_MAX || vkAllocateMemory(dev, &ai, NULL, &o->mem) != 0) {
        vkDestroyBuffer(dev, o->buf, NULL);
        return false;
    }
    vkBindBufferMemory(dev, o->buf, o->mem, 0);
    if (host && vkMapMemory(dev, o->mem, 0, rq.size, 0, &o->map) != 0) {
        vkDestroyBuffer(dev, o->buf, NULL);
        vkFreeMemory(dev, o->mem, NULL);
        return false;
    }
    VkBufferDeviceAddressInfo ad = { ST_BUFFER_DEVICE_ADDRESS_INFO, NULL, o->buf };
    o->addr = vkGetBufferDeviceAddress(dev, &ad);
    o->size = bytes;
    return true;
}

static void drop_buf(Buf *b) {
    vkDestroyBuffer(dev, b->buf, NULL);
    vkFreeMemory(dev, b->mem, NULL);
}

static void add_buf(Buf b) {
    if (nbufs == capbufs) {
        capbufs = capbufs ? 2 * capbufs : 64;
        bufs = realloc(bufs, capbufs * sizeof *bufs);
    }
    size_t i = nbufs++;
    while (i > 0 && bufs[i - 1].addr > b.addr) bufs[i] = bufs[i - 1], i--;
    bufs[i] = b;
    used_bytes += b.size;
}

static uint64_t alloc_locked(size_t bytes, bool host, void **map) {
    Buf b;
    if (!dev || !bytes || !make_buf(bytes, host, &b)) return 0;
    add_buf(b);
    if (map) *map = b.map;
    return b.addr;
}

uint64_t zinc_vk_buf_alloc(size_t bytes) {
    pthread_mutex_lock(&mu);
    uint64_t p = alloc_locked(bytes, false, NULL);
    pthread_mutex_unlock(&mu);
    return p;
}

void zinc_vk_buf_free(uint64_t p) {
    if (!p) return;
    pthread_mutex_lock(&mu);
    Buf *b = find(p);
    if (b && b->addr == p) {
        drop_buf(b);
        used_bytes -= b->size;
        size_t i = (size_t)(b - bufs);
        memmove(b, b + 1, (nbufs - i - 1) * sizeof *b);
        nbufs--;
    }
    pthread_mutex_unlock(&mu);
}

/* ---- streams ---- */
enum { NCB = 8, NWAIT = 8, FLUSH_AT = 64, STAGE_MAX = 64 << 20 };
typedef struct { VkCommandBuffer cb; uint64_t value; } Cmd;
typedef struct {
    VkCommandPool pool;
    VkSemaphore tl;
    uint64_t submitted;
    Cmd ring[NCB];
    int at, rec, n; /* ring slot recording (rec), commands in it */
    VkSemaphore wsem[NWAIT];
    uint64_t wval[NWAIT];
    int nw;
    Buf stage;
    uint64_t stage_used;
} Stream;
static Stream *def;

static Stream *st(void *s) { return s ? (Stream *)s : def; }

static VkResult sem_value(VkSemaphore s, uint64_t *v) { return vkGetSemaphoreCounterValue(dev, s, v); }

/* wait until s reaches v: spin ~2 ms, then nap; false on device loss or timeout */
static bool wait_sem(VkSemaphore s, uint64_t v) {
    double t0 = mono_s();
    for (unsigned spins = 0;; spins++) {
        uint64_t got = 0;
        if (sem_value(s, &got) != 0) return false;
        if (got >= v) return true;
        if (spins % 16) continue;
        double t = mono_s() - t0;
        if (t < 2e-3) continue;
        struct timespec nap = { 0, 20000 };
        nanosleep(&nap, NULL);
        if (t > wait_limit_s()) {
            fprintf(stderr, "zn: Vulkan wait timed out\n");
            return false;
        }
    }
}

static void barrier(VkCommandBuffer cb, uint32_t dst_stage, uint32_t dst_access) {
    VkMemoryBarrier mb = { ST_MEMORY_BARRIER, NULL, ACCESS_SHADER_WRITE | ACCESS_TRANSFER_WRITE | ACCESS_HOST_WRITE, dst_access };
    vkCmdPipelineBarrier(cb, STAGE_COMPUTE_SHADER | STAGE_TRANSFER | STAGE_HOST, dst_stage, 0, 1, &mb, 0, NULL, 0, NULL);
}

/* the stream's recording command buffer, with a barrier after everything before it */
static VkCommandBuffer cmd(Stream *s) {
    if (s->rec < 0) {
        Cmd *c = &s->ring[s->at];
        if (c->value && !wait_sem(s->tl, c->value)) return NULL;
        vkResetCommandBuffer(c->cb, 0);
        VkCommandBufferBeginInfo bi = { ST_COMMAND_BUFFER_BEGIN_INFO, NULL, CB_ONE_TIME, NULL };
        vkBeginCommandBuffer(c->cb, &bi);
        s->rec = s->at, s->at = (s->at + 1) % NCB, s->n = 0;
    }
    VkCommandBuffer cb = s->ring[s->rec].cb;
    barrier(cb, STAGE_COMPUTE_SHADER | STAGE_TRANSFER, ACCESS_SHADER_READ | ACCESS_SHADER_WRITE | ACCESS_TRANSFER_READ | ACCESS_TRANSFER_WRITE);
    s->n++;
    return cb;
}

static bool flush(Stream *s) {
    if (s->rec < 0) return true;
    VkCommandBuffer cb = s->ring[s->rec].cb;
    barrier(cb, STAGE_HOST, ACCESS_HOST_READ | ACCESS_HOST_WRITE);
    vkEndCommandBuffer(cb);
    uint64_t v = ++s->submitted;
    uint32_t stages[NWAIT];
    for (int i = 0; i < s->nw; i++) stages[i] = STAGE_ALL;
    VkTimelineSemaphoreSubmitInfo ti = { ST_TIMELINE_SEMAPHORE_SUBMIT_INFO, NULL, (uint32_t)s->nw, s->wval, 1, &v };
    VkSubmitInfo si = { ST_SUBMIT_INFO, &ti, (uint32_t)s->nw, s->wsem, stages, 1, &cb, 1, &s->tl };
    VkResult r = vkQueueSubmit(queue, 1, &si, (uint64_t)0);
    s->rec = -1, s->nw = 0;
    if (r != 0) { /* nothing will signal v: no wait may hang on it */
        fprintf(stderr, "zn: Vulkan submit failed (%d)%s\n", r, r == -4 ? ": the device is lost (a kernel fault or hang)" : "");
        s->submitted--;
        return false;
    }
    s->ring[(s->at + NCB - 1) % NCB].value = v;
    return true;
}

/* submit at FLUSH_AT commands, or early when the GPU has run dry (so it starts) */
static void after(Stream *s) {
    uint64_t done = 0;
    if (s->n >= FLUSH_AT || (s->n >= eager && sem_value(s->tl, &done) == 0 && done >= s->submitted)) flush(s);
}

/* submit and wait; mu is held on entry and exit, released while waiting */
static bool sync_locked(Stream *s) {
    if (!flush(s)) return false;
    uint64_t v = s->submitted;
    pthread_mutex_unlock(&mu);
    bool ok = wait_sem(s->tl, v);
    pthread_mutex_lock(&mu);
    if (ok && s->submitted == v && s->rec < 0) s->stage_used = 0;
    return ok;
}

void *zinc_vk_stream_create(void) {
    if (!dev) return NULL;
    Stream *s = calloc(1, sizeof *s);
    s->rec = -1;
    VkCommandPoolCreateInfo pi = { ST_COMMAND_POOL_CREATE_INFO, NULL, POOL_RESET_COMMAND_BUFFER, qfam };
    VkSemaphoreTypeCreateInfo ty = { ST_SEMAPHORE_TYPE_CREATE_INFO, NULL, SEMAPHORE_TIMELINE, 0 };
    VkSemaphoreCreateInfo si = { ST_SEMAPHORE_CREATE_INFO, &ty, 0 };
    VkCommandBuffer cbs[NCB];
    VkCommandBufferAllocateInfo ai = { ST_COMMAND_BUFFER_ALLOCATE_INFO, NULL, 0, 0, NCB };
    if (vkCreateCommandPool(dev, &pi, NULL, &s->pool) != 0 || vkCreateSemaphore(dev, &si, NULL, &s->tl) != 0) return free(s), NULL;
    ai.commandPool = s->pool;
    if (vkAllocateCommandBuffers(dev, &ai, cbs) != 0) return free(s), NULL;
    for (int i = 0; i < NCB; i++) s->ring[i].cb = cbs[i];
    return s;
}

bool zinc_vk_stream_sync(void *sp) {
    if (!dev) return false;
    pthread_mutex_lock(&mu);
    bool ok = sync_locked(st(sp));
    pthread_mutex_unlock(&mu);
    return ok;
}

/* the pool, semaphore and buffers stay (a few KB): streams are made rarely */
void zinc_vk_stream_destroy(void *sp) {
    if (sp && sp != def) zinc_vk_stream_sync(sp);
}

/* ---- device ---- */
bool zinc_vk_init(int ordinal) {
    pthread_mutex_lock(&mu);
    bool ok = dev && ordinal == cur;
    if (!dev && open_instance() && ordinal >= 0 && ordinal < npd) {
        pd = pds[ordinal];
        dev_props(pd, &props);
        VkPhysicalDeviceSubgroupSizeControlProperties sc = { ST_SUBGROUP_SIZE_CONTROL_PROPERTIES, NULL, 0, 0, 0, 0 };
        VkPhysicalDeviceSubgroupProperties sp = { ST_SUBGROUP_PROPERTIES, &sc, 0, 0, 0, 0 };
        VkPhysicalDeviceDriverProperties dp = { ST_DRIVER_PROPERTIES, &sp, 0, {0}, {0}, {0} };
        props.pNext = &dp;
        vkGetPhysicalDeviceProperties2(pd, &props);
        props.pNext = NULL;
        snprintf(driver, sizeof driver, "%s %s", dp.driverName, dp.driverInfo);
        sg_size = sp.subgroupSize, sg_min = sc.minSubgroupSize ? sc.minSubgroupSize : sg_size, sg_max = sc.maxSubgroupSize ? sc.maxSubgroupSize : sg_size;
        memp.sType = ST_MEMORY_PROPERTIES_2;
        vkGetPhysicalDeviceMemoryProperties2(pd, &memp);
        if (make_device()) {
            sg32 = has_sgctl && sg_min <= 32 && sg_max >= 32 && (sc.requiredSubgroupSizeStages & SHADER_STAGE_COMPUTE);
            if (!sg32 && sg_size < 32) {
                fprintf(stderr, "zn: Vulkan device %s: subgroups of %u, the kernels need 32 or more\n", props.properties.deviceName, sg_size);
            } else {
                cur = ordinal;
                if (getenv("ZINC_VK_EAGER")) eager = atoi(getenv("ZINC_VK_EAGER"));
                if (eager <= 0) eager = 1 << 30;
                def = zinc_vk_stream_create();
                ok = def != NULL;
            }
        }
    }
    pthread_mutex_unlock(&mu);
    return ok;
}

bool zinc_vk_set_device(int ordinal) { return dev && ordinal == cur; }
void zinc_vk_shutdown(void) {} /* the device lives as long as the process */

typedef struct {
    char name[128];
    uint64_t vram_total, vram_free;
    int cc_major, cc_minor, sm_count, warp_size;
    bool has_int8_dot, has_fp16_mma;
} DevInfo;

bool zinc_vk_mem_info(uint64_t *free_, uint64_t *total) {
    if (!dev) return false;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT b = { ST_MEMORY_BUDGET_PROPERTIES, NULL, {0}, {0} };
    VkPhysicalDeviceMemoryProperties2 m = { ST_MEMORY_PROPERTIES_2, has_budget ? &b : NULL, {0} };
    vkGetPhysicalDeviceMemoryProperties2(pd, &m);
    uint64_t t = 0, f = 0;
    for (uint32_t i = 0; i < m.memoryProperties.memoryHeapCount; i++) {
        if (!(m.memoryProperties.memoryHeaps[i].flags & HEAP_DEVICE_LOCAL)) continue;
        uint64_t sz = m.memoryProperties.memoryHeaps[i].size;
        if (sz <= t) continue; /* the largest device-local heap (not a small BAR window) */
        t = sz;
        f = has_budget ? (b.heapBudget[i] > b.heapUsage[i] ? b.heapBudget[i] - b.heapUsage[i] : 0) : (sz > used_bytes ? sz - used_bytes : 0);
    }
    *total = t, *free_ = f;
    return true;
}

bool zinc_vk_dev_info(DevInfo *o) {
    if (!dev) return false;
    memset(o, 0, sizeof *o);
    snprintf(o->name, sizeof o->name, "%s", props.properties.deviceName);
    zinc_vk_mem_info(&o->vram_free, &o->vram_total);
    o->cc_major = (int)(props.properties.apiVersion >> 22), o->cc_minor = (int)(props.properties.apiVersion >> 12 & 0x3ff);
    o->warp_size = (int)(sg32 ? 32 : sg_size), o->has_int8_dot = has_dot, o->has_fp16_mma = has_coop;
    return true;
}

/* one line for zn doctor */
void zinc_vk_describe(char *out, size_t n) {
    if (!dev) {
        snprintf(out, n, "no Vulkan device");
        return;
    }
    const VkPhysicalDeviceLimits *l = &props.properties.limits;
    snprintf(out, n, "%s, Vulkan %u.%u, driver %s; subgroups %u-%u%s, int8 dot %s, cooperative matrix %s, shared %u KB, push %u B",
             props.properties.deviceName, props.properties.apiVersion >> 22, props.properties.apiVersion >> 12 & 0x3ff, driver,
             sg_min, sg_max, sg32 ? " (32 required)" : "", has_dot ? "yes" : "no", has_coop ? "yes" : "no",
             l->maxComputeSharedMemorySize >> 10, l->maxPushConstantsSize);
}

/* ---- host memory imported in place (VK_EXT_external_memory_host): uploads from it skip
 * the staging copy. Pieces of at most 1 GiB, a buffer each; tag: the registered pointer ---- */
typedef struct { uintptr_t base; size_t len; VkBuffer buf; VkDeviceMemory mem; uintptr_t tag; } Host;
static Host *hosts;
static size_t nhosts, caphosts;

static void drop_hosts(uintptr_t tag) {
    size_t j = 0;
    for (size_t i = 0; i < nhosts; i++) {
        if (hosts[i].tag == tag) {
            vkDestroyBuffer(dev, hosts[i].buf, NULL);
            vkFreeMemory(dev, hosts[i].mem, NULL);
        } else hosts[j++] = hosts[i];
    }
    nhosts = j;
}

static bool import_piece(uintptr_t at, size_t len, uintptr_t tag) {
    VkMemoryHostPointerPropertiesEXT hp = { ST_MEMORY_HOST_POINTER_PROPERTIES, NULL, 0 };
    if (vkGetMemoryHostPointerPropertiesEXT(dev, HOST_ALLOCATION_HANDLE, (void *)at, &hp) != 0 || !hp.memoryTypeBits) return false;
    VkExternalMemoryBufferCreateInfo eb = { ST_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, NULL, HOST_ALLOCATION_HANDLE };
    VkBufferCreateInfo bi = { ST_BUFFER_CREATE_INFO, &eb, 0, len, USAGE_TRANSFER_SRC | USAGE_TRANSFER_DST, 0, 0, NULL };
    Host h = { at, len, 0, 0, tag };
    if (vkCreateBuffer(dev, &bi, NULL, &h.buf) != 0) return false;
    VkMemoryRequirements rq;
    vkGetBufferMemoryRequirements(dev, h.buf, &rq);
    uint32_t t = pick_type(rq.memoryTypeBits & hp.memoryTypeBits, MEM_HOST_VISIBLE, 0);
    VkImportMemoryHostPointerInfoEXT im = { ST_IMPORT_MEMORY_HOST_POINTER_INFO, NULL, HOST_ALLOCATION_HANDLE, (void *)at };
    VkMemoryAllocateInfo ai = { ST_MEMORY_ALLOCATE_INFO, &im, len, t };
    if (t == UINT32_MAX || vkAllocateMemory(dev, &ai, NULL, &h.mem) != 0) {
        vkDestroyBuffer(dev, h.buf, NULL);
        return false;
    }
    vkBindBufferMemory(dev, h.buf, h.mem, 0);
    if (nhosts == caphosts) caphosts = caphosts ? 2 * caphosts : 16, hosts = realloc(hosts, caphosts * sizeof *hosts);
    hosts[nhosts++] = h;
    return true;
}

bool zinc_vk_host_register(void *ptr, size_t bytes) {
    if (!dev || !has_hostmem || !bytes) return false;
    const size_t piece = (size_t)1 << 30;
    uintptr_t lo = (uintptr_t)ptr & ~(host_align - 1), hi = ((uintptr_t)ptr + bytes + host_align - 1) & ~(host_align - 1);
    bool ok = true;
    pthread_mutex_lock(&mu);
    for (uintptr_t at = lo; at < hi && ok; at += piece) ok = import_piece(at, hi - at < piece ? hi - at : piece, (uintptr_t)ptr);
    if (!ok) drop_hosts((uintptr_t)ptr);
    pthread_mutex_unlock(&mu);
    return ok;
}

void zinc_vk_host_unregister(void *ptr) {
    pthread_mutex_lock(&mu);
    drop_hosts((uintptr_t)ptr);
    pthread_mutex_unlock(&mu);
}

static const Host *host_at(uintptr_t p) {
    for (size_t i = 0; i < nhosts; i++)
        if (p >= hosts[i].base && p < hosts[i].base + hosts[i].len) return &hosts[i];
    return NULL;
}

/* [src, src + n) all imported: copy commands straight from it */
static bool upload_direct(Stream *s, uint64_t dst, const void *src, size_t n) {
    for (uintptr_t p = (uintptr_t)src, e = p + n; p < e;) {
        const Host *h = host_at(p);
        if (!h) return false;
        p = h->base + h->len;
    }
    Buf *d = find(dst);
    if (!d || dst + n > d->addr + d->size) return false;
    for (uintptr_t p = (uintptr_t)src, e = p + n; p < e;) {
        const Host *h = host_at(p);
        uint64_t k = (e < h->base + h->len ? e : h->base + h->len) - p;
        VkBufferCopy r = { p - h->base, dst + (p - (uintptr_t)src) - d->addr, k };
        VkCommandBuffer cb = cmd(s);
        if (!cb) return false;
        vkCmdCopyBuffer(cb, h->buf, d->buf, 1, &r);
        after(s);
        p += k;
    }
    return true;
}

/* ---- transfers: through the stream's host-visible staging buffer ---- */
static bool stage_room(Stream *s, uint64_t want) {
    uint64_t cap = s->stage.size;
    if (cap - s->stage_used >= want && cap) return true;
    if (s->stage_used && !sync_locked(s)) return false;
    if (cap >= want || cap >= STAGE_MAX) return true;
    if (cap) {
        Buf *b = find(s->stage.addr);
        used_bytes -= b->size;
        drop_buf(b);
        memmove(b, b + 1, (nbufs - (size_t)(b - bufs) - 1) * sizeof *b);
        nbufs--;
    }
    uint64_t sz = want < (4 << 20) ? (4 << 20) : want > STAGE_MAX ? STAGE_MAX : want;
    if (!make_buf(sz, true, &s->stage)) return memset(&s->stage, 0, sizeof s->stage), false;
    add_buf(s->stage);
    s->stage_used = 0;
    return true;
}

static bool copy_cmd(Stream *s, uint64_t dst, uint64_t src, uint64_t n) {
    Buf *d = find(dst), *a = find(src);
    if (!d || !a || dst + n > d->addr + d->size || src + n > a->addr + a->size) {
        fprintf(stderr, "zn: Vulkan copy: an address is not in a GPU buffer\n");
        return false;
    }
    VkBufferCopy r = { src - a->addr, dst - d->addr, n };
    VkCommandBuffer cb = cmd(s);
    if (!cb) return false;
    vkCmdCopyBuffer(cb, a->buf, d->buf, 1, &r);
    after(s);
    return true;
}

bool zinc_vk_buf_upload(uint64_t dst, const void *src, size_t n, void *sp) {
    if (!dev) return false;
    pthread_mutex_lock(&mu);
    Stream *s = st(sp);
    bool ok = true;
    if (nhosts && upload_direct(s, dst, src, n)) n = 0;
    for (size_t at = 0; at < n && ok;) {
        uint64_t left = n - at, want = left < STAGE_MAX ? left : STAGE_MAX;
        if (!(ok = stage_room(s, want))) break;
        uint64_t room = s->stage.size - s->stage_used, k = left < room ? left : room;
        memcpy((char *)s->stage.map + s->stage_used, (const char *)src + at, k);
        ok = copy_cmd(s, dst + at, s->stage.addr + s->stage_used, k);
        s->stage_used += (k + 255) & ~(uint64_t)255;
        at += k;
    }
    pthread_mutex_unlock(&mu);
    return ok;
}

bool zinc_vk_buf_download(void *dst, uint64_t src, size_t n, void *sp) {
    if (!dev) return false;
    pthread_mutex_lock(&mu);
    Stream *s = st(sp);
    bool ok = true;
    for (size_t at = 0; at < n && ok;) {
        uint64_t left = n - at, want = left < STAGE_MAX ? left : STAGE_MAX;
        if (!(ok = stage_room(s, want))) break;
        uint64_t room = s->stage.size - s->stage_used, k = left < room ? left : room, off = s->stage_used;
        s->stage_used += (k + 255) & ~(uint64_t)255; /* (no upload lands there while we wait) */
        ok = copy_cmd(s, s->stage.addr + off, src + at, k) && sync_locked(s);
        if (ok) memcpy((char *)dst + at, (const char *)s->stage.map + off, k);
        at += k;
    }
    pthread_mutex_unlock(&mu);
    return ok;
}

bool zinc_vk_buf_copy(uint64_t dst, uint64_t src, size_t n, void *sp) {
    if (!dev) return false;
    pthread_mutex_lock(&mu);
    bool ok = n == 0 || copy_cmd(st(sp), dst, src, n);
    pthread_mutex_unlock(&mu);
    return ok;
}

/* ---- mapped host memory: kernels read and write it through its device address ---- */
typedef struct { void *host_ptr; uint64_t dev_ptr; size_t bytes; } Ring;
bool zinc_vk_host_ring_alloc(size_t bytes, Ring *r) {
    pthread_mutex_lock(&mu);
    void *map = NULL;
    uint64_t p = alloc_locked(bytes, true, &map);
    pthread_mutex_unlock(&mu);
    if (!p) return false;
    memset(map, 0, bytes);
    r->host_ptr = map, r->dev_ptr = p, r->bytes = bytes;
    return true;
}
void zinc_vk_host_ring_free(Ring *r) {
    zinc_vk_buf_free(r->dev_ptr);
    memset(r, 0, sizeof *r);
}

/* spin on a flag a kernel sets in mapped memory; the stream's progress catches errors */
bool zinc_vk_wait_flag(const volatile uint32_t *f, void *sp) {
    if (!dev) return false;
    pthread_mutex_lock(&mu);
    Stream *s = st(sp);
    bool ok = flush(s);
    uint64_t v = s->submitted;
    pthread_mutex_unlock(&mu);
    double t0 = mono_s();
    for (unsigned spins = 0; ok; spins++) {
        if (*f) return true;
        if (spins % 64) continue;
        uint64_t got = 0;
        if (sem_value(s->tl, &got) != 0) return false;
        if (got >= v) {
            for (int i = 0; i < 1000 && !*f; i++) {}
            return *f != 0;
        }
        double t = mono_s() - t0;
        if (t > 2e-3) {
            struct timespec nap = { 0, 20000 };
            nanosleep(&nap, NULL);
        }
        if (t > wait_limit_s()) return false;
    }
    return false;
}

/* ---- events: a point on a stream's timeline; timed ones also write a timestamp ---- */
typedef struct { VkSemaphore sem; uint64_t value; VkQueryPool qp; bool timed; } Event;

static void *event_new(bool timed) {
    if (!dev) return NULL;
    Event *e = calloc(1, sizeof *e);
    if (timed && ts_bits) {
        VkQueryPoolCreateInfo qi = { ST_QUERY_POOL_CREATE_INFO, NULL, 0, QUERY_TIMESTAMP, 1, 0 };
        e->timed = vkCreateQueryPool(dev, &qi, NULL, &e->qp) == 0;
    }
    return e;
}
void *zinc_vk_event_create(void) { return event_new(false); }
void *zinc_vk_event_create_timed(void) { return event_new(true); }
void zinc_vk_event_destroy(void *ep) {
    Event *e = ep;
    if (!e) return;
    if (e->timed) vkDestroyQueryPool(dev, e->qp, NULL);
    free(e);
}

bool zinc_vk_event_record(void *ep, void *sp) {
    Event *e = ep;
    if (!dev || !e) return false;
    pthread_mutex_lock(&mu);
    Stream *s = st(sp);
    bool ok = true;
    if (e->timed) {
        VkCommandBuffer cb = cmd(s);
        if ((ok = cb != NULL)) {
            vkCmdResetQueryPool(cb, e->qp, 0, 1);
            vkCmdWriteTimestamp(cb, STAGE_BOTTOM, e->qp, 0);
        }
    }
    if (s->rec >= 0) ok = ok && flush(s);
    e->sem = s->tl, e->value = s->submitted;
    pthread_mutex_unlock(&mu);
    return ok;
}

bool zinc_vk_event_sync(void *ep) {
    Event *e = ep;
    return e && (!e->sem || wait_sem(e->sem, e->value));
}

/* later work on s waits for e on the GPU (its next submission) */
bool zinc_vk_stream_wait_event(void *sp, void *ep) {
    Event *e = ep;
    if (!dev || !e) return false;
    if (!e->sem) return true;
    pthread_mutex_lock(&mu);
    Stream *s = st(sp);
    bool ok = true;
    if (e->sem != s->tl) {
        flush(s); /* what is recorded so far does not wait */
        int i = 0;
        while (i < s->nw && s->wsem[i] != e->sem) i++;
        if (i == NWAIT) ok = sync_locked(s), i = s->nw;
        if (i == s->nw) s->wsem[s->nw++] = e->sem, s->wval[i] = 0;
        if (s->wval[i] < e->value) s->wval[i] = e->value;
    }
    pthread_mutex_unlock(&mu);
    return ok;
}

bool zinc_vk_event_elapsed(void *a, void *b, float *ms) {
    Event *x = a, *y = b;
    if (!x || !y || !x->timed || !y->timed || !zinc_vk_event_sync(x) || !zinc_vk_event_sync(y)) return false;
    uint64_t t0, t1;
    if (vkGetQueryPoolResults(dev, x->qp, 0, 1, sizeof t0, &t0, sizeof t0, QUERY_RESULT_64 | QUERY_RESULT_WAIT) != 0) return false;
    if (vkGetQueryPoolResults(dev, y->qp, 0, 1, sizeof t1, &t1, sizeof t1, QUERY_RESULT_64 | QUERY_RESULT_WAIT) != 0) return false;
    *ms = (float)((double)(int64_t)(t1 - t0) * props.properties.limits.timestampPeriod * 1e-6);
    return true;
}

/* ---- kernels: SPIR-V per kernel; parameters are the push-constant block's members ---- */
typedef struct { const char *name; const uint8_t *spv; size_t len; } Entry;
typedef struct { const Entry *e; size_t n; } Module;
enum { MAXP = 24, MAXPIPE = 16 };
typedef struct { uint32_t key[4]; VkPipeline p; } Pipe;
typedef struct {
    VkShaderModule sm;
    VkPipelineLayout layout;
    int n;
    uint32_t off[MAXP], push;
    uint8_t size[MAXP];
    Pipe pipes[MAXPIPE];
    int npipes;
    char name[64];
} Func;

void *zinc_vk_load(const Entry *e, size_t n) {
    if (!dev) return NULL;
    Module *m = malloc(sizeof *m);
    m->e = e, m->n = n;
    return m;
}
void zinc_vk_unload_module(void *m) { free(m); }

/* the push-constant struct: each member's offset and byte size (pointers are 8) */
static bool reflect(const uint32_t *w, size_t nw, Func *f) {
    enum { MAXID = 1 << 16 };
    if (nw < 5 || w[0] != 0x07230203 || w[3] > MAXID) return false;
    uint32_t bound = w[3];
    uint8_t *sz = calloc(bound, 1);
    uint32_t *ptr_to = calloc(bound, 4), pc_struct = 0, *offs = calloc(MAXP, 4);
    bool *is_struct = calloc(bound, 1);
    uint32_t members[MAXP] = { 0 }, nm = 0, pc_ptr = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) break;
        const uint32_t *a = w + i + 1;
        if (op == 21 || op == 22) sz[a[0]] = (uint8_t)(a[1] / 8);               /* OpTypeInt/Float */
        else if (op == 32) sz[a[0]] = 8, ptr_to[a[0]] = a[2] | (a[1] == 9 ? 0x80000000u : 0); /* OpTypePointer */
        else if (op == 30) is_struct[a[0]] = true;                                /* OpTypeStruct */
        else if (op == 59 && a[2] == 9) pc_ptr = a[0];                            /* OpVariable PushConstant */
        i += len;
    }
    if (pc_ptr) pc_struct = ptr_to[pc_ptr] & 0x7fffffff;
    for (size_t i = 5; i < nw && pc_struct;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        const uint32_t *a = w + i + 1;
        if (op == 30 && a[0] == pc_struct) {
            nm = len - 2;
            for (uint32_t k = 0; k < nm && k < MAXP; k++) members[k] = a[1 + k];
        }
        if (op == 72 && a[0] == pc_struct && a[2] == 35 && a[1] < MAXP) offs[a[1]] = a[3]; /* OpMemberDecorate Offset */
        i += len;
    }
    bool ok = nm <= MAXP;
    f->n = (int)(nm < MAXP ? nm : MAXP), f->push = 0;
    for (int k = 0; k < f->n; k++) {
        f->size[k] = sz[members[k]], f->off[k] = offs[k];
        ok = ok && (f->size[k] == 4 || f->size[k] == 8) && !is_struct[members[k]];
        if (offs[k] + f->size[k] > f->push) f->push = offs[k] + f->size[k];
    }
    free(sz), free(ptr_to), free(offs), free(is_struct);
    return ok;
}

static const Entry *lookup(const Module *m, const char *name) {
    char dot[80];
    snprintf(dot, sizeof dot, "%s.dot", name);
    for (int pass = has_dot ? 0 : 1; pass < 2; pass++)
        for (size_t i = 0; i < m->n; i++)
            if (!strcmp(m->e[i].name, pass ? name : dot)) return &m->e[i];
    return NULL;
}

void *zinc_vk_get_func(void *mp, const char *name) {
    Module *m = mp;
    const Entry *e = m ? lookup(m, name) : NULL;
    if (!e) return NULL;
    uint32_t *w = malloc(e->len + 4);
    memcpy(w, e->spv, e->len);
    Func *f = calloc(1, sizeof *f);
    snprintf(f->name, sizeof f->name, "%s", name);
    bool ok = reflect(w, e->len / 4, f) && f->push <= props.properties.limits.maxPushConstantsSize;
    if (!ok) fprintf(stderr, "zn: Vulkan kernel %s: parameters unreadable or over %u bytes\n", name, props.properties.limits.maxPushConstantsSize);
    VkShaderModuleCreateInfo si = { ST_SHADER_MODULE_CREATE_INFO, NULL, 0, e->len, w };
    VkPushConstantRange pr = { SHADER_STAGE_COMPUTE, 0, (f->push + 3) & ~3u };
    VkPipelineLayoutCreateInfo li = { ST_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 0, NULL, pr.size ? 1u : 0u, &pr };
    pthread_mutex_lock(&mu);
    ok = ok && vkCreateShaderModule(dev, &si, NULL, &f->sm) == 0 && vkCreatePipelineLayout(dev, &li, NULL, &f->layout) == 0;
    pthread_mutex_unlock(&mu);
    free(w);
    if (!ok) return free(f), NULL;
    return f;
}

int zinc_vk_param_sizes(void *fp, unsigned char *sizes) {
    Func *f = fp;
    if (!f) return -1;
    memcpy(sizes, f->size, (size_t)f->n);
    return f->n;
}

/* the pipeline for a block shape and shared size (specialization constants 0-3) */
static VkPipeline pipeline(Func *f, uint32_t bx, uint32_t by, uint32_t bz, uint32_t smem) {
    uint32_t key[4] = { bx, by, bz, smem / 4 > 0 ? (smem + 3) / 4 : 1 };
    for (int i = 0; i < f->npipes; i++)
        if (!memcmp(f->pipes[i].key, key, sizeof key)) return f->pipes[i].p;
    VkSpecializationMapEntry me[4];
    for (uint32_t i = 0; i < 4; i++) me[i] = (VkSpecializationMapEntry){ i, 4 * i, 4 };
    VkSpecializationInfo spi = { 4, me, sizeof key, key };
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rs = { ST_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, NULL, 32 };
    VkComputePipelineCreateInfo ci = { ST_COMPUTE_PIPELINE_CREATE_INFO, NULL, 0,
                                       { ST_PIPELINE_SHADER_STAGE_CREATE_INFO, sg32 ? &rs : NULL, 0, SHADER_STAGE_COMPUTE, f->sm, "main", &spi },
                                       f->layout, 0, -1 };
    VkPipeline p = 0;
    if (vkCreateComputePipelines(dev, (uint64_t)0, 1, &ci, NULL, &p) != 0) {
        fprintf(stderr, "zn: Vulkan kernel %s did not build for block %ux%ux%u\n", f->name, bx, by, bz);
        return 0;
    }
    if (f->npipes == MAXPIPE) f->npipes = 0; /* (a leak, not a crash, past 16 shapes) */
    memcpy(f->pipes[f->npipes].key, key, sizeof key);
    f->pipes[f->npipes++].p = p;
    return p;
}

bool zinc_vk_launch(void *fp, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned smem, void *sp, void **params) {
    Func *f = fp;
    if (!dev || !f) return false;
    if (!gx || !gy || !gz) return true;
    const VkPhysicalDeviceLimits *l = &props.properties.limits;
    if (bx * by * bz > l->maxComputeWorkGroupInvocations || smem > l->maxComputeSharedMemorySize || gy > l->maxComputeWorkGroupCount[1] ||
        gz > l->maxComputeWorkGroupCount[2] || gx > l->maxComputeWorkGroupCount[0]) {
        fprintf(stderr, "zn: Vulkan launch of %s over the device's limits\n", f->name);
        return false;
    }
    uint8_t push[256];
    for (int i = 0; i < f->n; i++) memcpy(push + f->off[i], params[i], f->size[i]);
    pthread_mutex_lock(&mu);
    Stream *s = st(sp);
    VkPipeline p = pipeline(f, bx, by, bz, smem);
    VkCommandBuffer cb = p ? cmd(s) : NULL;
    if (cb) {
        vkCmdBindPipeline(cb, BIND_COMPUTE, p);
        if (f->push) vkCmdPushConstants(cb, f->layout, SHADER_STAGE_COMPUTE, 0, (f->push + 3) & ~3u, push);
        vkCmdDispatch(cb, gx, gy, gz);
        after(s);
    }
    pthread_mutex_unlock(&mu);
    return cb != NULL;
}
#endif
