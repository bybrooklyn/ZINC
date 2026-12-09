/* vulkan_hal.c's OS calls: the loader (libvulkan.so.1, vulkan-1.dll), a mutex, a monotonic
 * clock and a short nap, on POSIX and Windows. */
#ifndef ZINC_VULKAN_OS_H
#define ZINC_VULKAN_OS_H
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L /* (before any system header) */
#endif
#include <ctype.h>
#include <stdbool.h>
#include <stddef.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
typedef SRWLOCK Mutex;
#define MUTEX_INIT SRWLOCK_INIT
static void lock(Mutex *m) { AcquireSRWLockExclusive(m); }
static void unlock(Mutex *m) { ReleaseSRWLockExclusive(m); }
static void *lib_open(void) { return (void *)LoadLibraryA("vulkan-1.dll"); }
static void *lib_sym(void *lib, const char *name) { return (void *)GetProcAddress((HMODULE)lib, name); }
static void nap(void) { SwitchToThread(); }
static double mono_s(void) {
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}
#else
#include <dlfcn.h>
#include <pthread.h>
#include <time.h>
typedef pthread_mutex_t Mutex;
#define MUTEX_INIT PTHREAD_MUTEX_INITIALIZER
static void lock(Mutex *m) { pthread_mutex_lock(m); }
static void unlock(Mutex *m) { pthread_mutex_unlock(m); }
static void *lib_open(void) {
    void *lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    return lib ? lib : dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
}
static void *lib_sym(void *lib, const char *name) { return dlsym(lib, name); }
static void nap(void) {
    struct timespec t = { 0, 20000 };
    nanosleep(&t, NULL);
}
static double mono_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}
#endif

/* whether s contains sub, ignoring case */
static bool has_name(const char *s, const char *sub) {
    for (; *s; s++) {
        size_t i = 0;
        while (sub[i] && tolower((unsigned char)s[i]) == tolower((unsigned char)sub[i])) i++;
        if (!sub[i]) return true;
    }
    return !*sub;
}
#endif
