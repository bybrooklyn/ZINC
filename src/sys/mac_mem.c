/* macOS memory signals (no /proc): sysctl and host_statistics64. Elsewhere: returns false. */
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    uint64_t total, avail, swap_total, swap_used;
    uint64_t swapins, swapouts, pageins; /* pages, since boot */
    uint64_t page_size;
    int pressure; /* kern.memorystatus_vm_pressure_level: 1 normal, 2 warn, 4 critical */
} ZincMacMem;

#if defined(__APPLE__)
#include <mach/mach.h>
#include <sys/sysctl.h>

bool zinc_mac_mem(ZincMacMem *o) {
    memset(o, 0, sizeof *o);
    size_t n = sizeof o->total;
    if (sysctlbyname("hw.memsize", &o->total, &n, 0, 0) != 0) return false;
    vm_size_t ps = 0;
    mach_port_t h = mach_host_self();
    host_page_size(h, &ps);
    vm_statistics64_data_t v;
    mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
    if (host_statistics64(h, HOST_VM_INFO64, (host_info64_t)&v, &cnt) != KERN_SUCCESS) return false;
    o->page_size = ps;
    /* what the kernel can hand out without swapping: free, clean inactive, purgeable */
    o->avail = ((uint64_t)v.free_count + v.inactive_count + v.purgeable_count + v.speculative_count) * ps;
    o->swapins = v.swapins;
    o->swapouts = v.swapouts;
    o->pageins = v.pageins;
    struct xsw_usage sw;
    n = sizeof sw;
    if (sysctlbyname("vm.swapusage", &sw, &n, 0, 0) == 0) o->swap_total = sw.xsu_total, o->swap_used = sw.xsu_used;
    n = sizeof o->pressure;
    if (sysctlbyname("kern.memorystatus_vm_pressure_level", &o->pressure, &n, 0, 0) != 0) o->pressure = 0;
    return true;
}

/* a sysctl string (machdep.cpu.brand_string, ...) or an int as text */
bool zinc_sysctl_str(const char *name, char *out, size_t cap) {
    size_t n = cap;
    if (sysctlbyname(name, out, &n, 0, 0) != 0 || n == 0) return false;
    out[n < cap ? n : cap - 1] = 0;
    return true;
}
long long zinc_sysctl_int(const char *name) {
    long long v = 0;
    size_t n = sizeof v;
    if (sysctlbyname(name, &v, &n, 0, 0) != 0) return -1;
    if (n == 4) {
        int i;
        memcpy(&i, &v, 4);
        return i;
    }
    return v;
}
#else
bool zinc_mac_mem(ZincMacMem *o) { memset(o, 0, sizeof *o); return false; }
bool zinc_sysctl_str(const char *name, char *out, size_t cap) { (void)name, (void)out, (void)cap; return false; }
long long zinc_sysctl_int(const char *name) { (void)name; return -1; }
#endif
