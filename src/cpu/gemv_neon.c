/* aarch64 expert kernels, base NEON (SDOT emulated), and the CPU feature probe. */
#if defined(__aarch64__)
#include <arm_neon.h>

/* SDOT for |products| < 2^14: widen, add pairs, add pairs again */
static inline int32x4_t dot4(int32x4_t acc, int8x16_t a, int8x16_t b) {
    int16x8_t p = vpaddq_s16(vmull_s8(vget_low_s8(a), vget_low_s8(b)), vmull_high_s8(a, b));
    return vpadalq_s16(acc, p);
}
#define SFX neon
#define DOT dot4
#define MMLA 0
#include "neon_body.h"

#if defined(__APPLE__)
#include <sys/sysctl.h>
static unsigned flag(const char *name) {
    int v = 0;
    size_t n = sizeof v;
    return sysctlbyname(name, &v, &n, 0, 0) == 0 && v;
}
#else
#include <sys/auxv.h>
#endif

/* bit 0: dotprod, bit 1: i8mm */
unsigned zinc_arm_features(void) {
#if defined(__APPLE__)
    return flag("hw.optional.arm.FEAT_DotProd") | flag("hw.optional.arm.FEAT_I8MM") << 1;
#else
    unsigned long h = getauxval(AT_HWCAP), h2 = getauxval(AT_HWCAP2);
    return (unsigned)(((h >> 20) & 1) | ((h2 >> 13) & 1) << 1); /* HWCAP_ASIMDDP, HWCAP2_I8MM */
#endif
}
#endif
