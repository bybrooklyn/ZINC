/* aarch64 expert kernels with SDOT (FEAT_DotProd); called only where the CPU has it. */
#if defined(__aarch64__)
#pragma clang attribute push(__attribute__((target("dotprod"))), apply_to = function)
#define SFX dot
#define DOT vdotq_s32
#define MMLA 0
#include "neon_body.h"
#pragma clang attribute pop
#endif
