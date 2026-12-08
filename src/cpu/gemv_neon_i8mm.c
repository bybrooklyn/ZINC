/* aarch64 expert kernels with SDOT and SMMLA (FEAT_I8MM): batched tokens two at a time. */
#if defined(__aarch64__)
#pragma clang attribute push(__attribute__((target("dotprod,i8mm"))), apply_to = function)
#define SFX i8mm
#define DOT vdotq_s32
#define MMLA 1
#include "neon_body.h"
#pragma clang attribute pop
#endif
