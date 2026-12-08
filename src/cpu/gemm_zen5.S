// Zen 5 batched Q4, BP3, BP2 (AVX-512 VNNI + GFNI + VBMI), y bit for bit as the C gemv/gemm.
// ABI: rdi=mat, rsi=nt, rdx=aq[], rcx=sum[], r8=scale[], r9=y[]. Zero points or > 32
// groups: the C. Lanes are two row tiles at one step (A rows, B rows), so a token's
// activation dword is a broadcast operand. Q4: even bytes meet low nibbles, odd bytes high;
// BP3, BP2: decoded codes 0-3 meet dword 0 of the step, 4-7 dword 1.
// Per token and group the prologue writes REC bytes: 128 activations (Q4: 16 even dwords,
// 16 odd), as0 as1 s0 s1.

    .set REC, 144
    .set CH, 32                     // ACT holds CH tokens of 32 groups
    .set ACT, CH * 32 * REC
    .set F, ACT                     // frame after the activations
    .set MAT, F
    .set AQ, F+8
    .set SUM, F+16
    .set SCL, F+24
    .set YS, F+32
    .set NT, F+40
    .set T0, F+48
    .set NC, F+56
    .set RT, F+64
    .set TB, F+72
    .set OSP, F+80
    .set RS, F+88                   // ng * REC
    .set CHN, F+96                  // tokens a chunk: as many as ACT holds, 64 at most
    .set WB, F+128                  // a tile pair's codes: 32 groups x 2 KB

    .section .rodata
    .align 64
.Lsh:   // a 16-byte lane (2 steps) -> even s0, even s1, odd s0, odd s1
    .rept 4
    .byte 0,2,4,6, 8,10,12,14, 1,3,5,7, 9,11,13,15
    .endr
.Lie:   .long 0,1,4,5,8,9,12,13,16,17,20,21,24,25,28,29
.Lio:   .long 2,3,6,7,10,11,14,15,18,19,22,23,26,27,30,31
    .align 8
.Lev:   .long 0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30
.Lod:   .long 1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31
.Lpb:   // BP3 step (24 bytes) -> a row's planes in qword bytes 2,1,0; 63 is a zero byte
    .irp r, 0,1,2,3
    .byte 8+\r, 4+\r, \r, 63,63,63,63,63
    .endr
    .irp r, 0,1,2,3
    .byte 20+\r, 16+\r, 12+\r, 63,63,63,63,63
    .endr
.Lpb2:  // BP2 step (16 bytes) -> qword bytes 1,0
    .irp r, 0,1,2,3
    .byte 4+\r, \r, 63,63,63,63,63,63
    .endr
    .irp r, 0,1,2,3
    .byte 12+\r, 8+\r, 63,63,63,63,63,63
    .endr
    .align 8
.Lbsel: .quad 0x8040201008040201
.Lzp:   .long 0x40f00000            // 7.5
.Lzp3:  .long 0x40600000            // 3.5
.Lzp2:  .long 0x3fc00000            // 1.5
.Lmask: .byte 0x0f

#ifndef PFI
#define PFI prefetcht0  // the next tiles; -DPFI=... to try others
#endif

    .text

// a token (act at p) at steps s, s+8 into accL, accH: zmm16/17 step s, zmm18/19 step s+8
.macro DP f, p, s, al, ah
    .if \f
    vpdpbusd    (8*\s)(\p){1to16}, %zmm16, \al
    vpdpbusd    (8*\s+64)(\p){1to16}, %zmm18, \ah
    vpdpbusd    (8*\s+4)(\p){1to16}, %zmm17, \al
    vpdpbusd    (8*\s+68)(\p){1to16}, %zmm19, \ah
    .else
    vpdpbusd    (4*\s)(\p){1to16}, %zmm16, \al
    vpdpbusd    (4*\s+32)(\p){1to16}, %zmm18, \ah
    vpdpbusd    (4*\s+64)(\p){1to16}, %zmm17, \al
    vpdpbusd    (4*\s+96)(\p){1to16}, %zmm19, \ah
    .endif
.endm

// BP3/BP2 step at off of tiles A, B -> codes 0-3 (x) and 4-7 (y) of A rows, B rows
.macro DEC3 off, x, y
    vmovdqu8    \off(%r9), %zmm20{%k5}{z}
    vmovdqu8    \off(%r9,%r10), %zmm21{%k5}{z}
    vpermb      %zmm20, %zmm26, %zmm20
    vpermb      %zmm21, %zmm26, %zmm21
    vgf2p8affineqb $0, %zmm20, %zmm27, %zmm20
    vgf2p8affineqb $0, %zmm21, %zmm27, %zmm21
    vmovdqa64   %zmm24, \x
    vpermi2d    %zmm21, %zmm20, \x
    vmovdqa64   %zmm25, \y
    vpermi2d    %zmm21, %zmm20, \y
.endm

// steps s and s+8 of tiles A (r9), B (r9+r10) for nb tokens; src 0 decodes, 1 decodes and
// keeps the codes at rsi, 2 loads them from there
.macro STEP2 f, nb, s, src
    .if \src == 2
    vmovdqa64   (256*\s)(%rsi), %zmm16
    vmovdqa64   (256*\s+64)(%rsi), %zmm17
    vmovdqa64   (256*\s+128)(%rsi), %zmm18
    vmovdqa64   (256*\s+192)(%rsi), %zmm19
    .else
    PFI         (64*\s)(%rdi)
    PFI         (64*\s)(%rdi,%rcx)
    .if \f
    DEC3 ((32-8*\f)*\s), %zmm16, %zmm17
    DEC3 ((32-8*\f)*\s+256-64*\f), %zmm18, %zmm19
    .else
    vmovdqu32   (32*\s)(%r9), %ymm20
    vinserti64x4 $1, (32*\s)(%r9,%r10), %zmm20, %zmm20
    vmovdqu32   (32*\s+256)(%r9), %ymm21
    vinserti64x4 $1, (32*\s+256)(%r9,%r10), %zmm21, %zmm21
    vpandd      %zmm26, %zmm20, %zmm16
    vpsrlw      $4, %zmm20, %zmm17      // not gf2p8affine: that shares dpbusd's pipes
    vpandd      %zmm26, %zmm17, %zmm17
    vpandd      %zmm26, %zmm21, %zmm18
    vpsrlw      $4, %zmm21, %zmm19
    vpandd      %zmm26, %zmm19, %zmm19
    .endif
    .if \src == 1
    vmovdqa64   %zmm16, (256*\s)(%rsi)
    vmovdqa64   %zmm17, (256*\s+64)(%rsi)
    vmovdqa64   %zmm18, (256*\s+128)(%rsi)
    vmovdqa64   %zmm19, (256*\s+192)(%rsi)
    .endif
    .endif
    DP \f, %r11, \s, %zmm0, %zmm4
    .if \nb > 1
    DP \f, %r12, \s, %zmm1, %zmm5
    .endif
    .if \nb > 2
    DP \f, %r13, \s, %zmm2, %zmm6
    .endif
    .if \nb > 3
    DP \f, %r14, \s, %zmm3, %zmm7
    .endif
.endm

// y += (as ws)(tf - zp s) for one half: acc, y, as/s at off(p)
.macro EPI f, acc, y, p, off
    .if \f
    vpsrad      $(4+\f), \acc, \acc  // BP3 codes are << 5, BP2 << 6
    .endif
    vcvtdq2ps   \acc, %zmm30
    vmulps      (\off+8)(\p){1to16}, %zmm28, %zmm31
    vmulps      \off(\p){1to16}, %zmm29, %zmm22
    vsubps      %zmm31, %zmm30, %zmm30
    vmulps      %zmm30, %zmm22, %zmm22
    vaddps      %zmm22, \y, \y
.endm

// mask of rows r0 .. r0+7 below rows (rax = r0) into k; clobbers rbp
.macro RMASK k
    movq    MAT(%rsp), %rbp
    movq    0(%rbp), %rbp
    subq    %rax, %rbp
    jg      1f
    xorl    %ebp, %ebp
1:  cmpq    $8, %rbp
    jb      2f
    movl    $8, %ebp
2:  movl    $0xff, %edx
    bzhil   %ebp, %edx, %edx
    kmovw   %edx, \k
.endm

// token k: y[t0+tb+k] rows of A and B from yL, yH
.macro YST k, yl, yh
    movq    T0(%rsp), %rax
    addq    TB(%rsp), %rax
    movq    YS(%rsp), %rdx
    movq    (8*\k)(%rdx,%rax,8), %rdx
    movq    RT(%rsp), %rax
    shlq    $5, %rax
    addq    %rax, %rdx
    vaddps      %ymm\yh, %ymm\yl, %ymm22
    vmovups     %ymm22, (%rdx){%k1}
    vextractf64x4 $1, %zmm\yl, %ymm20
    vextractf64x4 $1, %zmm\yh, %ymm21
    vaddps      %ymm21, %ymm20, %ymm20
    vmovups     %ymm20, 32(%rdx){%k3}
.endm

// tiles RT, RT+1 for tokens TB .. TB+nb-1 of the chunk (src: STEP2's)
.macro BLOCK f, nb, src
    movq    MAT(%rsp), %rdi
    movq    16(%rdi), %rcx      // ng
    movq    RT(%rsp), %rax
    imulq   $(512 - 128*\f), %rcx, %r10     // tile stride
    movq    %rax, %r9
    imulq   %r10, %r9
    addq    (32+8*(\f/2))(%rdi), %r9   // BP2: past the ternary flag
    movq    %rcx, %rbx
    shlq    $4, %rbx            // ng*16
    movq    %rax, %r15
    imulq   %rbx, %r15
    addq    (40+8*(\f/2))(%rdi), %r15
    leaq    1(%rax), %rdx
    cmpq    24(%rdi), %rdx
    jb      1f
    xorl    %r10d, %r10d        // no tile B: read A twice, store nothing
    xorl    %ebx, %ebx
1:  movq    RS(%rsp), %rdx
    movq    TB(%rsp), %r11
    imulq   %rdx, %r11
    addq    %rsp, %r11
    leaq    (%r11,%rdx), %r12
    leaq    (%r12,%rdx), %r13
    leaq    (%r13,%rdx), %r14
    .irp r, 8,9,10,11,12,13,14,15
    vpxord  %zmm\r, %zmm\r, %zmm\r
    .endr
    movq    %rcx, %rbp
    imulq   $(512 - 128*\f), %rcx, %rcx     // the next pair at rdi, for prefetch
    leaq    (%r9,%rcx,2), %rdi
    leaq    WB(%rsp), %rsi
    testq   %rbp, %rbp
    jz      3f
    .align 32
2:
    .irp r, 0,1,2,3,4,5,6,7
    vpxord  %zmm\r, %zmm\r, %zmm\r
    .endr
    .irp s, 0,1,2,3,4,5,6,7
    STEP2 \f, \nb, \s, \src
    .endr
    vmovdqu32   (%r15), %xmm29
    vinserti32x4 $1, (%r15,%rbx), %ymm29, %ymm29
    vcvtph2ps   %ymm29, %zmm29
    EPI \f, %zmm0, %zmm8, %r11, 128
    EPI \f, %zmm4, %zmm12, %r11, 132
    .if \nb > 1
    EPI \f, %zmm1, %zmm9, %r12, 128
    EPI \f, %zmm5, %zmm13, %r12, 132
    .endif
    .if \nb > 2
    EPI \f, %zmm2, %zmm10, %r13, 128
    EPI \f, %zmm6, %zmm14, %r13, 132
    .endif
    .if \nb > 3
    EPI \f, %zmm3, %zmm11, %r14, 128
    EPI \f, %zmm7, %zmm15, %r14, 132
    .endif
    addq    $(512 - 128*\f), %r9
    addq    $(512 - 128*\f), %rdi
    addq    $16, %r15
    addq    $2048, %rsi
    addq    $REC, %r11
    addq    $REC, %r12
    addq    $REC, %r13
    addq    $REC, %r14
    decq    %rbp
    jnz     2b
3:  movq    RT(%rsp), %rax
    shlq    $3, %rax
    RMASK %k1
    movq    RT(%rsp), %rax
    leaq    8(,%rax,8), %rax
    RMASK %k3
    YST 0, 8, 12
    .if \nb > 1
    YST 1, 9, 13
    .endif
    .if \nb > 2
    YST 2, 10, 14
    .endif
    .if \nb > 3
    YST 3, 11, 15
    .endif
.endm

// the function for format f (0 Q4, 1 BP3, 2 BP2 per-64, which has no zero points); c: the C
.macro GEMM f, name, c
    .globl \name
    .type \name, @function
    .align 32
\name:
    .if \f < 2
    cmpq    $0, 48(%rdi)
    jne     1f
    .endif
    cmpq    $32, 16(%rdi)
    jbe     2f
1:  jmp     \c
2:  pushq   %rbp
    pushq   %rbx
    pushq   %r12
    pushq   %r13
    pushq   %r14
    pushq   %r15
    movq    %rsp, %rax
    subq    $(WB + 65536 + 64), %rsp
    andq    $-64, %rsp
    movq    %rax, OSP(%rsp)
    movq    %rdi, MAT(%rsp)
    movq    %rsi, NT(%rsp)
    movq    %rdx, AQ(%rsp)
    movq    %rcx, SUM(%rsp)
    movq    %r8, SCL(%rsp)
    movq    %r9, YS(%rsp)
    imulq   $REC, 16(%rdi), %rax
    movq    %rax, RS(%rsp)
    movq    16(%rdi), %rcx
    movl    $64, %eax
    testq   %rcx, %rcx
    jz      3f
    movl    $(CH*32), %eax
    xorl    %edx, %edx
    divq    %rcx
    cmpq    $64, %rax
    jbe     3f
    movl    $64, %eax
3:  movq    %rax, CHN(%rsp)
    .if \f == 1
    vmovdqa64    .Lpb(%rip), %zmm26
    vbroadcastss .Lzp3(%rip), %zmm28
    movl    $0xffffff, %eax
    .elseif \f == 2
    vmovdqa64    .Lpb2(%rip), %zmm26
    vbroadcastss .Lzp2(%rip), %zmm28
    movl    $0xffff, %eax
    .endif
    .if \f
    vpbroadcastq .Lbsel(%rip), %zmm27
    kmovq   %rax, %k5
    .else
    vpbroadcastb .Lmask(%rip), %zmm26
    vbroadcastss .Lzp(%rip), %zmm28
    .endif
    movq    $0, T0(%rsp)

.Lchunk\f:
    movq    NT(%rsp), %rax
    subq    T0(%rsp), %rax
    jbe     .Ldone\f
    cmpq    CHN(%rsp), %rax
    jbe     1f
    movq    CHN(%rsp), %rax
1:  movq    %rax, NC(%rsp)

    // activations of the chunk's tokens into the records
    vmovdqa64   .Lsh(%rip), %zmm23
    vmovdqa64   .Lie(%rip), %zmm24
    vmovdqa64   .Lio(%rip), %zmm25
    movq    MAT(%rsp), %rdi
    movq    %rsp, %r11          // record
    xorl    %ecx, %ecx          // token in chunk
.Lat\f:
    movq    T0(%rsp), %rax
    addq    %rcx, %rax
    movq    AQ(%rsp), %rsi
    movq    (%rsi,%rax,8), %rsi
    movq    SUM(%rsp), %rdx
    movq    (%rdx,%rax,8), %rdx
    movq    SCL(%rsp), %r8
    movq    (%r8,%rax,8), %r8
    movq    16(%rdi), %r9       // groups left
    testq   %r9, %r9
    jz      3f
2:  vmovdqu64   (%rsi), %zmm0
    vmovdqu64   64(%rsi), %zmm1
    .if \f
    vmovdqu64   %zmm0, (%r11)
    vmovdqu64   %zmm1, 64(%r11)
    .else
    vpshufb     %zmm23, %zmm0, %zmm0
    vpshufb     %zmm23, %zmm1, %zmm1
    vmovdqa64   %zmm0, %zmm2
    vpermt2d    %zmm1, %zmm24, %zmm0
    vpermt2d    %zmm1, %zmm25, %zmm2
    vmovdqu64   %zmm0, (%r11)
    vmovdqu64   %zmm2, 64(%r11)
    .endif
    vmovq       (%r8), %xmm0
    vmovq       %xmm0, 128(%r11)
    vmovq       (%rdx), %xmm0
    vcvtdq2ps   %xmm0, %xmm0
    vmovq       %xmm0, 136(%r11)
    addq    $128, %rsi
    addq    $8, %rdx
    addq    $8, %r8
    addq    $REC, %r11
    decq    %r9
    jnz     2b
3:  incq    %rcx
    cmpq    NC(%rsp), %rcx
    jb      .Lat\f
    .if \f
    vmovdqa64   .Lev(%rip), %zmm24
    vmovdqa64   .Lod(%rip), %zmm25
    .endif

    movq    $0, RT(%rsp)
.Lrt\f:
    movq    RT(%rsp), %rax
    movq    MAT(%rsp), %rdi
    cmpq    24(%rdi), %rax
    jae     .Lnext\f
    movq    $0, TB(%rsp)
    movq    NC(%rsp), %rax
    cmpq    $4, %rax            // one block: decode in registers
    je      .Ls4\f
    cmpq    $3, %rax
    je      .Ls3\f
    cmpq    $2, %rax
    je      .Ls2\f
    cmpq    $1, %rax
    je      .Ls1\f
    BLOCK \f, 4, 1             // more: the first block keeps the codes, the rest load them
.Ltb4\f:
    addq    $4, TB(%rsp)
    movq    TB(%rsp), %rax
    addq    $4, %rax
    cmpq    NC(%rsp), %rax
    ja      .Ltail\f
    BLOCK \f, 4, 2
    jmp     .Ltb4\f
.Ltail\f:
    movq    NC(%rsp), %rax
    subq    TB(%rsp), %rax
    cmpq    $1, %rax
    je      .Lt1\f
    cmpq    $2, %rax
    je      .Lt2\f
    cmpq    $3, %rax
    jne     .Lrtnext\f
    BLOCK \f, 3, 2
    jmp     .Lrtnext\f
.Lt2\f:
    BLOCK \f, 2, 2
    jmp     .Lrtnext\f
.Lt1\f:
    BLOCK \f, 1, 2
    jmp     .Lrtnext\f
.Ls4\f:
    BLOCK \f, 4, 0
    jmp     .Lrtnext\f
.Ls3\f:
    BLOCK \f, 3, 0
    jmp     .Lrtnext\f
.Ls2\f:
    BLOCK \f, 2, 0
    jmp     .Lrtnext\f
.Ls1\f:
    BLOCK \f, 1, 0
.Lrtnext\f:
    addq    $2, RT(%rsp)
    jmp     .Lrt\f
.Lnext\f:
    movq    CHN(%rsp), %rax
    addq    %rax, T0(%rsp)
    jmp     .Lchunk\f

.Ldone\f:
    movq    OSP(%rsp), %rsp
    popq    %r15
    popq    %r14
    popq    %r13
    popq    %r12
    popq    %rbx
    popq    %rbp
    vzeroupper
    ret
    .size \name, .-\name
.endm


GEMM 0, zinc_gemm_q4_zen5, zinc_gemm_q4

GEMM 1, zinc_gemm_bp3_zen5, zinc_gemm_bp3
GEMM 2, zinc_gemm_bp2_zen5, zinc_gemm_bp2g
    .section .note.GNU-stack,"",@progbits
