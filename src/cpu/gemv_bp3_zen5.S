// Zen 5 x86-64 AVX-512 + GFNI + VNNI 3-bit bitplane GEMV
// ABI: rdi=mat, rsi=aq, rdx=sum_a, xmm0=act_scale, rcx=out_y

    .section .rodata
    .align 64
.Lshuf_8x8:
    .byte  8,4,0, 0x80,0x80,0x80,0x80,0x80,   9,5,1, 0x80,0x80,0x80,0x80,0x80
    .byte 10,6,2, 0x80,0x80,0x80,0x80,0x80,  11,7,3, 0x80,0x80,0x80,0x80,0x80
    .byte  8,4,0, 0x80,0x80,0x80,0x80,0x80,   9,5,1, 0x80,0x80,0x80,0x80,0x80
    .byte 10,6,2, 0x80,0x80,0x80,0x80,0x80,  11,7,3, 0x80,0x80,0x80,0x80,0x80

    .align 8
.Lbit_select:
    .quad 0x8040201008040201
.Lconst_3p5:
    .long 0x40600000

    .text
    .globl quarry_gemv_bp3_zen5_asm
    .type quarry_gemv_bp3_zen5_asm, @function

.macro BP3_STEP4 p0, p1, p2, p3, off
    vbroadcasti128  \off(\p0), %ymm0
    vbroadcasti128  (\off+12)(\p0), %ymm4
    vbroadcasti128  \off(\p1), %ymm1
    vbroadcasti128  (\off+12)(\p1), %ymm5
    vbroadcasti128  \off(\p2), %ymm2
    vbroadcasti128  (\off+12)(\p2), %ymm6
    vbroadcasti128  \off(\p3), %ymm3
    vbroadcasti128  (\off+12)(\p3), %ymm7

    vinserti64x4    $1, %ymm4, %zmm0, %zmm0
    vinserti64x4    $1, %ymm5, %zmm1, %zmm1
    vinserti64x4    $1, %ymm6, %zmm2, %zmm2
    vinserti64x4    $1, %ymm7, %zmm3, %zmm3

    vpshufb         %zmm16, %zmm0, %zmm0
    vpshufb         %zmm16, %zmm1, %zmm1
    vpshufb         %zmm16, %zmm2, %zmm2
    vpshufb         %zmm16, %zmm3, %zmm3

    vgf2p8affineqb  $0, %zmm0, %zmm17, %zmm0
    vgf2p8affineqb  $0, %zmm1, %zmm17, %zmm1
    vgf2p8affineqb  $0, %zmm2, %zmm17, %zmm2
    vgf2p8affineqb  $0, %zmm3, %zmm17, %zmm3

    vpdpbusd        %zmm18, %zmm0, %zmm20
    vpdpbusd        %zmm18, %zmm1, %zmm21
    vpdpbusd        %zmm18, %zmm2, %zmm22
    vpdpbusd        %zmm18, %zmm3, %zmm23
.endm

.macro FOLD8 acc, tmp, out
    vpshufd         $0xB1, \acc, \tmp
    vpaddd          \acc, \tmp, \tmp
    vpsrad          $5, \tmp, \tmp
    vpmovqd         \tmp, \out
    vcvtdq2ps       \out, \out
.endm

    .align 32
quarry_gemv_bp3_zen5_asm:
    pushq   %rbp
    pushq   %rbx
    pushq   %r12
    pushq   %r13
    pushq   %r14
    pushq   %r15
    subq    $88, %rsp

    movq    %rdi, 0(%rsp)
    movq    %rsi, 8(%rsp)
    movq    %rdx, 16(%rsp)
    movq    %rcx, 24(%rsp)

    movq    0(%rdi), %rax       // rows
    movq    16(%rdi), %r12      // n_groups
    movq    24(%rdi), %r13      // n_row_tiles
    movq    32(%rdi), %r14      // planes
    movq    40(%rdi), %r15      // scales_f16
    movq    48(%rdi), %rbx      // zeros_f16

    movq    %rax, 32(%rsp)
    movq    %r13, 40(%rsp)
    movq    %rbx, 48(%rsp)

    testq   %rax, %rax
    jz      .Ldone
    testq   %r12, %r12
    jz      .Lzero_out

    imulq   $384, %r12, %rbp
    movq    %rbp, 56(%rsp)      // tile_plane_stride
    movq    %r12, %r8
    shlq    $4, %r8
    movq    %r8, 64(%rsp)       // tile_scale_stride

    vmovdqa64    .Lshuf_8x8(%rip), %zmm16
    vpbroadcastq .Lbit_select(%rip), %zmm17
    vbroadcastss %xmm0, %ymm28
    vbroadcastss .Lconst_3p5(%rip), %ymm29

    xorl    %eax, %eax
    movq    %rax, 72(%rsp)      // rt = 0
    testq   %rbx, %rbx
    jnz     .Ltail_tile

.Ltile4:
    movq    72(%rsp), %rax
    leaq    4(%rax), %r8
    shlq    $3, %r8
    cmpq    32(%rsp), %r8
    ja      .Ltail_tile

    movq    56(%rsp), %rbp
    movq    %rax, %r8
    imulq   %rbp, %r8
    addq    %r14, %r8
    leaq    (%r8, %rbp), %r9
    leaq    (%r9, %rbp), %r10
    leaq    (%r10, %rbp), %r11

    movq    64(%rsp), %rdx
    imulq   %rdx, %rax
    leaq    (%r15, %rax), %rdi
    leaq    (%rdi, %rdx), %rbx
    leaq    (%rbx, %rdx), %rcx

    vxorps  %xmm24, %xmm24, %xmm24
    vxorps  %xmm25, %xmm25, %xmm25
    vxorps  %xmm26, %xmm26, %xmm26
    vxorps  %xmm27, %xmm27, %xmm27

    movq    8(%rsp), %rsi
    xorl    %ebp, %ebp

    .align 16
.Ltile4_g:
    vpxord  %zmm20, %zmm20, %zmm20
    vpxord  %zmm21, %zmm21, %zmm21
    vpxord  %zmm22, %zmm22, %zmm22
    vpxord  %zmm23, %zmm23, %zmm23

    // Compact 2-step loop (8 iters) fits 100% inside Zen 5 Op Cache
    xorl    %eax, %eax
    .align 16
.Ltile4_s:
    vpbroadcastq 0(%rsi, %rax, 8), %zmm18
    BP3_STEP4 %r8, %r9, %r10, %r11, 0
    vpbroadcastq 8(%rsi, %rax, 8), %zmm18
    BP3_STEP4 %r8, %r9, %r10, %r11, 24
    addq    $48, %r8
    addq    $48, %r9
    addq    $48, %r10
    addq    $48, %r11
    addq    $2, %rax
    cmpq    $16, %rax
    jb      .Ltile4_s

    FOLD8   %zmm20, %zmm0, %ymm4
    FOLD8   %zmm21, %zmm1, %ymm5
    FOLD8   %zmm22, %zmm2, %ymm6
    FOLD8   %zmm23, %zmm3, %ymm7

    movq    16(%rsp), %rax
    vcvtsi2ssl (%rax, %rbp, 4), %xmm8, %xmm8
    vbroadcastss %xmm8, %ymm8
    vmulps  %ymm29, %ymm8, %ymm8

    vcvtph2ps (%rdi), %ymm9
    vmulps  %ymm28, %ymm9, %ymm9
    vsubps  %ymm8, %ymm4, %ymm4
    vmulps  %ymm4, %ymm9, %ymm9
    vaddps  %ymm9, %ymm24, %ymm24

    vcvtph2ps (%rbx), %ymm10
    vmulps  %ymm28, %ymm10, %ymm10
    vsubps  %ymm8, %ymm5, %ymm5
    vmulps  %ymm5, %ymm10, %ymm10
    vaddps  %ymm10, %ymm25, %ymm25

    vcvtph2ps (%rcx), %ymm11
    vmulps  %ymm28, %ymm11, %ymm11
    vsubps  %ymm8, %ymm6, %ymm6
    vmulps  %ymm6, %ymm11, %ymm11
    vaddps  %ymm11, %ymm26, %ymm26

    vcvtph2ps (%rcx, %rdx), %ymm12
    vmulps  %ymm28, %ymm12, %ymm12
    vsubps  %ymm8, %ymm7, %ymm7
    vmulps  %ymm7, %ymm12, %ymm12
    vaddps  %ymm12, %ymm27, %ymm27

    // r8..r11 already advanced +384 (8 * 48) in .Ltile4_s
    addq    $16, %rdi
    addq    $16, %rbx
    addq    $16, %rcx
    addq    $128, %rsi
    incq    %rbp
    cmpq    %r12, %rbp
    jb      .Ltile4_g

    movq    72(%rsp), %rax
    movq    24(%rsp), %rdi
    shlq    $5, %rax
    vmovups %ymm24, 0(%rdi, %rax)
    vmovups %ymm25, 32(%rdi, %rax)
    vmovups %ymm26, 64(%rdi, %rax)
    vmovups %ymm27, 96(%rdi, %rax)

    addq    $4, 72(%rsp)
    jmp     .Ltile4

.Ltail_tile:
    movq    72(%rsp), %rax
    cmpq    40(%rsp), %rax
    jae     .Ldone

    movq    %rax, %r8
    imulq   56(%rsp), %r8
    addq    %r14, %r8

    movq    %rax, %rdi
    imulq   64(%rsp), %rdi
    addq    %r15, %rdi

    movq    48(%rsp), %rbx
    testq   %rbx, %rbx
    jz      .Ltail_noz
    movq    %rax, %r9
    imulq   64(%rsp), %r9
    addq    %r9, %rbx
.Ltail_noz:
    vxorps  %xmm24, %xmm24, %xmm24
    movq    8(%rsp), %rsi
    xorl    %ebp, %ebp

.Ltail_g:
    vpxord  %zmm20, %zmm20, %zmm20
    xorl    %ecx, %ecx
    movq    %r8, %r10
.Ltail_s:
    vpbroadcastq (%rsi, %rcx, 8), %zmm18
    vbroadcasti128  0(%r10), %ymm0
    vbroadcasti128  12(%r10), %ymm1
    vinserti64x4    $1, %ymm1, %zmm0, %zmm0
    vpshufb         %zmm16, %zmm0, %zmm0
    vgf2p8affineqb  $0, %zmm0, %zmm17, %zmm0
    vpdpbusd        %zmm18, %zmm0, %zmm20
    addq    $24, %r10
    incq    %rcx
    cmpq    $16, %rcx
    jb      .Ltail_s

    FOLD8   %zmm20, %zmm0, %ymm4

    movq    16(%rsp), %rax
    vcvtsi2ssl (%rax, %rbp, 4), %xmm8, %xmm8
    vbroadcastss %xmm8, %ymm8

    vcvtph2ps (%rdi), %ymm9
    vmulps  %ymm28, %ymm9, %ymm9

    testq   %rbx, %rbx
    jnz     .Ltail_asym
    vmulps  %ymm29, %ymm8, %ymm10
    jmp     .Ltail_acc
.Ltail_asym:
    vcvtph2ps (%rbx), %ymm10
    vmulps  %ymm8, %ymm10, %ymm10
    addq    $16, %rbx
.Ltail_acc:
    vsubps  %ymm10, %ymm4, %ymm4
    vmulps  %ymm4, %ymm9, %ymm9
    vaddps  %ymm9, %ymm24, %ymm24

    addq    $384, %r8
    addq    $16, %rdi
    addq    $128, %rsi
    incq    %rbp
    cmpq    %r12, %rbp
    jb      .Ltail_g

    movq    72(%rsp), %rax
    shlq    $3, %rax
    movq    32(%rsp), %rcx
    subq    %rax, %rcx
    movq    24(%rsp), %rdi
    leaq    (%rdi, %rax, 4), %rdi

    cmpq    $8, %rcx
    jb      .Ltail_mask
    vmovups %ymm24, (%rdi)
    jmp     .Ltail_next
.Ltail_mask:
    movl    $1, %eax
    shlx    %ecx, %eax, %eax
    decl    %eax
    kmovw   %eax, %k2
    vmovups %ymm24, (%rdi){%k2}
.Ltail_next:
    incq    72(%rsp)
    jmp     .Ltail_tile

.Lzero_out:
    movq    24(%rsp), %rdi
    xorl    %eax, %eax
    movq    32(%rsp), %rcx
.Lzero_loop:
    movl    %eax, (%rdi)
    addq    $4, %rdi
    decq    %rcx
    jnz     .Lzero_loop

.Ldone:
    vzeroupper
    addq    $88, %rsp
    popq    %r15
    popq    %r14
    popq    %r13
    popq    %r12
    popq    %rbx
    popq    %rbp
    ret

    .size quarry_gemv_bp3_zen5_asm, .-quarry_gemv_bp3_zen5_asm
    .section .note.GNU-stack,"",@progbits
