// Zen 5 x86-64 AVX-512 + GFNI + VNNI 2-bit bitplane GEMV (ternary {-1,0,+1} & 4-level)
// ABI: rdi=mat, rsi=aq, rdx=sum_a, xmm0=act_scale, rcx=out_y

    .section .rodata
    .align 64
.Lshuf_bp2:
    .byte  4,0,  0x80,0x80,0x80,0x80,0x80,0x80,   5,1,  0x80,0x80,0x80,0x80,0x80,0x80
    .byte  6,2,  0x80,0x80,0x80,0x80,0x80,0x80,   7,3,  0x80,0x80,0x80,0x80,0x80,0x80
    .byte 12,8,  0x80,0x80,0x80,0x80,0x80,0x80,  13,9,  0x80,0x80,0x80,0x80,0x80,0x80
    .byte 14,10, 0x80,0x80,0x80,0x80,0x80,0x80,  15,11, 0x80,0x80,0x80,0x80,0x80,0x80

    .align 8
.Lbit_select:
    .quad 0x8040201008040201
.Lconst_1p0:
    .long 0x3f800000
.Lconst_1p5:
    .long 0x3fc00000

    .text
    .globl quarry_gemv_bp2_zen5_asm
    .type quarry_gemv_bp2_zen5_asm, @function

.macro BP2_STEP4 p0, p1, p2, p3, off
    vbroadcasti32x4 \off(\p0), %zmm0
    vbroadcasti32x4 \off(\p1), %zmm1
    vbroadcasti32x4 \off(\p2), %zmm2
    vbroadcasti32x4 \off(\p3), %zmm3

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

.macro FOLD8_SHR6 acc, tmp, out
    vpshufd         $0xB1, \acc, \tmp
    vpaddd          \acc, \tmp, \tmp
    vpsrad          $6, \tmp, \tmp
    vpmovqd         \tmp, \out
    vcvtdq2ps       \out, \out
.endm

    .align 32
quarry_gemv_bp2_zen5_asm:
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
    movzbl  32(%rdi), %ecx      // ternary flag
    movq    40(%rdi), %r14      // planes
    movq    48(%rdi), %r15      // scales_f16
    movq    56(%rdi), %rbx      // zeros_f16

    movq    %rax, 32(%rsp)
    movq    %r13, 40(%rsp)
    movq    %rbx, 48(%rsp)

    testq   %rax, %rax
    jz      .Ldone
    testq   %r12, %r12
    jz      .Lzero_out

    movq    %r12, %rbp
    shlq    $8, %rbp            // tile_plane_stride = n_groups * 256
    movq    %rbp, 56(%rsp)
    movq    %r12, %r8
    shlq    $4, %r8             // tile_scale_stride = n_groups * 16
    movq    %r8, 64(%rsp)

    vmovdqa64    .Lshuf_bp2(%rip), %zmm16
    vpbroadcastq .Lbit_select(%rip), %zmm17
    vbroadcastss %xmm0, %ymm28
    testl   %ecx, %ecx
    jnz     .Lzp_ternary
    vbroadcastss .Lconst_1p5(%rip), %ymm29
    jmp     .Lzp_ready
.Lzp_ternary:
    vbroadcastss .Lconst_1p0(%rip), %ymm29
.Lzp_ready:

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

    xorl    %eax, %eax
    .align 16
.Ltile4_s:
    vpbroadcastq 0(%rsi, %rax, 8), %zmm18
    BP2_STEP4 %r8, %r9, %r10, %r11, 0
    vpbroadcastq 8(%rsi, %rax, 8), %zmm18
    BP2_STEP4 %r8, %r9, %r10, %r11, 16
    addq    $32, %r8
    addq    $32, %r9
    addq    $32, %r10
    addq    $32, %r11
    addq    $2, %rax
    cmpq    $16, %rax
    jb      .Ltile4_s

    FOLD8_SHR6 %zmm20, %zmm0, %ymm4
    FOLD8_SHR6 %zmm21, %zmm1, %ymm5
    FOLD8_SHR6 %zmm22, %zmm2, %ymm6
    FOLD8_SHR6 %zmm23, %zmm3, %ymm7

    movq    16(%rsp), %rax
    vbroadcastss (%rax, %rbp, 4), %ymm8
    vcvtdq2ps    %ymm8, %ymm8
    vmulps       %ymm29, %ymm8, %ymm8

    vsubps  %ymm8, %ymm4, %ymm4
    vsubps  %ymm8, %ymm5, %ymm5
    vsubps  %ymm8, %ymm6, %ymm6
    vsubps  %ymm8, %ymm7, %ymm7

    vcvtph2ps (%rdi), %ymm0
    vcvtph2ps (%rbx), %ymm1
    vcvtph2ps (%rcx), %ymm2
    movq      64(%rsp), %rax
    vcvtph2ps (%rcx, %rax), %ymm3

    vmulps  %ymm28, %ymm0, %ymm0
    vmulps  %ymm28, %ymm1, %ymm1
    vmulps  %ymm28, %ymm2, %ymm2
    vmulps  %ymm28, %ymm3, %ymm3

    vmulps  %ymm0, %ymm4, %ymm4
    vmulps  %ymm1, %ymm5, %ymm5
    vmulps  %ymm2, %ymm6, %ymm6
    vmulps  %ymm3, %ymm7, %ymm7

    vaddps  %ymm4, %ymm24, %ymm24
    vaddps  %ymm5, %ymm25, %ymm25
    vaddps  %ymm6, %ymm26, %ymm26
    vaddps  %ymm7, %ymm27, %ymm27

    addq    $16, %rdi
    addq    $16, %rbx
    addq    $16, %rcx
    addq    $128, %rsi
    incq    %rbp
    cmpq    %r12, %rbp
    jb      .Ltile4_g

    movq    72(%rsp), %rax
    movq    %rax, %r8
    shlq    $5, %r8
    addq    24(%rsp), %r8
    vmovups %ymm24, 0(%r8)
    vmovups %ymm25, 32(%r8)
    vmovups %ymm26, 64(%r8)
    vmovups %ymm27, 96(%r8)

    addq    $4, %rax
    movq    %rax, 72(%rsp)
    jmp     .Ltile4

.Ltail_tile:
    movq    72(%rsp), %rax
    cmpq    40(%rsp), %rax
    jae     .Ldone

    movq    56(%rsp), %rbp
    movq    %rax, %r8
    imulq   %rbp, %r8
    addq    %r14, %r8

    movq    64(%rsp), %rdx
    imulq   %rdx, %rax
    leaq    (%r15, %rax), %rdi
    movq    48(%rsp), %rbx
    testq   %rbx, %rbx
    jz      .Ltail_no_z
    addq    %rax, %rbx
.Ltail_no_z:

    vxorps  %xmm24, %xmm24, %xmm24
    movq    8(%rsp), %rsi
    xorl    %ebp, %ebp

.Ltail_g:
    vpxord  %zmm20, %zmm20, %zmm20
    xorl    %eax, %eax
.Ltail_s:
    vpbroadcastq 0(%rsi, %rax, 8), %zmm18
    vbroadcasti32x4 0(%r8), %zmm0
    vpshufb         %zmm16, %zmm0, %zmm0
    vgf2p8affineqb  $0, %zmm0, %zmm17, %zmm0
    vpdpbusd        %zmm18, %zmm0, %zmm20
    addq    $16, %r8
    incq    %rax
    cmpq    $16, %rax
    jb      .Ltail_s

    FOLD8_SHR6 %zmm20, %zmm0, %ymm4
    movq    16(%rsp), %rax
    vbroadcastss (%rax, %rbp, 4), %ymm8
    vcvtdq2ps    %ymm8, %ymm8
    testq   %rbx, %rbx
    jz      .Ltail_sym
    vcvtph2ps (%rbx), %ymm9
    vmulps    %ymm9, %ymm8, %ymm8
    addq      $16, %rbx
    jmp     .Ltail_sub
.Ltail_sym:
    vmulps  %ymm29, %ymm8, %ymm8
.Ltail_sub:
    vsubps  %ymm8, %ymm4, %ymm4
    vcvtph2ps (%rdi), %ymm0
    vmulps  %ymm28, %ymm0, %ymm0
    vmulps  %ymm0, %ymm4, %ymm4
    vaddps  %ymm4, %ymm24, %ymm24

    addq    $16, %rdi
    addq    $128, %rsi
    incq    %rbp
    cmpq    %r12, %rbp
    jb      .Ltail_g

    movq    72(%rsp), %rax
    movq    %rax, %r8
    shlq    $3, %r8
    movq    32(%rsp), %rcx
    leaq    8(%r8), %r9
    cmpq    %rcx, %r9
    ja      .Ltail_partial
    movq    24(%rsp), %rdx
    vmovups %ymm24, (%rdx, %r8, 4)
    jmp     .Ltail_next

.Ltail_partial:
    vmovups %ymm24, -32(%rsp)
    movq    24(%rsp), %rdx
    xorl    %r9d, %r9d
.Ltail_copy:
    leaq    (%r8, %r9), %r10
    cmpq    %rcx, %r10
    jae     .Ltail_next
    movl    -32(%rsp, %r9, 4), %r11d
    movl    %r11d, (%rdx, %r10, 4)
    incq    %r9
    jmp     .Ltail_copy

.Ltail_next:
    incq    %rax
    movq    %rax, 72(%rsp)
    jmp     .Ltail_tile

.Lzero_out:
    movq    24(%rsp), %rdi
    movq    32(%rsp), %rcx
    xorl    %eax, %eax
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
    .size quarry_gemv_bp2_zen5_asm, .-quarry_gemv_bp2_zen5_asm
    .section .note.GNU-stack,"",@progbits
