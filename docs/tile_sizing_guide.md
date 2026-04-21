# btile Tile Sizing 指南

各后端安全 tile 大小上限、计算公式和典型推荐值。

---

## 通用原则

1. **寄存器压力优先**：reg tile 是瓶颈，从寄存器预算倒推 tile 大小。
2. **共享内存其次**：shared tile 占 threadgroup/LDS 预算，超限则启动失败。
3. **整除约束**：所有 tile 维度须满足后端 SIMD 宽度整除要求。
4. **K-tile 影响 smem**：通常 `smem_bytes = (M_tile * K_tile + K_tile * N_tile) * dtype_bytes`。

---

## Metal (MSL)

### 寄存器

```
acc_mats = (M_tile/8) × (N_tile/8)   simdgroup_float8x8 片段
安全上限：acc_mats ≤ 128（Metal 寄存器文件经验值）
推荐：   acc_mats ≤ 64   留余量给 A/B 临时片段
```

### 共享内存

```
smem_limit: M1/M2 = 32KB，M3 = 64KB（btile 默认 64KB，运行时超限则内核不启动）
smem_bytes  = M_tile × K_tile × bytes(A) + K_tile × N_tile × bytes(B)
```

### 典型推荐值

| dtype | M_tile | N_tile | K_tile | acc_mats | smem (f16) |
|-------|--------|--------|--------|----------|------------|
| f32   | 32     | 32     | 16     | 16       | 2KB        |
| f32   | 64     | 64     | 16     | 64       | 8KB        |
| f16   | 64     | 64     | 32     | 64       | 8KB        |
| f16   | 128    | 128    | 32     | 256      | 32KB (M3)  |

---

## CUDA/PTX

### 寄存器

```
acc_regs = (M_tile/16) × (N_tile/16) × 2 × 4   float 寄存器
nvcc 限制：255 个虚拟 f32 寄存器（超限则 ptxas 错误）
安全：acc_regs ≤ 128 （余量给 ldmatrix 临时变量）
```

### 共享内存

```
smem_limit = 48KB（sm_86/89），96KB 可 opt-in
推荐 smem = M_tile×K_tile×2 + K_tile×N_tile×2  (f16, bytes)
```

### 典型推荐值

| M_tile | N_tile | K_tile | acc_regs | smem (f16) |
|--------|--------|--------|----------|------------|
| 64     | 64     | 32     | 64       | 8KB        |
| 128    | 128    | 32     | 256      | 32KB       |
| 64     | 128    | 32     | 128      | 16KB       |

---

## ARM NEON

### 寄存器

```
neon_regs = M_tile × (N_tile / simd_w)
  simd_w: f32=4, f16=8, i32=4
NEON V 寄存器总数 = 32；btile 警告阈值 = 28（预留 4 个给 load 临时值）
```

### 计算公式

```
无 spill 条件：M_tile × (N_tile / simd_w) ≤ 28
f32: M × (N/4) ≤ 28  →  最大 M=4,N=28|N=32(4×8=32,刚好超) / M=7,N=16(7×4=28 ✓)
f16: M × (N/8) ≤ 28  →  M=4,N=56 或 M=7,N=32(7×4=28 ✓)
```

### 典型推荐值

| dtype | M_tile | N_tile | K_tile | NEON regs | smem |
|-------|--------|--------|--------|-----------|------|
| f32   | 6      | 16     | 16     | 24        | 1.5KB |
| f32   | 4      | 28     | 16     | 28        | 2KB  |
| f16   | 6      | 32     | 16     | 24        | 1.5KB |
| i32   | 6      | 16     | 16     | 24        | 1.5KB |

---

## x86 AVX2

### 寄存器

```
ymm_regs = M_tile × (N_tile / 8)
YMM 总数 = 16；btile 警告阈值 = 14（预留 2 个给广播临时值）
```

### 计算公式

```
无 spill 条件：M_tile × (N_tile / 8) ≤ 14
典型：M=6, N=16 → 6×2=12 ✓（BLIS 标准 6×16 微内核）
      M=4, N=24 → 4×3=12 ✓
      M=8, N=16 → 8×2=16 ✗（超限 spill）
```

### 典型推荐值

| M_tile | N_tile | K_tile | YMM regs | smem |
|--------|--------|--------|----------|------|
| 6      | 16     | 64     | 12       | 4.5KB |
| 4      | 24     | 32     | 12       | 1.5KB |
| 3      | 16     | 64     | 6        | 2.25KB |

---

## AMD CDNA2 (HIP)

### 寄存器

```
vgpr_count = (M_tile/32) × (N_tile/32) × 16   (v16f32 per warp)
VGPR 上限 = 256（CU），软上限 = 128（开 4 个 CTA 以占满 CU）
安全：(M_tile/32) × (N_tile/32) ≤ 8  （128 VGPR = 8 × 16 f32）
```

### 共享内存 (LDS)

```
smem_limit = 64KB (LDS per CU on CDNA2)
smem_bytes = M_tile × K_tile × bytes(A) + K_tile × N_tile × bytes(B)
```

### 典型推荐值

| dtype | M_tile | N_tile | K_tile | acc V-regs | LDS (f16) |
|-------|--------|--------|--------|------------|-----------|
| f16   | 64     | 64     | 32     | 8          | 8KB       |
| f16   | 128    | 128    | 32     | 32         | 32KB      |
| bf16  | 64     | 64     | 32     | 8          | 8KB       |
| i8    | 64     | 64     | 32     | 8          | 4KB       |

---

## 快速计算模板

```
# 给定 M_tile, N_tile, K_tile 和后端，计算关键资源：

# Metal
acc_mats  = (M_tile // 8) * (N_tile // 8)
smem_bytes = M_tile * K_tile * 2 + K_tile * N_tile * 2   # f16

# ARM f32
neon_regs = M_tile * (N_tile // 4)

# x86 AVX2
ymm_regs  = M_tile * (N_tile // 8)

# CDNA2 f16
vgpr_16f32 = (M_tile // 32) * (N_tile // 32)
lds_bytes  = M_tile * K_tile * 2 + K_tile * N_tile * 2
```
