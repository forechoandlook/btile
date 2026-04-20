# btile 编码惯例

## block_x/y/z 与矩阵维度的对应关系

**固定规则：`grid.x` ↔ N（列方向），`grid.y` ↔ M（行方向）。**

```c
int bm = block_y() * BM;   // 行起始（M 方向）
int bn = block_x() * BN;   // 列起始（N 方向）
```

理由：与 CUDA `blockIdx.x` 惯例一致——x 轴是最快变化维度，对应矩阵的列（N）。
Metal 和 CPU 后端遵循相同约定，保证 .btile 内的 `block_x()` / `block_y()` 跨后端语义不变。

**反例（禁止）**：
```c
int bm = block_x() * BM;   // 错：x 被用作行（M）
int bn = block_y() * BN;   // 错：y 被用作列（N）
```

### 启动 grid 的对应写法

| 后端 | 宿主侧示例 |
|------|-----------|
| CUDA | `dim3 grid(N/BN, M/BM, 1);` |
| Metal | `MTLSize grid = {N/BN, M/BM, 1};` |
| x86/ARM | `nthr = (M/BM) * (N/BN);`（线程展平后自行映射） |

## thread_x/y 与 warp/lane

- `thread_x()` ↔ 同一 warp（simdgroup）内的 lane 方向（列）
- `thread_y()` ↔ warp/simdgroup 编号方向（行）
- `simd_lane()` 等价于 `thread_x() % 32`（GPU 后端）

## 全局内存访问步长（stride）

- 矩阵按行主序（row-major）存储
- A[M×K]：stride = K，B[K×N]：stride = N，C[M×N]：stride = N
- 访问 `A[r][c]` → `A_ptr + r * K + c`

## 示例参考

所有示例（`examples/`）遵守以上惯例。如发现不一致，以本文档为准并修正。
