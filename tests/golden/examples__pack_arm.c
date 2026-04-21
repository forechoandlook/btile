#include <arm_neon.h>
#include <stdint.h>
#include <math.h>
#pragma clang attribute push(__attribute__((target("fp16fml,i8mm,bf16"))), apply_to=function)

void pack_a(
    float *A,
    float *Ap,
    int32_t M,
    int32_t K,
    int gx, int gy, int gz,
    int tid, int nthr)
{
    int _sbx = (gx + 3) / 4, _sby = (gy + 3) / 4;
    int _nsb = _sbx * _sby;
    for (int _i = tid; _i < _nsb * gz; _i += nthr) {
        int _bz = _i / _nsb;
        int _sb = _i % _nsb;
        int _sbxi = _sb % _sbx, _sbyi = _sb / _sbx;
        for (int _dy = 0; _dy < 4; _dy++)
        for (int _dx = 0; _dx < 4; _dx++) {
            int _bx = _sbxi * 4 + _dx, _by = _sbyi * 4 + _dy;
            if (_bx >= gx || _by >= gy) continue;
#line 15 "examples/pack_arm.btile"
    int32_t bm = _by * 8;
#line 18 "examples/pack_arm.btile"
    for (int32_t k = 0; k < K; k = k + 1)     {
#line 19 "examples/pack_arm.btile"
        for (int32_t mr = 0; mr < 8; mr = mr + 1)         {
#line 20 "examples/pack_arm.btile"
            Ap[bm * K + k * 8 + mr] = A[(bm + mr) * K + k];
        }
    }
        }
    }
}
#pragma clang attribute pop

