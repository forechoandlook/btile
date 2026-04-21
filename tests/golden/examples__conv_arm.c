#include <arm_neon.h>
#include <stdint.h>
#include <math.h>
#pragma clang attribute push(__attribute__((target("fp16fml,i8mm,bf16"))), apply_to=function)

void conv2d(
    float *input,
    float *weight,
    float *output,
    int32_t C,
    int32_t H,
    int32_t W,
    int32_t OC,
    int32_t KH,
    int32_t KW,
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
#line 29 "examples/conv_arm.btile"
    int32_t OH = H - KH + 1;
#line 30 "examples/conv_arm.btile"
    int32_t OW = W - KW + 1;
#line 32 "examples/conv_arm.btile"
    int32_t boc = _by;
#line 33 "examples/conv_arm.btile"
    int32_t boh = _bz * 8;
#line 34 "examples/conv_arm.btile"
    int32_t bow = _bx * 8;
#line 37 "examples/conv_arm.btile"
    __attribute__((aligned(16))) float patch[10][10];
#line 39 "examples/conv_arm.btile"
    __attribute__((aligned(16))) float wt[3][3];
#line 41 "examples/conv_arm.btile"
    __attribute__((aligned(16))) float acc[8][8];
#line 42 "examples/conv_arm.btile"
    for (int32_t r = 0; r < 8; r = r + 1)     for (int32_t c = 0; c < 8; c = c + 1)     acc[r][c] = 0;
#line 46 "examples/conv_arm.btile"
    for (int32_t ic = 0; ic < C; ic = ic + 1)     {
#line 49 "examples/conv_arm.btile"
        for (int32_t r = 0; r < 10; r = r + 1)         for (int32_t c = 0; c < 10; c = c + 1)         patch[r][c] = input[ic * H * W + (boh + r) * W + bow + c];
#line 54 "examples/conv_arm.btile"
        for (int32_t kh = 0; kh < 3; kh = kh + 1)         for (int32_t kw = 0; kw < 3; kw = kw + 1)         wt[kh][kw] = weight[boc * C * 9 + ic * 9 + kh * 3 + kw];
#line 58 "examples/conv_arm.btile"
        for (int _khi = 0; _khi < 3; _khi++)
          for (int _kwi = 0; _kwi < 3; _kwi++) {
            float _w = (float)wt[_khi][_kwi];
            for (int _oh = 0; _oh < 8; _oh++)
              for (int _ow = 0; _ow < 8; _ow++)
                acc[_oh][_ow] += _w * (float)patch[_oh*(1)+_khi][_ow*(1)+_kwi];
          }
    }
#line 62 "examples/conv_arm.btile"
    for (int32_t r = 0; r < 8; r = r + 1)     for (int32_t c = 0; c < 8; c = c + 1)     output[boc * OH * OW + (boh + r) * OW + bow + c] = acc[r][c];
        }
    }
}
#pragma clang attribute pop

