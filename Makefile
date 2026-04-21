CC      ?= cc
CFLAGS  ?= -O2 -Wall -Wextra -Wno-unused-parameter

BTILE_SRCS := btile.c btile_lex.c btile_emit.c backend_msl.c backend_ptx.c backend_x86.c backend_arm.c backend_hip.c

MSL_EXAMPLES := examples/gemm.btile examples/gemm_f16.btile examples/gemm_bf16.btile \
                examples/gemm_big.btile examples/w4a16_gemm.btile examples/flash_attn.btile
PTX_EXAMPLES := examples/gemm_ptx.btile examples/gemm_big_ptx.btile \
                examples/gemm_pingpong_ptx.btile examples/flash_attn_ptx.btile
X86_EXAMPLES := examples/gemm_x86.btile
ARM_EXAMPLES := examples/gemm_arm.btile

MSL_OUTS := $(MSL_EXAMPLES:.btile=.metal)
PTX_OUTS := $(PTX_EXAMPLES:.btile=.cu)
X86_OUTS := $(X86_EXAMPLES:.btile=.c)
ARM_OUTS := $(ARM_EXAMPLES:.btile=.c)

all: btile examples runner check

btile: $(BTILE_SRCS) btile.h
	$(CC) $(CFLAGS) -o $@ $(BTILE_SRCS)

examples: $(MSL_OUTS) $(PTX_OUTS) $(X86_OUTS) $(ARM_OUTS)

$(MSL_OUTS): %.metal: %.btile btile
	./btile -b msl $< -o $@

$(PTX_OUTS): %.cu: %.btile btile
	./btile -b ptx $< -o $@

# x86 and arm share .c extension; match by filename suffix.
examples/%_x86.c: examples/%_x86.btile btile
	./btile -b x86 $< -o $@

examples/%_arm.c: examples/%_arm.btile btile
	./btile -b arm $< -o $@

runner: runner.m
	clang -fobjc-arc -O2 -framework Foundation -framework Metal -o $@ $<

check: check.m
	clang -fobjc-arc -O2 -framework Foundation -framework Metal -o $@ $<

run: all
	./runner                   examples/gemm.metal     128 128 128
	./runner -f16              examples/gemm_f16.metal 128 128 128
	./runner -tile 64 -e gemm_big examples/gemm_big.metal 256 256 128
	./check                    examples/gemm_bf16.metal

clean:
	rm -f btile runner check \
	      $(MSL_OUTS) $(PTX_OUTS) $(X86_OUTS) $(ARM_OUTS)

.PHONY: all examples run clean
