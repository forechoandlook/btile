CC      ?= cc
CFLAGS  ?= -O2 -Wall -Wextra -Wno-unused-parameter

# GPU arch — override on command line: make bench-ptx SM=sm_80
SM   ?= sm_89
ARCH ?= gfx90a

BTILE_SRCS := btile.c btile_lex.c btile_emit.c backend_msl.c backend_ptx.c \
              backend_x86.c backend_arm.c backend_hip.c

MSL_EXAMPLES := examples/gemm.btile examples/gemm_f16.btile examples/gemm_bf16.btile \
                examples/gemm_big.btile examples/w4a16_gemm.btile examples/flash_attn.btile
PTX_EXAMPLES := examples/gemm_ptx.btile examples/gemm_big_ptx.btile \
                examples/gemm_pingpong_ptx.btile examples/flash_attn_ptx.btile
X86_EXAMPLES := examples/gemm_x86.btile
ARM_EXAMPLES := examples/gemm_arm.btile examples/pack_arm.btile \
                examples/gemm_arm_packed.btile examples/conv_arm.btile
HIP_EXAMPLES := examples/gemm_hip.btile

MSL_OUTS := $(MSL_EXAMPLES:.btile=.metal)
PTX_OUTS := $(PTX_EXAMPLES:.btile=.cu)
X86_OUTS := $(X86_EXAMPLES:.btile=.c)
ARM_OUTS := $(ARM_EXAMPLES:.btile=.c)
HIP_OUTS := $(HIP_EXAMPLES:.btile=.hip)

# ── btile compiler ──────────────────────────────────────────────────────────
all: btile examples

btile: $(BTILE_SRCS) btile.h
	$(CC) $(CFLAGS) -o $@ $(BTILE_SRCS)

# ── example code generation ─────────────────────────────────────────────────
examples: $(MSL_OUTS) $(PTX_OUTS) $(X86_OUTS) $(ARM_OUTS) $(HIP_OUTS)

$(MSL_OUTS): %.metal: %.btile btile
	./btile -b msl $< -o $@

$(PTX_OUTS): %.cu: %.btile btile
	./btile -b ptx $< -o $@

$(HIP_OUTS): %.hip: %.btile btile
	./btile -b hip $< -o $@

examples/%_x86.c: examples/%_x86.btile btile
	./btile -b x86 $< -o $@

examples/%_arm.c: examples/%_arm.btile btile
	./btile -b arm $< -o $@

# ── Metal runner / check (macOS only) ───────────────────────────────────────
runner: runner.m
	clang -fobjc-arc -O2 -framework Foundation -framework Metal -o $@ $<

check: check.m
	clang -fobjc-arc -O2 -framework Foundation -framework Metal -o $@ $<

run: all runner check
	./runner                      examples/gemm.metal       128 128 128
	./runner -f16                 examples/gemm_f16.metal   128 128 128
	./runner -tile 64 -e gemm_big examples/gemm_big.metal   256 256 128
	./check                       examples/gemm_bf16.metal

# ── ARM CPU benchmark ────────────────────────────────────────────────────────
benchmark/gemm_arm_kernel.c: benchmark/gemm_arm.btile btile
	./btile -b arm $< -o $@

benchmark/gemm_arm_bin: benchmark/gemm_arm_driver.c benchmark/gemm_arm_kernel.c
	$(CC) -O3 -march=native $^ -o $@ -lpthread -lm

bench-arm: benchmark/gemm_arm_bin
	./benchmark/gemm_arm_bin 1024 1024 1024 5 4

# ── x86 CPU benchmark ────────────────────────────────────────────────────────
benchmark/gemm_x86_kernel.c: benchmark/gemm_x86.btile btile
	./btile -b x86 $< -o $@

benchmark/gemm_x86_bin: benchmark/gemm_x86_driver.c benchmark/gemm_x86_kernel.c
	$(CC) -O3 -march=native $^ -o $@ -lpthread -lm

bench-x86: benchmark/gemm_x86_bin
	./benchmark/gemm_x86_bin 1024 1024 1024 5 4

# ── CUDA PTX benchmark ───────────────────────────────────────────────────────
benchmark/gemm_ptx_kernel.cu: benchmark/gemm_ptx.btile btile
	./btile -b ptx $< -o $@

benchmark/gemm_ptx_bin: benchmark/gemm_ptx_driver.cu benchmark/gemm_ptx_kernel.cu
	nvcc -arch=$(SM) -O3 --use_fast_math $^ -lcublas -o $@

bench-ptx: benchmark/gemm_ptx_bin
	./benchmark/gemm_ptx_bin 4096 4096 4096 10

# Best PTX kernel: 128×64 block, 8-warp, K=64 double buffer + swizzle=2.
# Uses reusable bench harness (benchmark/bench_ptx.cu) instead of per-kernel driver.
benchmark/gemm_128x64_8w_db_ptx_kernel.cu: benchmark/gemm_128x64_8w_db_ptx.btile btile
	./btile -b ptx $< -o $@

benchmark/bench_128x64: benchmark/bench_ptx.cu benchmark/gemm_128x64_8w_db_ptx_kernel.cu
	nvcc -arch=$(SM) -O3 --use_fast_math $^ -lcublas -o $@

bench-ptx-best: benchmark/bench_128x64
	./benchmark/bench_128x64 --bm 128 --bn 64 --block 256 --smem 49152 --kc 128

# ── Regression tests ────────────────────────────────────────────────────────
test: btile
	./tests/run.sh

test-update: btile
	./tests/run.sh update

# Quick profiling with Nsight Compute (one rep, no warm-up noise):
#   ncu --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed,\
#         l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum,\
#         dram__bytes.sum \
#         ./benchmark/gemm_ptx_bin 4096 4096 4096 1

# ── HIP AMD benchmark ────────────────────────────────────────────────────────
benchmark/gemm_hip_kernel.hip: benchmark/gemm_hip.btile btile
	./btile -b hip $< -o $@

benchmark/gemm_hip_bin: benchmark/gemm_hip_driver.cpp benchmark/gemm_hip_kernel.hip
	hipcc --offload-arch=$(ARCH) -O3 $^ -lrocblas -o $@

bench-hip: benchmark/gemm_hip_bin
	./benchmark/gemm_hip_bin 4096 4096 4096 10

# Quick profiling with rocprof:
#   rocprof --stats ./benchmark/gemm_hip_bin 4096 4096 4096 1
# Or omniperf roofline:
#   omniperf profile -- ./benchmark/gemm_hip_bin 4096 4096 4096 1

# ── all CPU benchmarks ────────────────────────────────────────────────────────
bench-cpu: bench-arm bench-x86

# ── clean ─────────────────────────────────────────────────────────────────────
clean:
	rm -f btile runner check \
	      $(MSL_OUTS) $(PTX_OUTS) $(X86_OUTS) $(ARM_OUTS) $(HIP_OUTS) \
	      benchmark/gemm_arm_kernel.c benchmark/gemm_arm_bin \
	      benchmark/gemm_x86_kernel.c benchmark/gemm_x86_bin \
	      benchmark/gemm_ptx_kernel.cu benchmark/gemm_ptx_bin \
	      benchmark/gemm_hip_kernel.hip benchmark/gemm_hip_bin

.PHONY: all examples run bench-arm bench-x86 bench-ptx bench-hip bench-cpu clean
