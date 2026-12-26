# SPDX-License-Identifier: Apache-2.0
.PHONY: all clean

CANN_HOME ?= /data/Ascend/cann-9.2.0
ARCH_DIR := $(CANN_HOME)/aarch64-linux
CC ?= gcc
CFLAGS ?= -O2 -fPIC
CCEC ?= $(CANN_HOME)/tools/bisheng_compiler/bin/ccec

INCLUDES := -I$(ARCH_DIR)/include -I$(ARCH_DIR)/pkg_inc -I$(ARCH_DIR)/pkg_inc/runtime
LIBS := -L$(ARCH_DIR)/lib64 -lascendcl -lruntime

ASC_INC := \
	-I$(ARCH_DIR)/asc/impl/adv_api \
	-I$(ARCH_DIR)/asc/impl/basic_api \
	-I$(ARCH_DIR)/asc/impl/c_api \
	-I$(ARCH_DIR)/asc/impl/basic_api/reg_compute \
	-I$(ARCH_DIR)/asc/impl/simt_api \
	-I$(ARCH_DIR)/asc/impl/utils \
	-I$(ARCH_DIR)/asc \
	-I$(ARCH_DIR)/asc/include \
	-I$(ARCH_DIR)/asc/include/adv_api \
	-I$(ARCH_DIR)/asc/include/basic_api \
	-I$(ARCH_DIR)/asc/include/aicpu_api \
	-I$(ARCH_DIR)/asc/include/c_api \
	-I$(ARCH_DIR)/asc/include/simt_api \
	-I$(ARCH_DIR)/asc/include/utils \
	-I$(ARCH_DIR)/tikcpp/tikcfw \
	-I$(ARCH_DIR)/tikcpp/tikcfw/interface \
	-I$(ARCH_DIR)/tikcpp/tikcfw/impl \
	-I$(ARCH_DIR)/include

CCEC_FLAGS := -O3 -std=c++17 --cce-aicore-lang --cce-aicore-arch=dav-c100 \
	--cce-aicore-only --cce-auto-sync --cce-mask-opt \
	-mllvm -cce-aicore-function-stack-size=16000 \
	-mllvm -cce-aicore-record-overflow=false \
	-mllvm -cce-aicore-jump-expand=false \
	-mllvm -cce-aicore-mask-opt=false \
	-DTILING_KEY_VAR=0

all: libqwen4_fused.so kernels/qwen4_gdn_recurrent.o \
     kernels/qwen4_gdn_recurrent_chunk.o kernels/qwen4_gdn_front.o \
     kernels/qwen4_gdn_front_chunk.o \
     kernels/qwen4_hc_combine_norm.o kernels/qwen4_hc_gate_mean.o \
     kernels/qwen4_moe_gate_up.o kernels/qwen4_moe_down.o \
     kernels/qwen4_int8_prep.o kernels/qwen4_moe_int8_gate_up.o \
     kernels/qwen4_moe_int8_down.o kernels/qwen4_int8_prep_m.o \
     kernels/qwen4_int8_lm_head.o

libqwen4_fused.so: qwen4_fused_lib.c
	$(CC) -shared $(CFLAGS) $(INCLUDES) $< $(LIBS) -o $@

kernels/qwen4_gdn_recurrent.o: gdn_recurrent_kernel.cpp
	@mkdir -p kernels
	$(CCEC) $(CCEC_FLAGS) $(ASC_INC) -c $< -o $@

kernels/qwen4_gdn_recurrent_chunk.o: gdn_recurrent_chunk_kernel.cpp
	@mkdir -p kernels
	$(CCEC) $(CCEC_FLAGS) $(ASC_INC) -c $< -o $@

kernels/qwen4_gdn_front.o: gdn_front_kernel.cpp
	@mkdir -p kernels
	$(CCEC) $(CCEC_FLAGS) $(ASC_INC) -c $< -o $@

kernels/qwen4_gdn_front_chunk.o: gdn_front_chunk_kernel.cpp
	@mkdir -p kernels
	$(CCEC) $(CCEC_FLAGS) $(ASC_INC) -c $< -o $@

kernels/qwen4_hc_combine_norm.o: hc_combine_norm_kernel.cpp
	@mkdir -p kernels
	$(CCEC) $(CCEC_FLAGS) $(ASC_INC) -c $< -o $@

kernels/qwen4_hc_gate_mean.o: hc_gate_mean_kernel.cpp
	@mkdir -p kernels
	$(CCEC) $(CCEC_FLAGS) $(ASC_INC) -c $< -o $@

kernels/qwen4_moe_gate_up.o: moe_gate_up_kernel.cpp
	@mkdir -p kernels
	$(CCEC) $(CCEC_FLAGS) $(ASC_INC) -c $< -o $@

kernels/qwen4_moe_down.o: moe_down_kernel.cpp
	@mkdir -p kernels
	$(CCEC) $(CCEC_FLAGS) $(ASC_INC) -c $< -o $@

kernels/qwen4_int8_prep.o: int8_prep_kernel.cpp
	@mkdir -p kernels
	$(CCEC) $(CCEC_FLAGS) $(ASC_INC) -c $< -o $@

kernels/qwen4_moe_int8_gate_up.o: int8_moe_gate_up_kernel.cpp
	@mkdir -p kernels
	$(CCEC) $(CCEC_FLAGS) $(ASC_INC) -c $< -o $@

kernels/qwen4_moe_int8_down.o: int8_moe_down_kernel.cpp
	@mkdir -p kernels
	$(CCEC) $(CCEC_FLAGS) $(ASC_INC) -c $< -o $@

kernels/qwen4_int8_prep_m.o: int8_prep_m_kernel.cpp
	@mkdir -p kernels
	$(CCEC) $(CCEC_FLAGS) $(ASC_INC) -c $< -o $@

kernels/qwen4_int8_lm_head.o: int8_lm_head_kernel.cpp
	@mkdir -p kernels
	$(CCEC) $(CCEC_FLAGS) $(ASC_INC) -c $< -o $@

clean:
	rm -f libqwen4_fused.so kernels/*.o
