.PHONY: all clean

CANN_HOME ?= /data/Ascend/cann-9.2.0
ARCH_DIR := $(CANN_HOME)/aarch64-linux
CC ?= gcc
CFLAGS ?= -O2 -fPIC
INCLUDES := -I$(ARCH_DIR)/include -I$(ARCH_DIR)/pkg_inc -I$(ARCH_DIR)/pkg_inc/runtime
LIBS := -L$(ARCH_DIR)/lib64 -lascendcl -lruntime

all: libqwen4_fa.so

libqwen4_fa.so: qwen4_fa_lib.c
	$(CC) -shared $(CFLAGS) $(INCLUDES) $< $(LIBS) -o $@

clean:
	rm -f libqwen4_fa.so
