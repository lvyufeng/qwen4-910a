/* Minimal ACL runtime launcher for prebuilt Qwen4 TBE flash-attention
 * kernels.
 *
 * On Ascend 910A / CANN 9.2 the legacy ``rtKernelLaunch`` path does not
 * survive manual ACL model-RI capture: replay reads the kernel argument block
 * from an invalid GM address (AICore MTE error).  The newer
 * ``rtKernelLaunchWithFlagV2`` + ``rtArgsEx_t`` path records/replays
 * correctly, as long as the argument block and the launch descriptor stay
 * alive and each captured launch site owns a distinct slot.  This library
 * keeps both in static storage.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "acl/acl.h"
#include "rt_external_kernel.h"
#include "runtime/kernel.h"

static int g_inited = 0;

#define FA_MAX 32
static struct {
    void *hdl;
    char *name;
    void *obj;
} g_tab[FA_MAX];
static int g_tab_n = 0;

#define FA_SLOT_MAX 256
static void *g_slots[FA_SLOT_MAX][5];
static rtArgsEx_t g_args[FA_SLOT_MAX];

int qwen4_fa_init(int force) {
    if (g_inited) return 0;
    aclError rc = aclInit(NULL);
    if (rc != ACL_SUCCESS && rc != ACL_ERROR_REPEAT_INITIALIZE) {
        if (force) return -1;
    }
    if (force) {
        if (aclrtSetDevice(0) != ACL_SUCCESS) return -1;
    }
    g_inited = 1;
    return 0;
}

void *qwen4_fa_register(const char *obj_path, const char *kernel_name) {
    FILE *f = fopen(obj_path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n <= 0) {
        fclose(f);
        return NULL;
    }
    void *buf = malloc((size_t)n);
    if (!buf || fread(buf, 1, (size_t)n, f) != (size_t)n) {
        fclose(f);
        free(buf);
        return NULL;
    }
    fclose(f);
    rtDevBinary_t bin;
    bin.magic = RT_DEV_BINARY_MAGIC_ELF;
    bin.version = 0;
    bin.data = buf;
    bin.length = (uint64_t)n;
    void *hdl = NULL;
    if (rtDevBinaryRegister(&bin, &hdl) != 0) {
        free(buf);
        return NULL;
    }
    char *kn = (char *)malloc(strlen(kernel_name) + 1);
    strcpy(kn, kernel_name);
    if (rtFunctionRegister(hdl, kn, kn, NULL, 0) != 0) {
        free(kn);
        free(buf);
        return NULL;
    }
    if (g_tab_n < FA_MAX) {
        g_tab[g_tab_n].hdl = hdl;
        g_tab[g_tab_n].name = kn;
        g_tab[g_tab_n].obj = buf;
        g_tab_n++;
    }
    return hdl;
}

static const char *find_stub(void *hdl) {
    for (int i = 0; i < g_tab_n; i++) {
        if (g_tab[i].hdl == hdl) return g_tab[i].name;
    }
    return NULL;
}

int qwen4_fa_launch_slot(void *hdl, const char *kernel_name, uint32_t num_blocks,
                         int slot, void *q, void *k, void *v, void *o, void *l,
                         void *stream) {
    (void)kernel_name;
    if (!hdl || slot < 0 || slot >= FA_SLOT_MAX) return -1;
    const char *stub = find_stub(hdl);
    if (!stub) return -1;
    g_slots[slot][0] = q;
    g_slots[slot][1] = k;
    g_slots[slot][2] = v;
    g_slots[slot][3] = o;
    g_slots[slot][4] = l;
    rtArgsEx_t *ai = &g_args[slot];
    memset(ai, 0, sizeof(*ai));
    ai->args = (void *)g_slots[slot];
    ai->argsSize = (uint32_t)sizeof(g_slots[slot]);
    ai->isNoNeedH2DCopy = 0;
    return (int)rtKernelLaunchWithFlagV2(
        (const void *)stub, num_blocks, ai, NULL, (rtStream_t)stream, 0, NULL);
}

int qwen4_fa_launch(void *hdl, const char *kernel_name, uint32_t num_blocks,
                    void *q, void *k, void *v, void *o, void *l,
                    void *stream) {
    return qwen4_fa_launch_slot(hdl, kernel_name, num_blocks, 0, q, k, v, o, l,
                                stream);
}

int qwen4_fa_sync(void *stream) {
    return (int)aclrtSynchronizeStream((aclrtStream)stream);
}

/* Masked variant: args order (q, k, v, attn_mask, o, l). */
static void *g_slots_mask[FA_SLOT_MAX][6];
static rtArgsEx_t g_args_mask[FA_SLOT_MAX];

int qwen4_fa_launch_mask_slot(void *hdl, const char *kernel_name,
                              uint32_t num_blocks, int slot, void *q, void *k,
                              void *v, void *mask, void *o, void *l,
                              void *stream) {
    (void)kernel_name;
    if (!hdl || slot < 0 || slot >= FA_SLOT_MAX) return -1;
    const char *stub = find_stub(hdl);
    if (!stub) return -1;
    g_slots_mask[slot][0] = q;
    g_slots_mask[slot][1] = k;
    g_slots_mask[slot][2] = v;
    g_slots_mask[slot][3] = mask;
    g_slots_mask[slot][4] = o;
    g_slots_mask[slot][5] = l;
    rtArgsEx_t *ai = &g_args_mask[slot];
    memset(ai, 0, sizeof(*ai));
    ai->args = (void *)g_slots_mask[slot];
    ai->argsSize = (uint32_t)sizeof(g_slots_mask[slot]);
    ai->isNoNeedH2DCopy = 0;
    return (int)rtKernelLaunchWithFlagV2(
        (const void *)stub, num_blocks, ai, NULL, (rtStream_t)stream, 0, NULL);
}
