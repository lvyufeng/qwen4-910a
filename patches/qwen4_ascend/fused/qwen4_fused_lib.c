/***
 * Minimal ACL runtime launcher for Qwen4 AscendC fused kernels (910A).
 *
 * Model-RI capture/replay needs `rtKernelLaunchWithFlagV2` + static per-slot
 * argument storage (the legacy rtKernelLaunch path replays stale host args).
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "acl/acl.h"
#include "rt_external_kernel.h"
#include "runtime/kernel.h"

static int g_inited = 0;

#define FUSED_MAX 128
static struct {
    void *hdl;
    char *name;
    void *obj;
} g_tab[FUSED_MAX];
static int g_tab_n = 0;

#define FUSED_SLOT_MAX 512
typedef struct {
    void *q;
    void *k;
    void *v;
    void *decay;
    void *beta;
    void *state;
    void *snap;
    void *o;
    void *params;
} gdn_recurrent_args_t;
static gdn_recurrent_args_t g_gdn_args[FUSED_SLOT_MAX];
static rtArgsEx_t g_gdn_rt_args[FUSED_SLOT_MAX];

typedef struct {
    void *qkv;
    void *a;
    void *b;
    void *conv_w_t;
    void *dt_bias;
    void *a_neg;
    void *conv_state;
    void *snap_conv;
    void *q_out;
    void *k_out;
    void *v_out;
    void *decay;
    void *beta;
    void *params;
} gdn_front_args_t;
static gdn_front_args_t g_gdn_front_args[FUSED_SLOT_MAX];
static rtArgsEx_t g_gdn_front_rt_args[FUSED_SLOT_MAX];

typedef struct {
    void *hidden;
    void *prev_block;
    void *prev_inj;
    void *scale;
    void *combined;
    void *xn;
    void *params;
} hc_combine_norm_args_t;
static hc_combine_norm_args_t g_hc_combine_args[FUSED_SLOT_MAX];
static rtArgsEx_t g_hc_combine_rt_args[FUSED_SLOT_MAX];

typedef struct {
    void *gate;
    void *xn;
    void *out;
    void *params;
} hc_gate_mean_args_t;
static hc_gate_mean_args_t g_hc_gate_args[FUSED_SLOT_MAX];
static rtArgsEx_t g_hc_gate_rt_args[FUSED_SLOT_MAX];

typedef struct {
    void *x;
    void *ids;
    void *gate_up;
    void *act;
    void *params;
} moe_gate_up_args_t;
static moe_gate_up_args_t g_moe_gu_args[FUSED_SLOT_MAX];
static rtArgsEx_t g_moe_gu_rt_args[FUSED_SLOT_MAX];

typedef struct {
    void *act;
    void *down;
    void *ids;
    void *topk;
    void *out;
    void *params;
} moe_down_args_t;
static moe_down_args_t g_moe_down_args[FUSED_SLOT_MAX];
static rtArgsEx_t g_moe_down_rt_args[FUSED_SLOT_MAX];

typedef struct {
    void *x;
    void *az;
    void *scale;
    void *params;
} int8_prep_args_t;
static int8_prep_args_t g_int8_prep_args[FUSED_SLOT_MAX];
static rtArgsEx_t g_int8_prep_rt_args[FUSED_SLOT_MAX];

typedef struct {
    void *az;
    void *scale_x;
    void *ids;
    void *w;
    void *wscale;
    void *act;
    void *params;
} moe_int8_gate_up_args_t;
static moe_int8_gate_up_args_t g_moe_int8_gu_args[FUSED_SLOT_MAX];
static rtArgsEx_t g_moe_int8_gu_rt_args[FUSED_SLOT_MAX];

typedef struct {
    void *az;
    void *scale_a;
    void *ids;
    void *topk;
    void *w;
    void *wscale;
    void *out;
    void *params;
} moe_int8_down_args_t;
static moe_int8_down_args_t g_moe_int8_dn_args[FUSED_SLOT_MAX];
static rtArgsEx_t g_moe_int8_dn_rt_args[FUSED_SLOT_MAX];

typedef struct {
    void *az;
    void *scale_x;
    void *w;
    void *wscale;
    void *out;
    void *params;
} int8_lm_head_args_t;
static int8_lm_head_args_t g_int8_lmh_args[FUSED_SLOT_MAX];
static rtArgsEx_t g_int8_lmh_rt_args[FUSED_SLOT_MAX];

int qwen4_fused_init(int force) {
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

void *qwen4_fused_register(const char *obj_path, const char *kernel_name) {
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
    if (g_tab_n < FUSED_MAX) {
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

int qwen4_gdn_recurrent_launch(
    void *hdl, const char *kernel_name, uint32_t num_blocks, int slot,
    void *q, void *k, void *v, void *decay, void *beta, void *state,
    void *snap, void *o, void *params, void *stream) {
    (void)kernel_name;
    if (!hdl || slot < 0 || slot >= FUSED_SLOT_MAX) return -1;
    const char *stub = find_stub(hdl);
    if (!stub) return -1;
    gdn_recurrent_args_t *a = &g_gdn_args[slot];
    a->q = q;
    a->k = k;
    a->v = v;
    a->decay = decay;
    a->beta = beta;
    a->state = state;
    a->snap = snap;
    a->o = o;
    a->params = params;
    rtArgsEx_t *ai = &g_gdn_rt_args[slot];
    memset(ai, 0, sizeof(*ai));
    ai->args = (void *)a;
    ai->argsSize = (uint32_t)sizeof(*a);
    ai->isNoNeedH2DCopy = 0;
    return (int)rtKernelLaunchWithFlagV2(
        (const void *)stub, num_blocks, ai, NULL, (rtStream_t)stream, 0, NULL);
}

int qwen4_gdn_front_launch(
    void *hdl, const char *kernel_name, uint32_t num_blocks, int slot,
    void *qkv, void *a, void *b, void *conv_w_t, void *dt_bias, void *a_neg,
    void *conv_state, void *snap_conv, void *q_out, void *k_out, void *v_out,
    void *decay, void *beta, void *params, void *stream) {
    (void)kernel_name;
    if (!hdl || slot < 0 || slot >= FUSED_SLOT_MAX) return -1;
    const char *stub = find_stub(hdl);
    if (!stub) return -1;
    gdn_front_args_t *a_args = &g_gdn_front_args[slot];
    a_args->qkv = qkv;
    a_args->a = a;
    a_args->b = b;
    a_args->conv_w_t = conv_w_t;
    a_args->dt_bias = dt_bias;
    a_args->a_neg = a_neg;
    a_args->conv_state = conv_state;
    a_args->snap_conv = snap_conv;
    a_args->q_out = q_out;
    a_args->k_out = k_out;
    a_args->v_out = v_out;
    a_args->decay = decay;
    a_args->beta = beta;
    a_args->params = params;
    rtArgsEx_t *ai = &g_gdn_front_rt_args[slot];
    memset(ai, 0, sizeof(*ai));
    ai->args = (void *)a_args;
    ai->argsSize = (uint32_t)sizeof(*a_args);
    ai->isNoNeedH2DCopy = 0;
    return (int)rtKernelLaunchWithFlagV2(
        (const void *)stub, num_blocks, ai, NULL, (rtStream_t)stream, 0, NULL);
}

int qwen4_hc_combine_norm_launch(
    void *hdl, const char *kernel_name, uint32_t num_blocks, int slot,
    void *hidden, void *prev_block, void *prev_inj, void *scale,
    void *combined, void *xn, void *params, void *stream) {
    (void)kernel_name;
    if (!hdl || slot < 0 || slot >= FUSED_SLOT_MAX) return -1;
    const char *stub = find_stub(hdl);
    if (!stub) return -1;
    hc_combine_norm_args_t *a_args = &g_hc_combine_args[slot];
    a_args->hidden = hidden;
    a_args->prev_block = prev_block;
    a_args->prev_inj = prev_inj;
    a_args->scale = scale;
    a_args->combined = combined;
    a_args->xn = xn;
    a_args->params = params;
    rtArgsEx_t *ai = &g_hc_combine_rt_args[slot];
    memset(ai, 0, sizeof(*ai));
    ai->args = (void *)a_args;
    ai->argsSize = (uint32_t)sizeof(*a_args);
    ai->isNoNeedH2DCopy = 0;
    return (int)rtKernelLaunchWithFlagV2(
        (const void *)stub, num_blocks, ai, NULL, (rtStream_t)stream, 0, NULL);
}

int qwen4_hc_gate_mean_launch(
    void *hdl, const char *kernel_name, uint32_t num_blocks, int slot,
    void *gate, void *xn, void *out, void *params, void *stream) {
    (void)kernel_name;
    if (!hdl || slot < 0 || slot >= FUSED_SLOT_MAX) return -1;
    const char *stub = find_stub(hdl);
    if (!stub) return -1;
    hc_gate_mean_args_t *a_args = &g_hc_gate_args[slot];
    a_args->gate = gate;
    a_args->xn = xn;
    a_args->out = out;
    a_args->params = params;
    rtArgsEx_t *ai = &g_hc_gate_rt_args[slot];
    memset(ai, 0, sizeof(*ai));
    ai->args = (void *)a_args;
    ai->argsSize = (uint32_t)sizeof(*a_args);
    ai->isNoNeedH2DCopy = 0;
    return (int)rtKernelLaunchWithFlagV2(
        (const void *)stub, num_blocks, ai, NULL, (rtStream_t)stream, 0, NULL);
}

int qwen4_moe_gate_up_launch(
    void *hdl, const char *kernel_name, uint32_t num_blocks, int slot,
    void *x, void *ids, void *gate_up, void *act, void *params,
    void *stream) {
    (void)kernel_name;
    if (!hdl || slot < 0 || slot >= FUSED_SLOT_MAX) return -1;
    const char *stub = find_stub(hdl);
    if (!stub) return -1;
    moe_gate_up_args_t *a_args = &g_moe_gu_args[slot];
    a_args->x = x;
    a_args->ids = ids;
    a_args->gate_up = gate_up;
    a_args->act = act;
    a_args->params = params;
    rtArgsEx_t *ai = &g_moe_gu_rt_args[slot];
    memset(ai, 0, sizeof(*ai));
    ai->args = (void *)a_args;
    ai->argsSize = (uint32_t)sizeof(*a_args);
    ai->isNoNeedH2DCopy = 0;
    return (int)rtKernelLaunchWithFlagV2(
        (const void *)stub, num_blocks, ai, NULL, (rtStream_t)stream, 0, NULL);
}

int qwen4_moe_down_launch(
    void *hdl, const char *kernel_name, uint32_t num_blocks, int slot,
    void *act, void *down, void *ids, void *topk, void *out, void *params,
    void *stream) {
    (void)kernel_name;
    if (!hdl || slot < 0 || slot >= FUSED_SLOT_MAX) return -1;
    const char *stub = find_stub(hdl);
    if (!stub) return -1;
    moe_down_args_t *a_args = &g_moe_down_args[slot];
    a_args->act = act;
    a_args->down = down;
    a_args->ids = ids;
    a_args->topk = topk;
    a_args->out = out;
    a_args->params = params;
    rtArgsEx_t *ai = &g_moe_down_rt_args[slot];
    memset(ai, 0, sizeof(*ai));
    ai->args = (void *)a_args;
    ai->argsSize = (uint32_t)sizeof(*a_args);
    ai->isNoNeedH2DCopy = 0;
    return (int)rtKernelLaunchWithFlagV2(
        (const void *)stub, num_blocks, ai, NULL, (rtStream_t)stream, 0, NULL);
}

int qwen4_int8_prep_launch(
    void *hdl, const char *kernel_name, uint32_t num_blocks, int slot,
    void *x, void *az, void *scale, void *params, void *stream) {
    (void)kernel_name;
    if (!hdl || slot < 0 || slot >= FUSED_SLOT_MAX) return -1;
    const char *stub = find_stub(hdl);
    if (!stub) return -1;
    int8_prep_args_t *a_args = &g_int8_prep_args[slot];
    a_args->x = x;
    a_args->az = az;
    a_args->scale = scale;
    a_args->params = params;
    rtArgsEx_t *ai = &g_int8_prep_rt_args[slot];
    memset(ai, 0, sizeof(*ai));
    ai->args = (void *)a_args;
    ai->argsSize = (uint32_t)sizeof(*a_args);
    ai->isNoNeedH2DCopy = 0;
    return (int)rtKernelLaunchWithFlagV2(
        (const void *)stub, num_blocks, ai, NULL, (rtStream_t)stream, 0, NULL);
}

int qwen4_moe_int8_gate_up_launch(
    void *hdl, const char *kernel_name, uint32_t num_blocks, int slot,
    void *az, void *scale_x, void *ids, void *w, void *wscale, void *act,
    void *params, void *stream) {
    (void)kernel_name;
    if (!hdl || slot < 0 || slot >= FUSED_SLOT_MAX) return -1;
    const char *stub = find_stub(hdl);
    if (!stub) return -1;
    moe_int8_gate_up_args_t *a_args = &g_moe_int8_gu_args[slot];
    a_args->az = az;
    a_args->scale_x = scale_x;
    a_args->ids = ids;
    a_args->w = w;
    a_args->wscale = wscale;
    a_args->act = act;
    a_args->params = params;
    rtArgsEx_t *ai = &g_moe_int8_gu_rt_args[slot];
    memset(ai, 0, sizeof(*ai));
    ai->args = (void *)a_args;
    ai->argsSize = (uint32_t)sizeof(*a_args);
    ai->isNoNeedH2DCopy = 0;
    return (int)rtKernelLaunchWithFlagV2(
        (const void *)stub, num_blocks, ai, NULL, (rtStream_t)stream, 0, NULL);
}

int qwen4_moe_int8_down_launch(
    void *hdl, const char *kernel_name, uint32_t num_blocks, int slot,
    void *az, void *scale_a, void *ids, void *topk, void *w, void *wscale,
    void *out, void *params, void *stream) {
    (void)kernel_name;
    if (!hdl || slot < 0 || slot >= FUSED_SLOT_MAX) return -1;
    const char *stub = find_stub(hdl);
    if (!stub) return -1;
    moe_int8_down_args_t *a_args = &g_moe_int8_dn_args[slot];
    a_args->az = az;
    a_args->scale_a = scale_a;
    a_args->ids = ids;
    a_args->topk = topk;
    a_args->w = w;
    a_args->wscale = wscale;
    a_args->out = out;
    a_args->params = params;
    rtArgsEx_t *ai = &g_moe_int8_dn_rt_args[slot];
    memset(ai, 0, sizeof(*ai));
    ai->args = (void *)a_args;
    ai->argsSize = (uint32_t)sizeof(*a_args);
    ai->isNoNeedH2DCopy = 0;
    return (int)rtKernelLaunchWithFlagV2(
        (const void *)stub, num_blocks, ai, NULL, (rtStream_t)stream, 0, NULL);
}

int qwen4_int8_lm_head_launch(
    void *hdl, const char *kernel_name, uint32_t num_blocks, int slot,
    void *az, void *scale_x, void *w, void *wscale, void *out, void *params,
    void *stream) {
    (void)kernel_name;
    if (!hdl || slot < 0 || slot >= FUSED_SLOT_MAX) return -1;
    const char *stub = find_stub(hdl);
    if (!stub) return -1;
    int8_lm_head_args_t *a_args = &g_int8_lmh_args[slot];
    a_args->az = az;
    a_args->scale_x = scale_x;
    a_args->w = w;
    a_args->wscale = wscale;
    a_args->out = out;
    a_args->params = params;
    rtArgsEx_t *ai = &g_int8_lmh_rt_args[slot];
    memset(ai, 0, sizeof(*ai));
    ai->args = (void *)a_args;
    ai->argsSize = (uint32_t)sizeof(*a_args);
    ai->isNoNeedH2DCopy = 0;
    return (int)rtKernelLaunchWithFlagV2(
        (const void *)stub, num_blocks, ai, NULL, (rtStream_t)stream, 0, NULL);
}
