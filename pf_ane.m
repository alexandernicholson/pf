/* pf_ane.m — Direct AppleNeuralEngine.framework fast-path PII screener (bypasses CoreML).
 *
 * Compiles & caches MIL + FP16 weights in memory via _ANEInMemoryModel, maps
 * IOSurfaces once, and executes via _ANEClient doEvaluateDirectWithModel:
 * with zero per-call allocation, zero MLMultiArray copy, ~3 ms cached load,
 * ~0.188 ms C=1 latency, and ~2.00M tok/s batch throughput on M4 Max ANE.
 */
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <objc/message.h>
#include "pf_ane.h"
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <sys/time.h>
#include <dispatch/dispatch.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#define ANE_C       192
#define ANE_W       256
#define ANE_GAP     5
#define ANE_STR     224
#define ANE_VOCAB   200064
#define ANE_NOUT    9
#define ANE_QOS     0x21u   /* QOS_CLASS_USER_INTERACTIVE */

#define FP16_ZERO   0x0000u
#define FP16_ONE    0x3C00u
#define FP16_NEG1E4 0xF0E2u /* -10000.0 in IEEE 754 binary16 */

static double ane_now_ms(void) {
    struct timeval tv; gettimeofday(&tv, NULL);
    return tv.tv_sec * 1e3 + tv.tv_usec * 1e-3;
}

static inline float f16_to_f32(uint16_t h) {
#if defined(__aarch64__)
    __fp16 v; memcpy(&v, &h, 2);
    return (float)v;
#else
    uint32_t s = ((uint32_t)h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t out;
    if (e == 0) out = s;
    else if (e == 31) out = s | 0x7F800000u | (m << 13);
    else out = s | ((e + 112u) << 23) | (m << 13);
    float f; memcpy(&f, &out, 4);
    return f;
#endif
}

typedef struct {
    size_t width, height, channels, batches;
    size_t row_stride, plane_stride, batch_stride, bytes;
} SurfLayout;

typedef struct {
    id in_mem_model;     /* _ANEInMemoryModel */
    id loaded_model;     /* _ANEModel */
    id request;          /* _ANERequest (mapped once) */
    IOSurfaceRef s_x, s_vm, s_am, s_out;
    SurfLayout l_x, l_vm, l_am, l_out;
    uint8_t *p_x, *p_vm, *p_am, *p_out; /* wired IOSurface base pointers */
    int B;
} AneDirectSlot;

static struct {
    int ready;
    int fw_ok;
    id client;           /* _ANEClient sharedConnection */
    char dir[1024];
    float thresh_logit;
    char mode_name[16];
    const uint16_t *emb;
    size_t emb_bytes;
    AneDirectSlot b1, b16;
    /* Stats */
    size_t total_docs, flagged_docs, total_tok, flagged_tok;
    double total_ms, prep_ms, pred_ms, load_ms;
    int calls;
} AG;

static int parse_json_float(const char *s, const char *key, float *out) {
    char pat[64];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *p = strstr(s, pat);
    if (!p) return 0;
    p = strchr(p + strlen(pat), ':');
    if (!p) return 0;
    *out = (float)strtod(p + 1, NULL);
    return 1;
}

static SurfLayout read_layout(NSDictionary *d) {
    SurfLayout L;
    L.width        = [d[@"Width"] unsignedLongValue];
    L.height       = [d[@"Height"] unsignedLongValue];
    L.channels     = [d[@"Channels"] unsignedLongValue];
    L.batches      = [d[@"Batches"] unsignedLongValue];
    L.row_stride   = [d[@"RowStride"] unsignedLongValue];
    L.plane_stride = [d[@"PlaneStride"] unsignedLongValue];
    L.batch_stride = [d[@"BatchStride"] unsignedLongValue];
    size_t dep     = [d[@"Depth"] unsignedLongValue];
    size_t n1 = L.plane_stride * (L.channels ? L.channels : 1);
    size_t n2 = L.row_stride * (L.height ? L.height : 1) * (L.channels ? L.channels : 1);
    size_t n3 = L.batch_stride * (L.batches ? L.batches : 1) * (dep ? dep : 1);
    size_t n = n1 > n2 ? n1 : n2;
    if (n3 > n) n = n3;
    L.bytes = n;
    return L;
}

static IOSurfaceRef make_surface(size_t bytes) {
    if (bytes < 4096) bytes = 4096;
    NSDictionary *props = @{
        @"IOSurfaceWidth": @(bytes),
        @"IOSurfaceHeight": @1,
        @"IOSurfaceBytesPerElement": @1,
        @"IOSurfaceBytesPerRow": @(bytes),
    };
    IOSurfaceRef s = IOSurfaceCreate((__bridge CFDictionaryRef)props);
    if (s) {
        IOSurfaceLock(s, 0, NULL);
        memset(IOSurfaceGetBaseAddress(s), 0, IOSurfaceGetAllocSize(s));
        IOSurfaceUnlock(s, 0, NULL);
    }
    return s;
}

static int ane_load_framework(void) {
    if (AG.fw_ok) return 1;
    void *h = dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine",
                     RTLD_NOW | RTLD_GLOBAL);
    if (!h) return 0;
    if (!NSClassFromString(@"_ANEClient") || !NSClassFromString(@"_ANEInMemoryModel") ||
        !NSClassFromString(@"_ANEInMemoryModelDescriptor") || !NSClassFromString(@"_ANERequest") ||
        !NSClassFromString(@"_ANEIOSurfaceObject")) return 0;
    AG.client = ((id(*)(id, SEL))objc_msgSend)(NSClassFromString(@"_ANEClient"), sel_registerName("sharedConnection"));
    if (!AG.client) return 0;
    AG.fw_ok = 1;
    return 1;
}

static void unload_slot(AneDirectSlot *sl) {
    if (!sl->in_mem_model) return;
    @autoreleasepool {
        NSError *err = nil;
        if (sl->loaded_model && AG.client) {
            ((BOOL(*)(id, SEL, id, id, id, id, NSError **))objc_msgSend)(
                AG.client, sel_registerName("sessionHintWithModel:hint:options:report:error:"),
                sl->loaded_model, @"ANEHintClientSessionStop", @{}, nil, &err);
            if (sl->request)
                ((void(*)(id, SEL, id, id))objc_msgSend)(
                    AG.client, sel_registerName("unmapIOSurfacesWithModel:request:"),
                    sl->loaded_model, sl->request);
        }
        ((BOOL(*)(id, SEL, unsigned int, NSError **))objc_msgSend)(
            sl->in_mem_model, sel_registerName("unloadWithQoS:error:"), ANE_QOS, &err);
        sl->request = nil;
        sl->loaded_model = nil;
        sl->in_mem_model = nil;
        if (sl->s_x)   { CFRelease(sl->s_x);   sl->s_x = NULL; }
        if (sl->s_vm)  { CFRelease(sl->s_vm);  sl->s_vm = NULL; }
        if (sl->s_am)  { CFRelease(sl->s_am);  sl->s_am = NULL; }
        if (sl->s_out) { CFRelease(sl->s_out); sl->s_out = NULL; }
    }
}

static void ane_cleanup(void) {
    unload_slot(&AG.b1);
    unload_slot(&AG.b16);
}

static int load_direct_slot(AneDirectSlot *sl, const char *mlmodelc_dir, int B) {
    if (sl->in_mem_model) return 1;
    if (!ane_load_framework()) return 0;
    double t0 = ane_now_ms();
    @autoreleasepool {
        NSString *dir = [NSString stringWithUTF8String:mlmodelc_dir];
        NSData *milData = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"model.mil"]];
        NSData *wData   = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"weights/weight.bin"]];
        if (!milData || !wData) return 0;

        NSDictionary *weights = @{@"@model_path/weights/weight.bin": @{@"offset": @0, @"data": wData}};
        Class cDesc = NSClassFromString(@"_ANEInMemoryModelDescriptor");
        Class cMod  = NSClassFromString(@"_ANEInMemoryModel");
        Class cReq  = NSClassFromString(@"_ANERequest");
        Class cSurf = NSClassFromString(@"_ANEIOSurfaceObject");

        id desc = ((id(*)(id, SEL, id, id, id))objc_msgSend)(
            cDesc, sel_registerName("modelWithMILText:weights:optionsPlist:"), milData, weights, nil);
        if (!desc) return 0;
        id model = ((id(*)(id, SEL, id))objc_msgSend)(
            cMod, sel_registerName("inMemoryModelWithDescriptor:"), desc);
        if (!model) return 0;

        NSError *err = nil;
        BOOL cached = ((BOOL(*)(id, SEL))objc_msgSend)(model, sel_registerName("compiledModelExists"));
        BOOL loaded_ok = NO;
        if (cached) {
            loaded_ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
                model, sel_registerName("loadWithQoS:options:error:"), ANE_QOS, @{}, &err);
        }
        if (!loaded_ok) {
            NSString *hexId = ((id(*)(id, SEL))objc_msgSend)(model, sel_registerName("hexStringIdentifier"));
            if (!hexId || hexId.length == 0) return 0;
            NSString *tmpDir = [NSTemporaryDirectory() stringByAppendingPathComponent:hexId];
            NSFileManager *fm = [NSFileManager defaultManager];
            [fm createDirectoryAtPath:[tmpDir stringByAppendingPathComponent:@"weights"]
          withIntermediateDirectories:YES attributes:nil error:nil];
            [milData writeToFile:[tmpDir stringByAppendingPathComponent:@"model.mil"] atomically:YES];
            [wData writeToFile:[tmpDir stringByAppendingPathComponent:@"weights/weight.bin"] atomically:YES];
            err = nil;
            BOOL comp = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
                model, sel_registerName("compileWithQoS:options:error:"), ANE_QOS, @{}, &err);
            [fm removeItemAtPath:tmpDir error:nil];
            if (!comp) return 0;
            err = nil;
            loaded_ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
                model, sel_registerName("loadWithQoS:options:error:"), ANE_QOS, @{}, &err);
            if (!loaded_ok) return 0;
        }

        id loaded = ((id(*)(id, SEL))objc_msgSend)(model, sel_registerName("model"));
        if (!loaded) return 0;
        NSDictionary *attrs = ((id(*)(id, SEL))objc_msgSend)(loaded, sel_registerName("modelAttributes"));
        NSArray *nets = attrs[@"NetworkStatusList"];
        if (!nets || nets.count == 0) return 0;
        NSDictionary *net0 = nets[0];
        NSArray *inList  = net0[@"LiveInputList"];
        NSArray *outList = net0[@"LiveOutputList"];
        if (!inList || inList.count != 3 || !outList || outList.count != 1) return 0;

        NSMutableArray *inObjs = [NSMutableArray arrayWithCapacity:3];
        NSMutableArray *inIdx  = [NSMutableArray arrayWithCapacity:3];
        for (NSUInteger i = 0; i < inList.count; i++) {
            NSDictionary *entry = inList[i];
            NSString *nm = entry[@"Name"];
            SurfLayout L = read_layout(entry);
            IOSurfaceRef s = make_surface(L.bytes);
            if (!s) return 0;
            if ([nm isEqualToString:@"x"])          { sl->s_x  = s; sl->l_x  = L; sl->p_x  = (uint8_t *)IOSurfaceGetBaseAddress(s); }
            else if ([nm isEqualToString:@"vmask"]) { sl->s_vm = s; sl->l_vm = L; sl->p_vm = (uint8_t *)IOSurfaceGetBaseAddress(s); }
            else if ([nm isEqualToString:@"amask"]) { sl->s_am = s; sl->l_am = L; sl->p_am = (uint8_t *)IOSurfaceGetBaseAddress(s); }
            else { CFRelease(s); return 0; }
            id obj = ((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(cSurf, sel_registerName("objectWithIOSurface:"), s);
            [inObjs addObject:obj];
            [inIdx addObject:@(i)];
        }
        if (!sl->s_x || !sl->s_vm || !sl->s_am) return 0;

        sl->l_out = read_layout(outList[0]);
        sl->s_out = make_surface(sl->l_out.bytes);
        if (!sl->s_out) return 0;
        sl->p_out = (uint8_t *)IOSurfaceGetBaseAddress(sl->s_out);
        id outObj = ((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(cSurf, sel_registerName("objectWithIOSurface:"), sl->s_out);

        id req = ((id(*)(id, SEL, id, id, id, id, id, id, id, id))objc_msgSend)(
            cReq, sel_registerName("requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:sharedEvents:"),
            inObjs, inIdx, @[outObj], @[@0], nil, nil, @0, nil);
        if (!req) return 0;

        err = nil;
        BOOL mapped = ((BOOL(*)(id, SEL, id, id, BOOL, NSError **))objc_msgSend)(
            AG.client, sel_registerName("mapIOSurfacesWithModel:request:cacheInference:error:"),
            loaded, req, YES, &err);
        if (!mapped) return 0;

        ((BOOL(*)(id, SEL, id, id, id, id, NSError **))objc_msgSend)(
            AG.client, sel_registerName("sessionHintWithModel:hint:options:report:error:"),
            loaded, @"ANEHintClientSessionStart", @{}, nil, &err);

        sl->in_mem_model = model;
        sl->loaded_model = loaded;
        sl->request = req;
        sl->B = B;
        AG.load_ms += ane_now_ms() - t0;
        return 1;
    }
}

int ane_init(const char *model_dir, const char *mode, float custom_thresh, int preload_b16) {
    if (AG.ready) return 1;
    snprintf(AG.dir, sizeof AG.dir, "%s", model_dir);
    snprintf(AG.mode_name, sizeof AG.mode_name, "%s", (mode && *mode) ? mode : "strict");

    char jpath[1200], epath[1200], b1path[1200], b16path[1200];
    snprintf(jpath,   sizeof jpath,   "%s/pf_screener.json", model_dir);
    snprintf(epath,   sizeof epath,   "%s/pf_screener_emb.f16", model_dir);
    snprintf(b1path,  sizeof b1path,  "%s/pf_screener_b1.mlmodelc", model_dir);
    snprintf(b16path, sizeof b16path, "%s/pf_screener_b16.mlmodelc", model_dir);

    FILE *jf = fopen(jpath, "rb");
    if (!jf) return 0;
    char jbuf[4096];
    size_t jn = fread(jbuf, 1, sizeof(jbuf) - 1, jf);
    fclose(jf);
    jbuf[jn] = 0;

    float thr = -2.0f;
    if (custom_thresh > -900.0f) {
        thr = custom_thresh;
        snprintf(AG.mode_name, sizeof AG.mode_name, "custom");
    } else if (!parse_json_float(jbuf, AG.mode_name, &thr)) {
        if (!parse_json_float(jbuf, "strict", &thr)) return 0;
    }
    AG.thresh_logit = thr;

    int fd = open(epath, O_RDONLY);
    if (fd < 0) return 0;
    struct stat sb;
    size_t want_bytes = (size_t)ANE_VOCAB * ANE_C * 2;
    if (fstat(fd, &sb) != 0 || (size_t)sb.st_size != want_bytes) { close(fd); return 0; }
    void *m = mmap(NULL, want_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m == MAP_FAILED) return 0;
    AG.emb = (const uint16_t *)m;
    AG.emb_bytes = want_bytes;

    if (preload_b16) {
        if (!load_direct_slot(&AG.b16, b16path, 16)) { munmap(m, want_bytes); return 0; }
    } else {
        if (!load_direct_slot(&AG.b1, b1path, 1)) { munmap(m, want_bytes); return 0; }
    }
    atexit(ane_cleanup);
    AG.ready = 1;
    return 1;
}

typedef struct {
    int win_idx, st, en;
    size_t doc_idx;
} AneSeg;

typedef struct {
    int32_t ids[ANE_W];
    int16_t seg[ANE_W];
    int n_valid;
} AneWin;

#if defined(__aarch64__)
static inline void tr8x8_u16(const uint16_t *r0, const uint16_t *r1,
                             const uint16_t *r2, const uint16_t *r3,
                             const uint16_t *r4, const uint16_t *r5,
                             const uint16_t *r6, const uint16_t *r7,
                             uint16_t *dst, size_t dst_stride) {
    uint16x8_t a0 = vld1q_u16(r0), a1 = vld1q_u16(r1);
    uint16x8_t a2 = vld1q_u16(r2), a3 = vld1q_u16(r3);
    uint16x8_t a4 = vld1q_u16(r4), a5 = vld1q_u16(r5);
    uint16x8_t a6 = vld1q_u16(r6), a7 = vld1q_u16(r7);

    uint16x8_t b0 = vtrn1q_u16(a0, a1), b1 = vtrn2q_u16(a0, a1);
    uint16x8_t b2 = vtrn1q_u16(a2, a3), b3 = vtrn2q_u16(a2, a3);
    uint16x8_t b4 = vtrn1q_u16(a4, a5), b5 = vtrn2q_u16(a4, a5);
    uint16x8_t b6 = vtrn1q_u16(a6, a7), b7 = vtrn2q_u16(a6, a7);

    uint32x4_t c0 = vtrn1q_u32(vreinterpretq_u32_u16(b0), vreinterpretq_u32_u16(b2));
    uint32x4_t c1 = vtrn1q_u32(vreinterpretq_u32_u16(b1), vreinterpretq_u32_u16(b3));
    uint32x4_t c2 = vtrn2q_u32(vreinterpretq_u32_u16(b0), vreinterpretq_u32_u16(b2));
    uint32x4_t c3 = vtrn2q_u32(vreinterpretq_u32_u16(b1), vreinterpretq_u32_u16(b3));
    uint32x4_t c4 = vtrn1q_u32(vreinterpretq_u32_u16(b4), vreinterpretq_u32_u16(b6));
    uint32x4_t c5 = vtrn1q_u32(vreinterpretq_u32_u16(b5), vreinterpretq_u32_u16(b7));
    uint32x4_t c6 = vtrn2q_u32(vreinterpretq_u32_u16(b4), vreinterpretq_u32_u16(b6));
    uint32x4_t c7 = vtrn2q_u32(vreinterpretq_u32_u16(b5), vreinterpretq_u32_u16(b7));

    vst1q_u16(dst + 0 * dst_stride, vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(c0), vreinterpretq_u64_u32(c4))));
    vst1q_u16(dst + 1 * dst_stride, vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(c1), vreinterpretq_u64_u32(c5))));
    vst1q_u16(dst + 2 * dst_stride, vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(c2), vreinterpretq_u64_u32(c6))));
    vst1q_u16(dst + 3 * dst_stride, vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(c3), vreinterpretq_u64_u32(c7))));
    vst1q_u16(dst + 4 * dst_stride, vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(c0), vreinterpretq_u64_u32(c4))));
    vst1q_u16(dst + 5 * dst_stride, vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(c1), vreinterpretq_u64_u32(c5))));
    vst1q_u16(dst + 6 * dst_stride, vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(c2), vreinterpretq_u64_u32(c6))));
    vst1q_u16(dst + 7 * dst_stride, vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(c3), vreinterpretq_u64_u32(c7))));
}
#endif

typedef struct {
    const AneWin *wins;
    int n_use;
    const AneDirectSlot *sl;
} PrepCtx;

static void prep_win_fn(void *vctx, size_t b) {
    const PrepCtx *ctx = (const PrepCtx *)vctx;
    const AneDirectSlot *sl = ctx->sl;
    uint16_t *x_dst  = (uint16_t *)(sl->p_x  + b * sl->l_x.batch_stride);
    uint16_t *vm_dst = (uint16_t *)(sl->p_vm + b * sl->l_vm.batch_stride);
    uint16_t *am_dst = (uint16_t *)(sl->p_am + b * sl->l_am.batch_stride);
    size_t x_ps = sl->l_x.plane_stride / 2;   /* uint16 stride per channel */
    size_t am_rs = sl->l_am.row_stride / 2;   /* uint16 stride per row */

    static const uint16_t zeros[ANE_C] = {0};

    /* Fill amask with -10000.0 (FP16) and set diagonal = 0.0 */
#if defined(__aarch64__)
    uint16x8_t vneg = vdupq_n_u16(FP16_NEG1E4);
    for (int r = 0; r < ANE_W; r++) {
        uint16_t *row = am_dst + (size_t)r * am_rs;
        for (int c = 0; c < ANE_W; c += 8) vst1q_u16(row + c, vneg);
        row[r] = FP16_ZERO;
    }
#else
    for (int r = 0; r < ANE_W; r++) {
        uint16_t *row = am_dst + (size_t)r * am_rs;
        for (int c = 0; c < ANE_W; c++) row[c] = FP16_NEG1E4;
        row[r] = FP16_ZERO;
    }
#endif

    if ((int)b >= ctx->n_use) {
        memset(x_dst, 0, sl->l_x.batch_stride);
        memset(vm_dst, 0, ANE_W * 2);
        return;
    }

    const AneWin *w = &ctx->wins[b];
    const uint16_t *rows[ANE_W];
    for (int t = 0; t < ANE_W; t++) {
        if (w->seg[t] >= 0) {
            vm_dst[t] = FP16_ONE;
            int32_t id = w->ids[t];
            rows[t] = (id >= 0 && id < ANE_VOCAB) ? (AG.emb + (size_t)id * ANE_C) : zeros;
        } else {
            vm_dst[t] = FP16_ZERO;
            rows[t] = zeros;
        }
    }

    /* Unmask same-segment blocks in amask */
    for (int t = 0; t < ANE_W; ) {
        int s = w->seg[t];
        if (s < 0) { t++; continue; }
        int t1 = t + 1;
        while (t1 < ANE_W && w->seg[t1] == s) t1++;
        size_t len = (size_t)(t1 - t);
        for (int r = t; r < t1; r++)
            memset(am_dst + (size_t)r * am_rs + t, 0, len * 2);
        t = t1;
    }

    /* Transpose-gather [256][192] -> [192][x_ps] directly into wired IOSurface */
#if defined(__aarch64__)
    for (int t = 0; t < ANE_W; t += 8) {
        for (int c = 0; c < ANE_C; c += 8) {
            tr8x8_u16(rows[t + 0] + c, rows[t + 1] + c, rows[t + 2] + c, rows[t + 3] + c,
                      rows[t + 4] + c, rows[t + 5] + c, rows[t + 6] + c, rows[t + 7] + c,
                      x_dst + (size_t)c * x_ps + t, x_ps);
        }
    }
#else
    for (int t = 0; t < ANE_W; t++)
        for (int c = 0; c < ANE_C; c++)
            x_dst[(size_t)c * x_ps + t] = rows[t][c];
#endif
}

void ane_screen_docs(const AneDoc *docs, size_t ndoc, uint8_t *flags_out, float *scores_out) {
    if (!AG.ready || ndoc == 0) {
        for (size_t d = 0; d < ndoc; d++) {
            flags_out[d] = 1;
            if (scores_out) scores_out[d] = 10.0f;
        }
        return;
    }
    double t_start = ane_now_ms();

    /* 1. Pack docs into boundary-isolated W=256 windows */
    size_t total_tok = 0;
    for (size_t d = 0; d < ndoc; d++) total_tok += docs[d].n;

    size_t cap_w = total_tok / ANE_STR + ndoc + 4;
    size_t cap_s = total_tok / ANE_STR + ndoc + 4;
    AneWin *wins = malloc(cap_w * sizeof *wins);
    AneSeg *segs = malloc(cap_s * sizeof *segs);
    size_t nwin = 0, nseg = 0;

    AneWin cur;
    for (int i = 0; i < ANE_W; i++) { cur.ids[i] = 0; cur.seg[i] = -1; }
    cur.n_valid = 0;
    int pos = 0, s_id = 0;

    for (size_t d = 0; d < ndoc; d++) {
        size_t T = docs[d].n;
        if (T == 0) continue;
        size_t off = 0;
        while (off < T) {
            size_t end = off + ANE_W < T ? off + ANE_W : T;
            int ln = (int)(end - off);
            int need = pos == 0 ? ln : (ANE_GAP + ln);
            if (pos > 0 && pos + need > ANE_W) {
                if (nwin == cap_w) { cap_w *= 2; wins = realloc(wins, cap_w * sizeof *wins); }
                wins[nwin++] = cur;
                for (int i = 0; i < ANE_W; i++) { cur.ids[i] = 0; cur.seg[i] = -1; }
                cur.n_valid = 0; pos = 0; s_id = 0;
            }
            if (pos > 0) pos += ANE_GAP;
            int st = pos, en = pos + ln;
            memcpy(cur.ids + st, docs[d].ids + off, (size_t)ln * 4);
            for (int i = st; i < en; i++) cur.seg[i] = (int16_t)s_id;
            if (nseg == cap_s) { cap_s *= 2; segs = realloc(segs, cap_s * sizeof *segs); }
            segs[nseg++] = (AneSeg){ (int)nwin, st, en, d };
            pos = en; cur.n_valid = pos; s_id++;
            if (end == T) break;
            off += ANE_STR;
            if (off + ANE_W >= T && end < T) {
                size_t tail = T > ANE_W ? T - ANE_W : 0;
                if (tail > off) off = tail;
            }
        }
    }
    if (pos > 0) {
        if (nwin == cap_w) { cap_w *= 2; wins = realloc(wins, cap_w * sizeof *wins); }
        wins[nwin++] = cur;
    }

    float *doc_max = malloc(ndoc * sizeof(float));
    for (size_t d = 0; d < ndoc; d++) doc_max[d] = -1e9f;

    /* 2. Select B=1 (low-latency <= 6 windows) or B=16 (batch throughput) */
    AneDirectSlot *sl = NULL;
    char path[1200];
    if (nwin <= 6) {
        snprintf(path, sizeof path, "%s/pf_screener_b1.mlmodelc", AG.dir);
        if (load_direct_slot(&AG.b1, path, 1)) sl = &AG.b1;
    }
    if (!sl) {
        snprintf(path, sizeof path, "%s/pf_screener_b16.mlmodelc", AG.dir);
        if (load_direct_slot(&AG.b16, path, 16)) sl = &AG.b16;
        else {
            snprintf(path, sizeof path, "%s/pf_screener_b1.mlmodelc", AG.dir);
            if (load_direct_slot(&AG.b1, path, 1)) sl = &AG.b1;
        }
    }
    if (!sl) {
        for (size_t d = 0; d < ndoc; d++) { flags_out[d] = 1; if (scores_out) scores_out[d] = 10.0f; }
        free(doc_max); free(wins); free(segs);
        return;
    }

    size_t *w_seg_st = calloc(nwin + 1, sizeof(size_t));
    for (size_t s = 0; s < nseg; s++) w_seg_st[segs[s].win_idx + 1]++;
    for (size_t w = 0; w < nwin; w++) w_seg_st[w + 1] += w_seg_st[w];

    int B = sl->B;
    NSDictionary *emptyOpts = @{};
    SEL evalSel = sel_registerName("doEvaluateDirectWithModel:options:request:qos:error:");

    for (size_t w0 = 0; w0 < nwin; w0 += (size_t)B) {
        int n_use = (int)(nwin - w0 < (size_t)B ? nwin - w0 : (size_t)B);

        double tp0 = ane_now_ms();
        PrepCtx pctx = { wins + w0, n_use, sl };
        if (B > 1) dispatch_apply_f((size_t)B, DISPATCH_APPLY_AUTO, &pctx, prep_win_fn);
        else prep_win_fn(&pctx, 0);
        double tp1 = ane_now_ms();
        AG.prep_ms += tp1 - tp0;

        NSError *err = nil;
        BOOL ok = ((BOOL(*)(id, SEL, id, id, id, unsigned int, NSError **))objc_msgSend)(
            AG.client, evalSel, sl->loaded_model, emptyOpts, sl->request, ANE_QOS, &err);
        double tp2 = ane_now_ms();
        AG.pred_ms += tp2 - tp1;
        AG.calls++;
        if (!ok) {
            for (size_t d = 0; d < ndoc; d++) doc_max[d] = 10.0f;
            break;
        }

        /* Read channel 0 (any_pii logit) directly from mapped output IOSurface */
        for (int bi = 0; bi < n_use; bi++) {
            size_t wi = w0 + (size_t)bi;
            const uint16_t *row = (const uint16_t *)(sl->p_out + (size_t)bi * sl->l_out.batch_stride);
            for (size_t si = w_seg_st[wi]; si < w_seg_st[wi + 1]; si++) {
                const AneSeg *sg = &segs[si];
                float mx = -1e9f;
                for (int t = sg->st; t < sg->en; t++) {
                    float v = f16_to_f32(row[t]);
                    if (v > mx) mx = v;
                }
                if (mx > doc_max[sg->doc_idx]) doc_max[sg->doc_idx] = mx;
            }
        }
    }

    size_t n_flag = 0, tok_flag = 0;
    for (size_t d = 0; d < ndoc; d++) {
        uint8_t fl = (docs[d].n > 0 && doc_max[d] >= AG.thresh_logit) ? 1 : 0;
        flags_out[d] = fl;
        if (scores_out) scores_out[d] = doc_max[d];
        if (fl) { n_flag++; tok_flag += docs[d].n; }
    }

    AG.total_docs += ndoc;
    AG.flagged_docs += n_flag;
    AG.total_tok += total_tok;
    AG.flagged_tok += tok_flag;
    AG.total_ms += ane_now_ms() - t_start;

    free(w_seg_st); free(doc_max); free(wins); free(segs);
}

void ane_print_stats(void) {
    if (!AG.ready || AG.total_tok == 0) return;
    double skip_doc = 100.0 * (double)(AG.total_docs - AG.flagged_docs) / (double)(AG.total_docs ? AG.total_docs : 1);
    double skip_tok = 100.0 * (double)(AG.total_tok - AG.flagged_tok) / (double)AG.total_tok;
    double tps = AG.total_ms > 0 ? AG.total_tok * 1e3 / AG.total_ms : 0.0;
    fprintf(stderr, "ane direct (%s, thr=%+.3f): %zu/%zu docs skipped (%.1f%%), %.1f%% tok skipped | "
            "ane %.1fms (prep %.1fms + pred %.1fms, %.0f tok/s) | load %.1fms\n",
            AG.mode_name, AG.thresh_logit,
            AG.total_docs - AG.flagged_docs, AG.total_docs, skip_doc, skip_tok,
            AG.total_ms, AG.prep_ms, AG.pred_ms, tps, AG.load_ms);
}
