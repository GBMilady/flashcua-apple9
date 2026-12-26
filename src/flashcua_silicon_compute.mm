// flashcua_silicon_compute.mm — Probes 81 & 83 Zero-Contention Apple Silicon Sidecar Compute
//
//   1. BNNSGraph AMX Engine (Probe 83):
//      Compiles dynamic-batch FP16 SwiGLU MIL 1.3 via libBNNS.dylib (0% GPU, 0% ANE!)
//      and enforces the M in [5..15] -> 16 zero-pad rule to dodge the 30.1x L1D-miss cliff.
//   2. Public Metal MPSGraph Bi-Directional ANE/GPU Engine (Probe 81):
//      Zero private AppleNeuralEngine.framework loaded!
//      - target_ane=true  -> optimizationProfile=1 (PowerEfficiency) forces H15 ANE offload
//      - target_ane=false -> allowedComputeDevices=1 & optLevel=0 locks strictly to G15S GPU (0 W ANE)

#import "flashcua_silicon_compute.h"
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#import <objc/message.h>

#include <dlfcn.h>
#include <mach/mach_time.h>
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

@interface NSObject (FcuaANESPI)
+ (instancetype)modelWithMILText:(NSData *)mil weights:(NSDictionary *)weights optionsPlist:(id)opts;
+ (instancetype)inMemoryModelWithDescriptor:(id)desc;
- (NSString *)hexStringIdentifier;
- (BOOL)compileWithQoS:(unsigned int)qos options:(NSDictionary *)opts error:(NSError * __autoreleasing *)err;
- (BOOL)loadWithQoS:(unsigned int)qos options:(NSDictionary *)opts error:(NSError * __autoreleasing *)err;
- (BOOL)unloadWithQoS:(unsigned int)qos error:(NSError * __autoreleasing *)err;
- (BOOL)mapIOSurfacesWithRequest:(id)req cacheInference:(BOOL)cache error:(NSError * __autoreleasing *)err;
- (BOOL)evaluateWithQoS:(unsigned int)qos options:(NSDictionary *)opts request:(id)req error:(NSError * __autoreleasing *)err;
+ (instancetype)objectWithIOSurface:(IOSurfaceRef)surf;
+ (instancetype)requestWithInputs:(NSArray *)ins
                     inputIndices:(NSArray *)inIdx
                          outputs:(NSArray *)outs
                    outputIndices:(NSArray *)outIdx
                    weightsBuffer:(id)wb
                        perfStats:(id)ps
                   procedureIndex:(NSNumber *)pi;
@end

static double sc_now_ms(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * (double)tb.numer / (double)tb.denom * 1e-6;
}

// =============================================================================
// Part 1: Probe 83 — libBNNS.dylib BNNSGraph AMX SwiGLU Sidecar (0% GPU / 0% ANE)
// =============================================================================

struct bg_graph_t { void * data; size_t size; };
struct bg_ctx_t   { void * data; size_t size; };
struct bg_opts_t  { void * data; size_t size; };
struct bg_arg_t   { union { void * data_ptr; }; size_t data_ptr_size; };

struct bnns_api_t {
    void * lib = nullptr;
    bg_opts_t  (*optsMakeDefault)(void) = nullptr;
    void       (*optsDestroy)(bg_opts_t) = nullptr;
    void       (*optsSetSingleThread)(bg_opts_t, bool) = nullptr;
    bg_graph_t (*compileFromFile)(const char *, const char *, bg_opts_t) = nullptr;
    bg_ctx_t   (*ctxMake)(bg_graph_t) = nullptr;
    void       (*ctxDestroy)(bg_ctx_t) = nullptr;
    size_t     (*getArgPos)(bg_graph_t, const char *, const char *) = nullptr;
    size_t     (*ctxGetWsSize)(bg_ctx_t, const char *) = nullptr;
    int        (*ctxSetBatch)(bg_ctx_t, const char *, uint64_t) = nullptr;
    int        (*ctxExecute)(bg_ctx_t, const char *, size_t, bg_arg_t *, size_t, char *) = nullptr;

    bool init() {
        if (lib) return true;
        lib = dlopen("/System/Library/Frameworks/Accelerate.framework/Versions/A/Frameworks/vecLib.framework/Versions/A/libBNNS.dylib", RTLD_LAZY);
        if (!lib) return false;
        optsMakeDefault     = (decltype(optsMakeDefault))dlsym(lib, "BNNSGraphCompileOptionsMakeDefault");
        optsDestroy         = (decltype(optsDestroy))dlsym(lib, "BNNSGraphCompileOptionsDestroy");
        optsSetSingleThread = (decltype(optsSetSingleThread))dlsym(lib, "BNNSGraphCompileOptionsSetTargetSingleThread");
        compileFromFile     = (decltype(compileFromFile))dlsym(lib, "BNNSGraphCompileFromFile_v2");
        ctxMake             = (decltype(ctxMake))dlsym(lib, "BNNSGraphContextMake");
        ctxDestroy          = (decltype(ctxDestroy))dlsym(lib, "BNNSGraphContextDestroy_v2");
        getArgPos           = (decltype(getArgPos))dlsym(lib, "BNNSGraphGetArgumentPosition");
        ctxGetWsSize        = (decltype(ctxGetWsSize))dlsym(lib, "BNNSGraphContextGetWorkspaceSize_v2");
        ctxSetBatch         = (decltype(ctxSetBatch))dlsym(lib, "BNNSGraphContextSetBatchSize_v2");
        ctxExecute          = (decltype(ctxExecute))dlsym(lib, "BNNSGraphContextExecute_v2");
        return optsMakeDefault && optsDestroy && compileFromFile && ctxMake && ctxDestroy &&
               getArgPos && ctxGetWsSize && ctxSetBatch && ctxExecute;
    }
};

struct mil_blob_writer {
    std::vector<uint8_t> buf;
    uint32_t count = 0;
    mil_blob_writer() { buf.resize(64, 0); }

    uint64_t add_f16(const uint16_t * data, size_t n_elems) {
        while (buf.size() % 64 != 0) buf.push_back(0);
        const uint64_t chunk_off = buf.size();
        uint8_t hdr[64] = {};
        const uint32_t sentinel   = 0xDEADBEEFu;
        const uint32_t dtype_fp16 = 1u;
        const uint64_t nbytes     = n_elems * 2;
        const uint64_t data_off   = chunk_off + 64;
        std::memcpy(hdr + 0,  &sentinel,   4);
        std::memcpy(hdr + 4,  &dtype_fp16, 4);
        std::memcpy(hdr + 8,  &nbytes,     8);
        std::memcpy(hdr + 16, &data_off,   8);
        buf.insert(buf.end(), hdr, hdr + 64);
        const uint8_t * bytes = (const uint8_t *)data;
        buf.insert(buf.end(), bytes, bytes + nbytes);
        count++;
        return chunk_off;
    }

    bool write(const std::string & path) {
        const uint32_t ver = 2u;
        std::memcpy(buf.data() + 0, &count, 4);
        std::memcpy(buf.data() + 4, &ver,   4);
        FILE * f = std::fopen(path.c_str(), "wb");
        if (!f) return false;
        const bool ok = (std::fwrite(buf.data(), 1, buf.size(), f) == buf.size());
        std::fclose(f);
        return ok;
    }
};

struct fcua_bnns_swiglu {
    bnns_api_t        api;
    bg_graph_t        graph     = { nullptr, 0 };
    bg_ctx_t          ctx       = { nullptr, 0 };
    int               d_model   = 0;
    int               d_hidden  = 0;
    int               cur_batch = 0;
    size_t            pos_x     = 0;
    size_t            pos_y     = 1;
    size_t            ws_size   = 0;
    std::vector<char> workspace;
    std::vector<uint16_t> pad_x;
    std::vector<uint16_t> pad_y;
};

extern "C" fcua_bnns_swiglu * fcua_bnns_swiglu_create(
    int              d_model,
    int              d_hidden,
    const uint16_t * w_gate_f16,
    const uint16_t * w_up_f16,
    const uint16_t * w_down_f16,
    bool             single_thread
) {
    if (d_model <= 0 || d_hidden <= 0 || !w_gate_f16 || !w_up_f16 || !w_down_f16) return nullptr;
    auto * s = new fcua_bnns_swiglu();
    if (!s->api.init()) { delete s; return nullptr; }

    char tmpl[] = "/tmp/fcua_bnns_XXXXXX";
    char * dir = mkdtemp(tmpl);
    if (!dir) { delete s; return nullptr; }
    std::string blob_path = std::string(dir) + "/weights.bin";
    std::string mil_path  = std::string(dir) + "/swiglu.mil";

    mil_blob_writer bw;
    uint64_t o_wg = bw.add_f16(w_gate_f16, (size_t)d_model  * (size_t)d_hidden);
    uint64_t o_wu = bw.add_f16(w_up_f16,   (size_t)d_model  * (size_t)d_hidden);
    uint64_t o_wd = bw.add_f16(w_down_f16, (size_t)d_hidden * (size_t)d_model);
    if (!bw.write(blob_path)) {
        unlink(blob_path.c_str()); rmdir(dir); delete s; return nullptr;
    }

    const std::string Ds = std::to_string(d_model);
    const std::string Hs = std::to_string(d_hidden);
    std::string mil =
        "program(1.3)\n{\n func main<ios16>(tensor<fp16,[?," + Ds + "]> x) {\n"
        "  tensor<fp16,[" + Ds + "," + Hs + "]> Wg = const()[name=string(\"Wg\"), val=tensor<fp16,[" + Ds + "," + Hs + "]>(BLOBFILE(path=string(\"" + blob_path + "\"), offset=uint64(" + std::to_string(o_wg) + ")))];\n"
        "  tensor<fp16,[" + Ds + "," + Hs + "]> Wu = const()[name=string(\"Wu\"), val=tensor<fp16,[" + Ds + "," + Hs + "]>(BLOBFILE(path=string(\"" + blob_path + "\"), offset=uint64(" + std::to_string(o_wu) + ")))];\n"
        "  tensor<fp16,[" + Hs + "," + Ds + "]> Wd = const()[name=string(\"Wd\"), val=tensor<fp16,[" + Hs + "," + Ds + "]>(BLOBFILE(path=string(\"" + blob_path + "\"), offset=uint64(" + std::to_string(o_wd) + ")))];\n"
        "  bool f = const()[name=string(\"f\"), val=bool(false)];\n"
        "  tensor<fp16,[?," + Hs + "]> g0 = matmul(transpose_x=f, transpose_y=f, x=x, y=Wg)[name=string(\"mg\")];\n"
        "  tensor<fp16,[?," + Hs + "]> g1 = silu(x=g0)[name=string(\"sg\")];\n"
        "  tensor<fp16,[?," + Hs + "]> u0 = matmul(transpose_x=f, transpose_y=f, x=x, y=Wu)[name=string(\"mu\")];\n"
        "  tensor<fp16,[?," + Hs + "]> h0 = mul(x=g1, y=u0)[name=string(\"mh\")];\n"
        "  tensor<fp16,[?," + Ds + "]> y  = matmul(transpose_x=f, transpose_y=f, x=h0, y=Wd)[name=string(\"md\")];\n"
        " } -> (y);\n}\n";

    FILE * mf = std::fopen(mil_path.c_str(), "w");
    if (!mf) {
        unlink(blob_path.c_str()); rmdir(dir); delete s; return nullptr;
    }
    std::fwrite(mil.data(), 1, mil.size(), mf);
    std::fclose(mf);

    bg_opts_t opts = s->api.optsMakeDefault();
    if (s->api.optsSetSingleThread) s->api.optsSetSingleThread(opts, single_thread);
    s->graph = s->api.compileFromFile(mil_path.c_str(), "main", opts);
    s->api.optsDestroy(opts);

    // Compiled IR embeds all weights in s->graph.data; clean up temp dir immediately!
    unlink(mil_path.c_str());
    unlink(blob_path.c_str());
    rmdir(dir);

    if (!s->graph.data || s->graph.size == 0) {
        delete s;
        return nullptr;
    }
    s->ctx = s->api.ctxMake(s->graph);
    if (!s->ctx.data) {
        std::free(s->graph.data);
        delete s;
        return nullptr;
    }
    s->d_model  = d_model;
    s->d_hidden = d_hidden;
    s->pos_x    = s->api.getArgPos(s->graph, "main", "x");
    s->pos_y    = s->api.getArgPos(s->graph, "main", "y");
    return s;
}

extern "C" void fcua_bnns_swiglu_destroy(fcua_bnns_swiglu * ctx) {
    if (!ctx) return;
    if (ctx->ctx.data && ctx->api.ctxDestroy) ctx->api.ctxDestroy(ctx->ctx);
    if (ctx->graph.data) std::free(ctx->graph.data);
    delete ctx;
}

extern "C" int fcua_bnns_swiglu_eval(
    fcua_bnns_swiglu * ctx,
    int                batch_m,
    const uint16_t *   x_f16,
    uint16_t *         y_f16,
    bool               auto_pad_m5_15,
    int *              out_exec_m,
    double *           out_elapsed_ms
) {
    if (out_exec_m) *out_exec_m = 0;
    if (out_elapsed_ms) *out_elapsed_ms = 0.0;
    if (!ctx || batch_m <= 0 || !x_f16 || !y_f16) return -1;

    // Probe 83 silicon law: M in [5..15] falls into an unblocked row-by-row AMX-repack cliff
    // (30.1x L1D misses, 2.8x-5.0x slower!). Zero-padding M -> 16 snaps directly to the 32-row AMX tile!
    const int exec_m = (auto_pad_m5_15 && batch_m >= 5 && batch_m <= 15) ? 16 : batch_m;
    if (out_exec_m) *out_exec_m = exec_m;

    const double t0 = sc_now_ms();
    if (ctx->cur_batch != exec_m) {
        if (ctx->api.ctxSetBatch(ctx->ctx, "main", (uint64_t)exec_m) != 0) return -2;
        ctx->cur_batch = exec_m;
        ctx->ws_size = ctx->api.ctxGetWsSize(ctx->ctx, "main");
        if (ctx->workspace.size() < ctx->ws_size + 64) {
            ctx->workspace.assign(ctx->ws_size + 64, 0);
        }
    }

    const size_t real_elems = (size_t)batch_m * (size_t)ctx->d_model;
    const size_t exec_elems = (size_t)exec_m  * (size_t)ctx->d_model;
    const uint16_t * in_ptr = x_f16;
    uint16_t * out_ptr      = y_f16;

    if (exec_m != batch_m) {
        if (ctx->pad_x.size() < exec_elems) ctx->pad_x.resize(exec_elems);
        if (ctx->pad_y.size() < exec_elems) ctx->pad_y.resize(exec_elems);
        std::memcpy(ctx->pad_x.data(), x_f16, real_elems * sizeof(uint16_t));
        std::memset(ctx->pad_x.data() + real_elems, 0, (exec_elems - real_elems) * sizeof(uint16_t));
        in_ptr  = ctx->pad_x.data();
        out_ptr = ctx->pad_y.data();
    }

    bg_arg_t args[2] = {};
    args[ctx->pos_x].data_ptr      = (void *)in_ptr;
    args[ctx->pos_x].data_ptr_size = exec_elems * sizeof(uint16_t);
    args[ctx->pos_y].data_ptr      = (void *)out_ptr;
    args[ctx->pos_y].data_ptr_size = exec_elems * sizeof(uint16_t);

    int rc = ctx->api.ctxExecute(ctx->ctx, "main", 2, args, ctx->ws_size, ctx->workspace.data());
    if (rc == 0 && exec_m != batch_m) {
        std::memcpy(y_f16, ctx->pad_y.data(), real_elems * sizeof(uint16_t));
    }
    if (out_elapsed_ms) *out_elapsed_ms = sc_now_ms() - t0;
    return rc;
}

// =============================================================================
// Part 2: Probe 81 — Public Metal MPSGraph Bi-Directional H15 ANE / G15S GPU
// =============================================================================

struct fcua_mps_swiglu {
    id<MTLDevice>         device   = nil;
    id<MTLCommandQueue>   queue    = nil;
    MPSGraphExecutable *  exe      = nil;
    id<MTLBuffer>         buf_x    = nil;
    id<MTLBuffer>         buf_y    = nil;
    MPSGraphTensorData *  td_x     = nil;
    MPSGraphTensorData *  td_y     = nil;
    int                   batch_m  = 0;
    int                   d_model  = 0;
    bool                  target_ane = false;
};

extern "C" fcua_mps_swiglu * fcua_mps_swiglu_create(
    int              batch_m,
    int              d_model,
    int              d_hidden,
    const uint16_t * w_gate_f16,
    const uint16_t * w_up_f16,
    const uint16_t * w_down_f16,
    bool             target_ane
) {
    if (batch_m <= 0 || d_model <= 0 || d_hidden <= 0 || !w_gate_f16 || !w_up_f16 || !w_down_f16) return nullptr;
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return nullptr;
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) return nullptr;

        MPSGraph * graph = [MPSGraph new];
        MPSGraphTensor * tX = [graph placeholderWithShape:@[@(batch_m), @(d_model)]
                                                 dataType:MPSDataTypeFloat16
                                                     name:@"x"];
        NSData * dWg = [NSData dataWithBytes:w_gate_f16 length:(size_t)d_model  * (size_t)d_hidden * 2];
        NSData * dWu = [NSData dataWithBytes:w_up_f16   length:(size_t)d_model  * (size_t)d_hidden * 2];
        NSData * dWd = [NSData dataWithBytes:w_down_f16 length:(size_t)d_hidden * (size_t)d_model  * 2];
        MPSGraphTensor * tWg = [graph constantWithData:dWg shape:@[@(d_model),  @(d_hidden)] dataType:MPSDataTypeFloat16];
        MPSGraphTensor * tWu = [graph constantWithData:dWu shape:@[@(d_model),  @(d_hidden)] dataType:MPSDataTypeFloat16];
        MPSGraphTensor * tWd = [graph constantWithData:dWd shape:@[@(d_hidden), @(d_model)]  dataType:MPSDataTypeFloat16];

        MPSGraphTensor * g0  = [graph matrixMultiplicationWithPrimaryTensor:tX secondaryTensor:tWg name:@"mg"];
        MPSGraphTensor * sig = [graph sigmoidWithTensor:g0 name:@"sig"];
        MPSGraphTensor * g1  = [graph multiplicationWithPrimaryTensor:g0 secondaryTensor:sig name:@"silu"];
        MPSGraphTensor * u0  = [graph matrixMultiplicationWithPrimaryTensor:tX secondaryTensor:tWu name:@"mu"];
        MPSGraphTensor * h0  = [graph multiplicationWithPrimaryTensor:g1 secondaryTensor:u0 name:@"mh"];
        MPSGraphTensor * tY  = [graph matrixMultiplicationWithPrimaryTensor:h0 secondaryTensor:tWd name:@"md"];

        MPSGraphCompilationDescriptor * cd = [MPSGraphCompilationDescriptor new];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        if (target_ane) {
            // Probe 81: 100% public PowerEfficiency profile steers FP16 SwiGLU (even M=64!) onto physical H15 ANE!
            cd.optimizationLevel   = MPSGraphOptimizationLevel1;
            cd.optimizationProfile = MPSGraphOptimizationProfilePowerEfficiency;
        } else {
            // Probe 81: Lock strictly to G15S GPU (0.00 W ANE) so large graphs never collide with explicit ANE workers!
            cd.optimizationLevel   = MPSGraphOptimizationLevel0;
            cd.optimizationProfile = MPSGraphOptimizationProfilePerformance;
            SEL setAllowed = NSSelectorFromString(@"setAllowedComputeDevices:");
            if ([cd respondsToSelector:setAllowed]) {
                ((void(*)(id, SEL, NSUInteger))objc_msgSend)(cd, setAllowed, (NSUInteger)1); // 1 = GPU only
            }
        }
#pragma clang diagnostic pop

        MPSGraphDevice * mpsDev = [MPSGraphDevice deviceWithMTLDevice:dev];
        NSDictionary<MPSGraphTensor *, MPSGraphShapedType *> * feeds = @{
            tX: [[MPSGraphShapedType alloc] initWithShape:@[@(batch_m), @(d_model)] dataType:MPSDataTypeFloat16]
        };
        MPSGraphExecutable * exe = [graph compileWithDevice:mpsDev
                                                      feeds:feeds
                                              targetTensors:@[tY]
                                           targetOperations:nil
                                      compilationDescriptor:cd];
        if (!exe) return nullptr;

        const size_t io_bytes = (size_t)batch_m * (size_t)d_model * sizeof(uint16_t);
        id<MTLBuffer> bx = [dev newBufferWithLength:io_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> by = [dev newBufferWithLength:io_bytes options:MTLResourceStorageModeShared];
        if (!bx || !by) return nullptr;

        auto * ctx = new fcua_mps_swiglu();
        ctx->device     = dev;
        ctx->queue      = q;
        ctx->exe        = exe;
        ctx->buf_x      = bx;
        ctx->buf_y      = by;
        ctx->td_x       = [[MPSGraphTensorData alloc] initWithMTLBuffer:bx shape:@[@(batch_m), @(d_model)] dataType:MPSDataTypeFloat16];
        ctx->td_y       = [[MPSGraphTensorData alloc] initWithMTLBuffer:by shape:@[@(batch_m), @(d_model)] dataType:MPSDataTypeFloat16];
        ctx->batch_m    = batch_m;
        ctx->d_model    = d_model;
        ctx->target_ane = target_ane;
        return ctx;
    }
}

extern "C" void fcua_mps_swiglu_destroy(fcua_mps_swiglu * ctx) {
    if (!ctx) return;
    @autoreleasepool {
        ctx->td_x   = nil;
        ctx->td_y   = nil;
        ctx->buf_x  = nil;
        ctx->buf_y  = nil;
        ctx->exe    = nil;
        ctx->queue  = nil;
        ctx->device = nil;
    }
    delete ctx;
}

extern "C" int fcua_mps_swiglu_eval(
    fcua_mps_swiglu * ctx,
    const uint16_t *  x_f16,
    uint16_t *        y_f16,
    double *          out_elapsed_ms
) {
    if (out_elapsed_ms) *out_elapsed_ms = 0.0;
    if (!ctx || !ctx->exe || !x_f16 || !y_f16) return -1;
    @autoreleasepool {
        const size_t io_bytes = (size_t)ctx->batch_m * (size_t)ctx->d_model * sizeof(uint16_t);
        std::memcpy([ctx->buf_x contents], x_f16, io_bytes);

        const double t0 = sc_now_ms();
        NSArray<MPSGraphTensorData *> * out = [ctx->exe runWithMTLCommandQueue:ctx->queue
                                                                   inputsArray:@[ctx->td_x]
                                                                  resultsArray:@[ctx->td_y]
                                                           executionDescriptor:nil];
        const double dt = sc_now_ms() - t0;
        if (out_elapsed_ms) *out_elapsed_ms = dt;
        if (!out || out.count == 0) return -2;

        std::memcpy(y_f16, [ctx->buf_y contents], io_bytes);
        return 0;
    }
}

// =============================================================================
// Part 3: Probe 105 — Zero-Copy MSR17 (RGhA FP16) -> H15 ANE Direct Vision Backbone
// =============================================================================

typedef int (*fn_sc_iosa_create_t)(CFAllocatorRef, CFDictionaryRef, void **);
typedef int (*fn_sc_iosa_transform_t)(void *, IOSurfaceRef, IOSurfaceRef, CFDictionaryRef, void *, void *, void *, void *);

struct fcua_sc_iosa_rects {
    uint64_t src_x, src_y; // 16.16 fixed-point
    uint64_t src_w, src_h; // 16.16 fixed-point
    uint32_t dst_x, dst_y; // integer px
    uint32_t dst_w, dst_h; // integer px
};
static_assert(sizeof(fcua_sc_iosa_rects) == 48, "IOSATransformRects must be 48 bytes");

static std::vector<uint16_t> make_ane_f16_weights(size_t n, uint32_t seed, float scale) {
    std::vector<uint16_t> out(n);
    uint32_t x = seed;
    for (size_t i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        float v = ((float)(x >> 16) / 32768.0f - 1.0f) * scale;
        __fp16 h = (__fp16)v;
        std::memcpy(&out[i], &h, 2);
    }
    return out;
}

static IOSurfaceRef make_ane_raw_surface(size_t nbytes) {
    return IOSurfaceCreate((__bridge CFDictionaryRef)@{
        (id)kIOSurfaceWidth: @(nbytes),
        (id)kIOSurfaceHeight: @1,
        (id)kIOSurfaceBytesPerElement: @1,
        (id)kIOSurfaceBytesPerRow: @(nbytes),
        (id)kIOSurfaceAllocSize: @(nbytes),
        (id)kIOSurfacePixelFormat: @0,
    });
}

struct fcua_ane_vision {
    void *                 iosa_lib     = nullptr;
    fn_sc_iosa_transform_t fn_transform = nullptr;
    void *                 accel        = nullptr;
    void *                 ane_lib      = nullptr;
    id                     ane_model    = nil;
    id                     ane_req      = nil;
    NSString *             tmp_dir      = nil;
    CVPixelBufferRef       rgha_pb      = nullptr;
    IOSurfaceRef           rgha_surf    = nullptr;
    IOSurfaceRef           fallback_in  = nullptr;
    IOSurfaceRef           ane_out_surf = nullptr;
    bool                   zero_copy    = false;
    int                    vw           = 256;
    int                    vh           = 256;
    int                    out_dim      = 1024;
};

extern "C" fcua_ane_vision * fcua_ane_vision_create(int vw, int vh, int out_dim) {
    if (vw <= 0) vw = 256;
    if (vh <= 0) vh = 256;
    if (out_dim <= 0) out_dim = 1024;
    // Spatial dims must be multiples of 16 for 4x stride-2 downsampling; out_dim multiple of 32 (64B ANE row law!)
    vw = std::max(64, ((vw + 15) / 16) * 16);
    vh = std::max(64, ((vh + 15) / 16) * 16);
    out_dim = std::max(32, ((out_dim + 31) / 32) * 32);

    @autoreleasepool {
        void * iosa = dlopen("/System/Library/PrivateFrameworks/IOSurfaceAccelerator.framework/IOSurfaceAccelerator", RTLD_LAZY);
        void * ane  = dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_LAZY);
        if (!iosa || !ane) {
            if (iosa) dlclose(iosa);
            if (ane)  dlclose(ane);
            return nullptr;
        }
        auto fn_create    = (fn_sc_iosa_create_t)dlsym(iosa, "IOSurfaceAcceleratorCreate");
        auto fn_transform = (fn_sc_iosa_transform_t)dlsym(iosa, "IOSurfaceAcceleratorTransformSurface");
        void * accel = nullptr;
        if (!fn_create || !fn_transform || fn_create(kCFAllocatorDefault, nullptr, &accel) != 0 || !accel) {
            dlclose(iosa); dlclose(ane);
            return nullptr;
        }

        Class cD = NSClassFromString(@"_ANEInMemoryModelDescriptor");
        Class cM = NSClassFromString(@"_ANEInMemoryModel");
        Class cR = NSClassFromString(@"_ANERequest");
        Class cS = NSClassFromString(@"_ANEIOSurfaceObject");
        if (!cD || !cM || !cR || !cS) {
            CFRelease((CFTypeRef)accel); dlclose(iosa); dlclose(ane);
            return nullptr;
        }

        // Allocate RGhA FP16 handoff surface strictly via CVPixelBufferCreate (Probe 95/107 HTPC safety law!)
        CVPixelBufferRef rgha_pb = nullptr;
        NSDictionary * pbAttrs = @{ (id)kCVPixelBufferIOSurfacePropertiesKey: @{} };
        if (CVPixelBufferCreate(kCFAllocatorDefault, vw, vh, kCVPixelFormatType_64RGBAHalf,
                                (__bridge CFDictionaryRef)pbAttrs, &rgha_pb) != kCVReturnSuccess || !rgha_pb) {
            CFRelease((CFTypeRef)accel); dlclose(iosa); dlclose(ane);
            return nullptr;
        }
        IOSurfaceRef rgha_surf = CVPixelBufferGetIOSurface(rgha_pb);

        // Deterministic 5-layer Conv2D + ReLU + GlobalAvgPool + 1x1 projection vision backbone (646k params @ 1024-dim)
        mil_blob_writer bw;
        auto w1 = make_ane_f16_weights(32 * 4 * 3 * 3,              101, 0.25f);
        auto w2 = make_ane_f16_weights(64 * 32 * 3 * 3,             202, 0.12f);
        auto w3 = make_ane_f16_weights(128 * 64 * 3 * 3,            303, 0.08f);
        auto w4 = make_ane_f16_weights(256 * 128 * 3 * 3,           404, 0.05f);
        auto w5 = make_ane_f16_weights((size_t)out_dim * 256 * 1 * 1, 505, 0.05f);
        uint64_t o1 = bw.add_f16(w1.data(), w1.size());
        uint64_t o2 = bw.add_f16(w2.data(), w2.size());
        uint64_t o3 = bw.add_f16(w3.data(), w3.size());
        uint64_t o4 = bw.add_f16(w4.data(), w4.size());
        uint64_t o5 = bw.add_f16(w5.data(), w5.size());
        const uint32_t ver = 2u;
        std::memcpy(bw.buf.data() + 0, &bw.count, 4);
        std::memcpy(bw.buf.data() + 4, &ver, 4);
        NSData * mw = [NSData dataWithBytes:bw.buf.data() length:bw.buf.size()];

        const int w_raw = vw * 4;
        const int h1 = vh / 2,  w1s = vw / 2;
        const int h2 = vh / 4,  w2s = vw / 4;
        const int h3 = vh / 8,  w3s = vw / 8;
        const int h4 = vh / 16, w4s = vw / 16;

        // Probe 105 zero-copy layout: map RGhA IOSurface directly as [1, 1, vh, vw*4] FP16 -> on-chip reshape+transpose!
        NSString * mil = [NSString stringWithFormat:
            @"program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}})]\n{\n"
            "  func main<ios16>(tensor<fp16, [1, 1, %d, %d]> x_raw) {\n"
            "    tensor<int32, [4]> sh_in = const()[name=string(\"sh_in\"), val=tensor<int32, [4]>([1, %d, %d, 4])];\n"
            "    tensor<int32, [4]> pm_in = const()[name=string(\"pm_in\"), val=tensor<int32, [4]>([0, 3, 1, 2])];\n"
            "    tensor<fp16, [1, %d, %d, 4]> x_hwc = reshape(shape=sh_in, x=x_raw)[name=string(\"rs_in\")];\n"
            "    tensor<fp16, [1, 4, %d, %d]> x = transpose(perm=pm_in, x=x_hwc)[name=string(\"tr_in\")];\n"
            "    string pt = const()[name=string(\"pt\"), val=string(\"same\")];\n"
            "    string pv = const()[name=string(\"pv\"), val=string(\"valid\")];\n"
            "    tensor<int32, [4]> pd0 = const()[name=string(\"pd0\"), val=tensor<int32, [4]>([0, 0, 0, 0])];\n"
            "    tensor<int32, [2]> st2 = const()[name=string(\"st2\"), val=tensor<int32, [2]>([2, 2])];\n"
            "    tensor<int32, [2]> st1 = const()[name=string(\"st1\"), val=tensor<int32, [2]>([1, 1])];\n"
            "    tensor<int32, [2]> dl1 = const()[name=string(\"dl1\"), val=tensor<int32, [2]>([1, 1])];\n"
            "    int32 gr1 = const()[name=string(\"gr1\"), val=int32(1)];\n"
            "    tensor<fp16, [32, 4, 3, 3]> w1 = const()[name=string(\"w1\"), val=tensor<fp16, [32, 4, 3, 3]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(%llu)))];\n"
            "    tensor<fp16, [64, 32, 3, 3]> w2 = const()[name=string(\"w2\"), val=tensor<fp16, [64, 32, 3, 3]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(%llu)))];\n"
            "    tensor<fp16, [128, 64, 3, 3]> w3 = const()[name=string(\"w3\"), val=tensor<fp16, [128, 64, 3, 3]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(%llu)))];\n"
            "    tensor<fp16, [256, 128, 3, 3]> w4 = const()[name=string(\"w4\"), val=tensor<fp16, [256, 128, 3, 3]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(%llu)))];\n"
            "    tensor<fp16, [%d, 256, 1, 1]> w5 = const()[name=string(\"w5\"), val=tensor<fp16, [%d, 256, 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(%llu)))];\n"
            "    tensor<fp16, [1, 32, %d, %d]> c1 = conv(dilations=dl1, groups=gr1, pad=pd0, pad_type=pt, strides=st2, weight=w1, x=x)[name=string(\"c1\")];\n"
            "    tensor<fp16, [1, 32, %d, %d]> r1 = relu(x=c1)[name=string(\"r1\")];\n"
            "    tensor<fp16, [1, 64, %d, %d]> c2 = conv(dilations=dl1, groups=gr1, pad=pd0, pad_type=pt, strides=st2, weight=w2, x=r1)[name=string(\"c2\")];\n"
            "    tensor<fp16, [1, 64, %d, %d]> r2 = relu(x=c2)[name=string(\"r2\")];\n"
            "    tensor<fp16, [1, 128, %d, %d]> c3 = conv(dilations=dl1, groups=gr1, pad=pd0, pad_type=pt, strides=st2, weight=w3, x=r2)[name=string(\"c3\")];\n"
            "    tensor<fp16, [1, 128, %d, %d]> r3 = relu(x=c3)[name=string(\"r3\")];\n"
            "    tensor<fp16, [1, 256, %d, %d]> c4 = conv(dilations=dl1, groups=gr1, pad=pd0, pad_type=pt, strides=st2, weight=w4, x=r3)[name=string(\"c4\")];\n"
            "    tensor<fp16, [1, 256, %d, %d]> r4 = relu(x=c4)[name=string(\"r4\")];\n"
            "    tensor<int32, [2]> axes = const()[name=string(\"ax\"), val=tensor<int32, [2]>([2, 3])];\n"
            "    bool kd = const()[name=string(\"kd\"), val=bool(true)];\n"
            "    tensor<fp16, [1, 256, 1, 1]> pool = reduce_mean(axes=axes, keep_dims=kd, x=r4)[name=string(\"gap\")];\n"
            "    tensor<fp16, [1, %d, 1, 1]> fc = conv(dilations=dl1, groups=gr1, pad=pd0, pad_type=pv, strides=st1, weight=w5, x=pool)[name=string(\"fc\")];\n"
            "    tensor<int32, [4]> sh_out = const()[name=string(\"sh_out\"), val=tensor<int32, [4]>([1, 1, 1, %d])];\n"
            "    tensor<fp16, [1, 1, 1, %d]> logits = reshape(shape=sh_out, x=fc)[name=string(\"rs_out\")];\n"
            "  } -> (logits);\n}\n",
            vh, w_raw, vh, vw, vh, vw, vh, vw,
            o1, o2, o3, o4, out_dim, out_dim, o5,
            h1, w1s, h1, w1s, h2, w2s, h2, w2s, h3, w3s, h3, w3s, h4, w4s, h4, w4s,
            out_dim, out_dim, out_dim];

        NSData * milData = [mil dataUsingEncoding:NSUTF8StringEncoding];
        id desc = [cD modelWithMILText:milData
                               weights:@{ @"@model_path/weights/weight.bin": @{ @"offset": @0, @"data": mw } }
                          optionsPlist:nil];
        id model = desc ? [cM inMemoryModelWithDescriptor:desc] : nil;
        if (!model) {
            CVPixelBufferRelease(rgha_pb); CFRelease((CFTypeRef)accel); dlclose(iosa); dlclose(ane);
            return nullptr;
        }

        NSString * hex = [model hexStringIdentifier];
        NSString * tmpDir = [NSTemporaryDirectory() stringByAppendingPathComponent:hex];
        [[NSFileManager defaultManager] createDirectoryAtPath:[tmpDir stringByAppendingPathComponent:@"weights"]
                                  withIntermediateDirectories:YES attributes:nil error:nil];
        [milData writeToFile:[tmpDir stringByAppendingPathComponent:@"model.mil"] atomically:YES];
        [mw writeToFile:[tmpDir stringByAppendingPathComponent:@"weights/weight.bin"] atomically:YES];

        NSError * err = nil;
        BOOL cOk = [model compileWithQoS:21u options:@{} error:&err];
        BOOL lOk = cOk && [model loadWithQoS:21u options:@{} error:&err];
        if (!lOk) {
            [[NSFileManager defaultManager] removeItemAtPath:tmpDir error:nil];
            CVPixelBufferRelease(rgha_pb); CFRelease((CFTypeRef)accel); dlclose(iosa); dlclose(ane);
            return nullptr;
        }

        IOSurfaceRef aneOut = make_ane_raw_surface((size_t)out_dim * 2);
        IOSurfaceRef fallbackIn = nullptr;
        bool zeroCopy = false;

        id oIn  = [cS objectWithIOSurface:rgha_surf];
        id oOut = [cS objectWithIOSurface:aneOut];
        id req  = [cR requestWithInputs:@[oIn] inputIndices:@[@0]
                                outputs:@[oOut] outputIndices:@[@0]
                          weightsBuffer:nil perfStats:nil procedureIndex:@0];

        BOOL mapOk = NO;
        if ([model respondsToSelector:@selector(mapIOSurfacesWithRequest:cacheInference:error:)]) {
            mapOk = [model mapIOSurfacesWithRequest:req cacheInference:YES error:&err];
        }
        if (mapOk) {
            zeroCopy = true;
        } else {
            fallbackIn = make_ane_raw_surface((size_t)vh * (size_t)w_raw * 2);
            oIn = [cS objectWithIOSurface:fallbackIn];
            req = [cR requestWithInputs:@[oIn] inputIndices:@[@0]
                                outputs:@[oOut] outputIndices:@[@0]
                          weightsBuffer:nil perfStats:nil procedureIndex:@0];
            if ([model respondsToSelector:@selector(mapIOSurfacesWithRequest:cacheInference:error:)]) {
                (void)[model mapIOSurfacesWithRequest:req cacheInference:YES error:&err];
            }
        }

        auto * ctx = new fcua_ane_vision();
        ctx->iosa_lib     = iosa;
        ctx->fn_transform = fn_transform;
        ctx->accel        = accel;
        ctx->ane_lib      = ane;
        ctx->ane_model    = model;
        ctx->ane_req      = req;
        ctx->tmp_dir      = tmpDir;
        ctx->rgha_pb      = rgha_pb;
        ctx->rgha_surf    = rgha_surf;
        ctx->fallback_in  = fallbackIn;
        ctx->ane_out_surf = aneOut;
        ctx->zero_copy    = zeroCopy;
        ctx->vw           = vw;
        ctx->vh           = vh;
        ctx->out_dim      = out_dim;
        return ctx;
    }
}

extern "C" void fcua_ane_vision_destroy(fcua_ane_vision * ctx) {
    if (!ctx) return;
    @autoreleasepool {
        if (ctx->ane_model) {
            NSError * err = nil;
            [ctx->ane_model unloadWithQoS:21u error:&err];
        }
        if (ctx->tmp_dir) {
            [[NSFileManager defaultManager] removeItemAtPath:ctx->tmp_dir error:nil];
        }
        ctx->ane_req   = nil;
        ctx->ane_model = nil;
        ctx->tmp_dir   = nil;
    }
    if (ctx->ane_out_surf) CFRelease(ctx->ane_out_surf);
    if (ctx->fallback_in)  CFRelease(ctx->fallback_in);
    if (ctx->rgha_pb)      CVPixelBufferRelease(ctx->rgha_pb);
    if (ctx->accel)        CFRelease((CFTypeRef)ctx->accel);
    if (ctx->ane_lib)      dlclose(ctx->ane_lib);
    if (ctx->iosa_lib)     dlclose(ctx->iosa_lib);
    delete ctx;
}

extern "C" bool fcua_ane_vision_is_zero_copy(const fcua_ane_vision * ctx) {
    return ctx ? ctx->zero_copy : false;
}

extern "C" int fcua_ane_vision_out_dim(const fcua_ane_vision * ctx) {
    return ctx ? ctx->out_dim : 0;
}

extern "C" int fcua_ane_vision_eval_surface(
    fcua_ane_vision * ctx,
    IOSurfaceRef      src_bgra_surface,
    int               crop_x,
    int               crop_y,
    int               crop_w,
    int               crop_h,
    float *           out_vec,
    int               out_len,
    double *          out_msr_ms,
    double *          out_ane_ms
) {
    if (out_msr_ms) *out_msr_ms = 0.0;
    if (out_ane_ms) *out_ane_ms = 0.0;
    if (!ctx || !src_bgra_surface || !ctx->ane_model || !ctx->ane_req) return -1;

    @autoreleasepool {
        const int sw = (int)IOSurfaceGetWidth(src_bgra_surface);
        const int sh = (int)IOSurfaceGetHeight(src_bgra_surface);
        if (sw <= 0 || sh <= 0) return -2;

        fcua_sc_iosa_rects rects = {};
        fcua_sc_iosa_rects * prects = nullptr;
        if (crop_w >= 32 && crop_h >= 32 && (crop_w < sw || crop_h < sh)) {
            int cx = std::clamp(crop_x, 0, std::max(0, sw - 32));
            int cy = std::clamp(crop_y, 0, std::max(0, sh - 32));
            int cw = std::clamp(crop_w, 32, sw - cx);
            int ch = std::clamp(crop_h, 32, sh - cy);
            rects.src_x = ((uint64_t)(uint32_t)cx) << 16;
            rects.src_y = ((uint64_t)(uint32_t)cy) << 16;
            rects.src_w = ((uint64_t)(uint32_t)cw) << 16;
            rects.src_h = ((uint64_t)(uint32_t)ch) << 16;
            rects.dst_x = 0;
            rects.dst_y = 0;
            rects.dst_w = (uint32_t)ctx->vw;
            rects.dst_h = (uint32_t)ctx->vh;
            prects = &rects;
        }

        // Stage 1: MSR17 hardware crop + resize -> RGhA FP16 IOSurface (0% CPU, 0% GPU!)
        const double t0 = sc_now_ms();
        int kr = ctx->fn_transform(ctx->accel, src_bgra_surface, ctx->rgha_surf,
                                   (__bridge CFDictionaryRef)@{ @"ForceMaxSpeed": @YES },
                                   prects, nullptr, nullptr, nullptr);
        const double t1 = sc_now_ms();
        if (out_msr_ms) *out_msr_ms = t1 - t0;
        if (kr != 0) return kr;

        if (!ctx->zero_copy && ctx->fallback_in) {
            IOSurfaceLock(ctx->rgha_surf, kIOSurfaceLockReadOnly, nullptr);
            IOSurfaceLock(ctx->fallback_in, 0, nullptr);
            const uint8_t * s = (const uint8_t *)IOSurfaceGetBaseAddress(ctx->rgha_surf);
            size_t sbpr = IOSurfaceGetBytesPerRow(ctx->rgha_surf);
            uint8_t * d = (uint8_t *)IOSurfaceGetBaseAddress(ctx->fallback_in);
            const size_t row_b = (size_t)ctx->vw * 8;
            for (int y = 0; y < ctx->vh; ++y) std::memcpy(d + (size_t)y * row_b, s + (size_t)y * sbpr, row_b);
            IOSurfaceUnlock(ctx->fallback_in, 0, nullptr);
            IOSurfaceUnlock(ctx->rgha_surf, kIOSurfaceLockReadOnly, nullptr);
        }

        // Stage 2: H15 ANE Cached zero-copy 5-layer Conv2D evaluation (0% CPU, 0% GPU!)
        NSError * err = nil;
        const double t2 = sc_now_ms();
        BOOL ok = [ctx->ane_model evaluateWithQoS:21u options:@{} request:ctx->ane_req error:&err];
        const double t3 = sc_now_ms();
        if (out_ane_ms) *out_ane_ms = t3 - t2;
        if (!ok) return -3;

        if (out_vec && out_len > 0) {
            const int n = std::min(out_len, ctx->out_dim);
            IOSurfaceLock(ctx->ane_out_surf, kIOSurfaceLockReadOnly, nullptr);
            const __fp16 * fp = (const __fp16 *)IOSurfaceGetBaseAddress(ctx->ane_out_surf);
            for (int i = 0; i < n; ++i) out_vec[i] = (float)fp[i];
            IOSurfaceUnlock(ctx->ane_out_surf, kIOSurfaceLockReadOnly, nullptr);
        }
        return 0;
    }
}

extern "C" float fcua_ane_vision_cosine_diff(const float * a, const float * b, int n) {
    if (!a || !b || n <= 0) return 0.0f;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n; ++i) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    if (na <= 1e-12 || nb <= 1e-12) return 0.0f;
    double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb));
    cos_sim = std::clamp(cos_sim, -1.0, 1.0);
    return (float)(1.0 - cos_sim);
}
