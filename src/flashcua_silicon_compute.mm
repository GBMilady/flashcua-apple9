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
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#import <objc/message.h>

#include <dlfcn.h>
#include <mach/mach_time.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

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
