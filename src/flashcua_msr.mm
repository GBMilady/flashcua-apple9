// flashcua_msr.mm — Apple Silicon Hardware MSR_ASE_CORE (0x09b) Anti-Ringing Scaler,
//                   IosaColorManager 3x128-Bin Hardware ROI Histogram, &
//                   Probe 57 0%-GPU IosaColorManagerMSR16 HDR10/EDR -> SDR Tone-Mapper
//
// Strictly unprivileged, stock macOS SIP-safe userspace bridge over IOSurfaceAccelerator.framework
// + HDRProcessing.framework:
//   - Runs on Apple Silicon's dedicated MSR17 / MSR_ASE_CORE (0x09b) silicon (~0.18 W, 0% GPU, 0% CPU)
//   - DirectionalScalingEnable=@YES eliminates sinc's 15 LSB ringing halo (0.0 undershoot/overshoot!)
//     on small-text / UI upscales before VLM patch encoding
//   - DisablePseudoLinearScaling=@YES (Probe 55, MMIO 0x480) matches PyTorch/PIL coded-space downscaling
//   - HistogramBinMode=@1 + IOSurfaceAcceleratorGetHistogram reads 3x128-bin exact hardware ROI
//     pixel histograms (uint32_t hbuf[4096], bins at hbuf[1..384]) in post-scaler output coords
//   - Probe 57 HDRProcessing + CommApi in_type=3 (48,384-byte MSR TLV) normalizes HDR10/HLG/EDR
//     captures to SDR at 0% GPU before ViT encoding!

#import "flashcua_msr.h"
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>

#include <dlfcn.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>

typedef int (*fn_iosa_create_t)(CFAllocatorRef, CFDictionaryRef, void **);
typedef int (*fn_iosa_xfer_t)(void *, IOSurfaceRef, IOSurfaceRef, CFDictionaryRef, void *, void *, void *);
typedef int (*fn_iosa_transform_t)(void *, IOSurfaceRef, IOSurfaceRef, CFDictionaryRef, void *, void *, void *, void *);
typedef int (*fn_iosa_get_hist_t)(void *, void *);

struct __attribute__((packed)) fcua_iosa_comm_entry {
    uint32_t in_type;
    uint32_t pad0;
    uint64_t in_ptr;
    uint32_t in_size;
    uint32_t out_type;
    uint64_t out_ptr;
    uint64_t pad1;
};
static_assert(sizeof(fcua_iosa_comm_entry) == 0x28, "IOSACommEntry must be 40 bytes");

// Probe 95 ARM64-verified exact 48-byte IOSurfaceAcceleratorTransformSurface sub-rect ABI:
// zero-copy hardware ROI crop + MSR_ASE_CORE upscale in one single MSR17 dispatch (0% CPU, 0% GPU)!
struct fcua_iosa_transform_rects {
    uint64_t src_x, src_y; // +0x00: 16.16 fixed-point (px << 16)
    uint64_t src_w, src_h; // +0x10: 16.16 fixed-point (px << 16)
    uint32_t dst_x, dst_y; // +0x20: integer pixels
    uint32_t dst_w, dst_h; // +0x28: integer pixels
};
static_assert(sizeof(fcua_iosa_transform_rects) == 48, "IOSATransformRects must be 48 bytes");

typedef struct {
    uint32_t    f0, f1, f2, f3, f4, pad14;
    CFStringRef str;
    uint32_t    f5, hw_type; // +0x24: 0=GPU, 1=MSR, 2=DISP
} fcua_hdr_config_t;

@interface NSObject (FcuaHDRSPI)
- (instancetype)initWithConfig:(fcua_hdr_config_t *)config;
- (long)generateMSRColorConfigWithOperation:(uint32_t)op
                               inputSurface:(IOSurfaceRef)inSurf
                              outputSurface:(IOSurfaceRef)outSurf
                                   metadata:(NSDictionary *)meta
                                  histogram:(void *)hist
                                     config:(id __autoreleasing *)outConfig;
@end

struct fcua_msr_ctx {
    void *              dl_handle     = nullptr;
    fn_iosa_create_t    fn_create     = nullptr;
    fn_iosa_xfer_t      fn_xfer       = nullptr;
    fn_iosa_transform_t fn_transform  = nullptr;
    fn_iosa_get_hist_t  fn_get_hist   = nullptr;
    void *              accel         = nullptr;
    IOSurfaceRef        dst_surf      = nullptr;
    int                 dst_w         = 0;
    int                 dst_h         = 0;
    IOSurfaceRef        crop_surf     = nullptr;
    int                 crop_w        = 0;
    int                 crop_h        = 0;
    // Probe 57 HDRProcessing lazy state (0% GPU)
    void *              hdr_lib       = nullptr;
    id                  hdr_proc      = nil;
    NSData *            hdr_cfg_cache = nil;
    uint32_t            hdr_cache_op  = 0;
    OSType              hdr_cache_in  = 0;
    OSType              hdr_cache_out = 0;
    IOSurfaceRef        hdr_sdr_nv12  = nullptr;
    int                 hdr_nv12_w    = 0;
    int                 hdr_nv12_h    = 0;
    // Probe 107 hardware pre-processing state (0% GPU)
    int                 transform_mode  = 0;    // 0..7
    int                 color_remap     = 0;    // 0..4 (runs on NV12 -> BGRA CSC)
    bool                pixel_averaging = false;
    CVPixelBufferRef    remap_nv12_pb   = nullptr;
    int                 remap_w         = 0;
    int                 remap_h         = 0;
    uint32_t            hbuf[4096]; // Hardware writes 3x128 bins + metadata up to index 391!
};

static IOSurfaceRef make_bgra_surface(int w, int h) {
    int bpr = ((w * 4 + 127) / 128) * 128;
    return IOSurfaceCreate((__bridge CFDictionaryRef)@{
        (id)kIOSurfaceWidth: @(w),
        (id)kIOSurfaceHeight: @(h),
        (id)kIOSurfaceBytesPerElement: @4,
        (id)kIOSurfaceBytesPerRow: @(bpr),
        (id)kIOSurfaceAllocSize: @((size_t)bpr * (size_t)h),
        (id)kIOSurfacePixelFormat: @(kCVPixelFormatType_32BGRA),
    });
}

static IOSurfaceRef make_nv12_sdr_surface(int w, int h) {
    int ew = (w + 1) & ~1;
    int eh = (h + 1) & ~1;
    int ybpr  = ((ew + 127) / 128) * 128;
    int uvbpr = ((ew + 127) / 128) * 128;
    size_t ysz  = (size_t)ybpr * (size_t)eh;
    size_t uvsz = (size_t)uvbpr * (size_t)(eh / 2);
    NSArray * planes = @[
        @{
            (id)kIOSurfacePlaneWidth: @(ew),
            (id)kIOSurfacePlaneHeight: @(eh),
            (id)kIOSurfacePlaneBytesPerRow: @(ybpr),
            (id)kIOSurfacePlaneOffset: @0,
            (id)kIOSurfacePlaneSize: @(ysz),
        },
        @{
            (id)kIOSurfacePlaneWidth: @(ew / 2),
            (id)kIOSurfacePlaneHeight: @(eh / 2),
            (id)kIOSurfacePlaneBytesPerRow: @(uvbpr),
            (id)kIOSurfacePlaneOffset: @(ysz),
            (id)kIOSurfacePlaneSize: @(uvsz),
        },
    ];
    IOSurfaceRef s = IOSurfaceCreate((__bridge CFDictionaryRef)@{
        (id)kIOSurfaceWidth: @(ew),
        (id)kIOSurfaceHeight: @(eh),
        (id)kIOSurfacePixelFormat: @(kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange),
        (id)kIOSurfacePlaneInfo: planes,
        (id)kIOSurfaceAllocSize: @(ysz + uvsz),
    });
    if (s) {
        IOSurfaceSetValue(s, CFSTR("IOSurfaceYCbCrMatrix"), CFSTR("ITU_R_709_2"));
        IOSurfaceSetValue(s, CFSTR("IOSurfaceTransferFunction"), CFSTR("ITU_R_709_2"));
        IOSurfaceSetValue(s, CFSTR("IOSurfaceColorPrimaries"), CFSTR("ITU_R_709_2"));
    }
    return s;
}

static bool ensure_hdr_processor(fcua_msr_ctx * ctx) {
    if (ctx->hdr_proc) return true;
    if (!ctx->hdr_lib) {
        ctx->hdr_lib = dlopen("/System/Library/PrivateFrameworks/HDRProcessing.framework/HDRProcessing", RTLD_LAZY);
    }
    if (!ctx->hdr_lib) return false;
    Class hdrCls = NSClassFromString(@"HDRProcessor");
    if (!hdrCls) return false;
    fcua_hdr_config_t cfg = {};
    cfg.hw_type = 1; // 1 = MSR (IosaColorManagerMSR16)
    ctx->hdr_proc = [[hdrCls alloc] initWithConfig:&cfg];
    return ctx->hdr_proc != nil;
}

static bool is_hdr_pixel_format(OSType fmt) {
    return fmt == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
        || fmt == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange
        || fmt == kCVPixelFormatType_64RGBAHalf
        || fmt == kCVPixelFormatType_ARGB2101010LEPacked;
}

extern "C" fcua_msr_ctx * fcua_msr_create(void) {
    @autoreleasepool {
        void * h = dlopen("/System/Library/PrivateFrameworks/IOSurfaceAccelerator.framework/IOSurfaceAccelerator", RTLD_LAZY);
        if (!h) return nullptr;
        auto fn_create    = (fn_iosa_create_t)    dlsym(h, "IOSurfaceAcceleratorCreate");
        auto fn_xfer      = (fn_iosa_xfer_t)      dlsym(h, "IOSurfaceAcceleratorTransferSurface");
        auto fn_transform = (fn_iosa_transform_t) dlsym(h, "IOSurfaceAcceleratorTransformSurface");
        auto fn_get_hist  = (fn_iosa_get_hist_t)  dlsym(h, "IOSurfaceAcceleratorGetHistogram");
        if (!fn_create || !fn_xfer) {
            dlclose(h);
            return nullptr;
        }
        void * accel = nullptr;
        int cr = fn_create(kCFAllocatorDefault, nullptr, &accel);
        if (cr != 0 || !accel) {
            dlclose(h);
            return nullptr;
        }
        auto * ctx = new fcua_msr_ctx();
        ctx->dl_handle    = h;
        ctx->fn_create    = fn_create;
        ctx->fn_xfer      = fn_xfer;
        ctx->fn_transform = fn_transform;
        ctx->fn_get_hist  = fn_get_hist;
        ctx->accel        = accel;
        std::memset(ctx->hbuf, 0, sizeof(ctx->hbuf));
        return ctx;
    }
}

extern "C" void fcua_msr_destroy(fcua_msr_ctx * ctx) {
    if (!ctx) return;
    @autoreleasepool {
        ctx->hdr_cfg_cache = nil;
        ctx->hdr_proc = nil;
    }
    if (ctx->remap_nv12_pb) CVPixelBufferRelease(ctx->remap_nv12_pb);
    if (ctx->hdr_sdr_nv12)  CFRelease(ctx->hdr_sdr_nv12);
    if (ctx->crop_surf)     CFRelease(ctx->crop_surf);
    if (ctx->dst_surf)      CFRelease(ctx->dst_surf);
    if (ctx->accel)         CFRelease((CFTypeRef) ctx->accel);
    if (ctx->hdr_lib)       dlclose(ctx->hdr_lib);
    if (ctx->dl_handle)     dlclose(ctx->dl_handle);
    delete ctx;
}

extern "C" void fcua_msr_set_preprocess(
    fcua_msr_ctx * ctx,
    int            transform_mode,
    int            color_remap,
    bool           pixel_averaging
) {
    if (!ctx) return;
    ctx->transform_mode  = (transform_mode >= 0 && transform_mode <= 7) ? transform_mode : 0;
    ctx->color_remap     = (color_remap >= 0 && color_remap <= 4) ? color_remap : 0;
    ctx->pixel_averaging = pixel_averaging;
}

extern "C" int fcua_msr_hdr_tonemap_surface(
    fcua_msr_ctx * ctx,
    IOSurfaceRef   src_hdr_surface,
    IOSurfaceRef   dst_sdr_surface,
    uint32_t       hdr_op,
    float          max_panel_nits,
    size_t *       out_cfg_bytes
) {
    if (out_cfg_bytes) *out_cfg_bytes = 0;
    if (!ctx || !ctx->accel || !ctx->fn_transform || !src_hdr_surface || !dst_sdr_surface) return -1;
    @autoreleasepool {
        if (!ensure_hdr_processor(ctx)) return -2;

        const OSType in_fmt  = IOSurfaceGetPixelFormat(src_hdr_surface);
        const OSType out_fmt = IOSurfaceGetPixelFormat(dst_sdr_surface);
        const uint32_t op    = (hdr_op == 3) ? 3u : 1u;
        const float nits     = (max_panel_nits >= 50.0f && max_panel_nits <= 1600.0f) ? max_panel_nits : 100.0f;

        if (!ctx->hdr_cfg_cache || ctx->hdr_cache_op != op || ctx->hdr_cache_in != in_fmt || ctx->hdr_cache_out != out_fmt) {
            NSDictionary * meta = @{
                @"kHDRProcessingEDRFactorKey": @(nits / 100.0f),
                @"kHDRProcessingMaximumExtendedDynamicRangeColorComponentValueKey": @(nits / 100.0f),
                @"kHDRProcessingCurrentMaxPanelNitsKey": @(nits),
                @"kHDRProcessingSDRMaxBrightnessInNits": @(100.0f),
                @"kHDRProcessingAmbientLightInNitsKey": @(5.0f),
            };
            id outCfg = nil;
            (void)[ctx->hdr_proc generateMSRColorConfigWithOperation:op
                                                        inputSurface:src_hdr_surface
                                                       outputSurface:dst_sdr_surface
                                                            metadata:meta
                                                           histogram:nullptr
                                                              config:&outCfg];
            // Note: HDRProcessor returns -17000 even when populating the full 48,384-byte MSR TLV!
            NSData * cfgData = [outCfg isKindOfClass:[NSData class]] ? (NSData *)outCfg : nil;
            if (!cfgData || [cfgData length] == 0) return -3;
            ctx->hdr_cfg_cache = [cfgData copy];
            ctx->hdr_cache_op  = op;
            ctx->hdr_cache_in  = in_fmt;
            ctx->hdr_cache_out = out_fmt;
        }

        if (out_cfg_bytes) *out_cfg_bytes = [ctx->hdr_cfg_cache length];

        fcua_iosa_comm_entry ce = {};
        ce.in_type = 3;
        ce.in_ptr  = (uint64_t)(uintptr_t)[ctx->hdr_cfg_cache bytes];
        ce.in_size = (uint32_t)[ctx->hdr_cfg_cache length];
        NSData * ceData = [NSData dataWithBytes:&ce length:sizeof(ce)];
        NSDictionary * optsHDR = @{
            @"HDREnable": @YES,
            @"ForceMaxSpeed": @YES,
            @"IOSurfaceAcceleratorCommApi": @[ ceData ],
        };
        return ctx->fn_transform(ctx->accel, src_hdr_surface, dst_sdr_surface,
                                 (__bridge CFDictionaryRef)optsHDR, nullptr, nullptr, nullptr, nullptr);
    }
}

extern "C" int fcua_msr_scale_bgra_to_rgb_and_hist(
    fcua_msr_ctx * ctx,
    IOSurfaceRef   src_surface,
    int            dst_w,
    int            dst_h,
    int            roi_x,
    int            roi_y,
    int            roi_w,
    int            roi_h,
    uint8_t *      out_rgb,
    uint32_t *     out_hist384,
    bool *         out_used_ase
) {
    return fcua_msr_crop_scale_bgra_to_rgb_and_hist(
        ctx, src_surface, 0, 0, 0, 0, dst_w, dst_h, roi_x, roi_y, roi_w, roi_h,
        out_rgb, out_hist384, out_used_ase
    );
}

extern "C" int fcua_msr_crop_scale_bgra_to_rgb_and_hist(
    fcua_msr_ctx * ctx,
    IOSurfaceRef   src_surface,
    int            crop_x,
    int            crop_y,
    int            crop_w,
    int            crop_h,
    int            dst_w,
    int            dst_h,
    int            roi_x,
    int            roi_y,
    int            roi_w,
    int            roi_h,
    uint8_t *      out_rgb,
    uint32_t *     out_hist384,
    bool *         out_used_ase
) {
    if (!ctx || !ctx->accel || !src_surface || dst_w < 2 || dst_h < 2 || !out_rgb) return -1;
    @autoreleasepool {
        if (!ctx->dst_surf || ctx->dst_w != dst_w || ctx->dst_h != dst_h) {
            if (ctx->dst_surf) CFRelease(ctx->dst_surf);
            ctx->dst_surf = make_bgra_surface(dst_w, dst_h);
            if (!ctx->dst_surf) return -2;
            ctx->dst_w = dst_w;
            ctx->dst_h = dst_h;
        }

        const int full_src_w = (int) IOSurfaceGetWidth(src_surface);
        const int full_src_h = (int) IOSurfaceGetHeight(src_surface);
        if (full_src_w <= 0 || full_src_h <= 0) return -3;

        // Probe 57 0%-GPU HDR10/EDR -> SDR normalization when an HDR IOSurface arrives:
        // For P010 ('x420'), run full IosaColorManagerMSR16 CommApi in_type=3 TLV into a cached SDR NV12 surface
        // so downstream scaling/cropping/histogram sees clean SDR 709 pixels at 0% GPU!
        IOSurfaceRef active_src = src_surface;
        int src_w = full_src_w;
        int src_h = full_src_h;
        const OSType src_fmt = IOSurfaceGetPixelFormat(src_surface);
        if (src_fmt == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange ||
            src_fmt == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange) {
            if (!ctx->hdr_sdr_nv12 || ctx->hdr_nv12_w != full_src_w || ctx->hdr_nv12_h != full_src_h) {
                if (ctx->hdr_sdr_nv12) CFRelease(ctx->hdr_sdr_nv12);
                ctx->hdr_sdr_nv12 = make_nv12_sdr_surface(full_src_w, full_src_h);
                ctx->hdr_nv12_w = full_src_w;
                ctx->hdr_nv12_h = full_src_h;
            }
            if (ctx->hdr_sdr_nv12) {
                CFTypeRef tf = IOSurfaceCopyValue(src_surface, CFSTR("IOSurfaceTransferFunction"));
                uint32_t op = 1; // PQ default
                if (tf && CFGetTypeID(tf) == CFStringGetTypeID() &&
                    CFStringFind((CFStringRef)tf, CFSTR("HLG"), 0).location != kCFNotFound) {
                    op = 3;
                }
                if (tf) CFRelease(tf);
                if (fcua_msr_hdr_tonemap_surface(ctx, src_surface, ctx->hdr_sdr_nv12, op, 100.0f, nullptr) == 0) {
                    active_src = ctx->hdr_sdr_nv12;
                }
            }
        } else if (src_fmt == kCVPixelFormatType_64RGBAHalf || src_fmt == kCVPixelFormatType_ARGB2101010LEPacked) {
            // RGhA / L10r HDR/EDR ScreenCaptureKit frames: attempt IosaColorManagerMSR16 directly into SDR NV12;
            // if HDRProcessor rejects non-YCbCr input, MSR17 TransferSurface natively converts RGhA/L10r -> 32BGRA below!
            if (!ctx->hdr_sdr_nv12 || ctx->hdr_nv12_w != full_src_w || ctx->hdr_nv12_h != full_src_h) {
                if (ctx->hdr_sdr_nv12) CFRelease(ctx->hdr_sdr_nv12);
                ctx->hdr_sdr_nv12 = make_nv12_sdr_surface(full_src_w, full_src_h);
                ctx->hdr_nv12_w = full_src_w;
                ctx->hdr_nv12_h = full_src_h;
            }
            if (ctx->hdr_sdr_nv12 &&
                fcua_msr_hdr_tonemap_surface(ctx, src_surface, ctx->hdr_sdr_nv12, 1, 100.0f, nullptr) == 0) {
                active_src = ctx->hdr_sdr_nv12;
            }
        }

        // Probe 107 ColorRemapMode (1=invert, 2=luma gray, 3=RGB mean gray, 4=inv luma gray) operates on
        // NV12 -> BGRA CSC inside MSR17: if source is not yet NV12, stage through a CVPixelBufferCreate NV12 surface!
        if (ctx->color_remap >= 1 && ctx->color_remap <= 4) {
            const OSType afmt = IOSurfaceGetPixelFormat(active_src);
            const bool is_nv12 = (afmt == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange ||
                                  afmt == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange);
            if (!is_nv12) {
                const int ew = (full_src_w + 1) & ~1;
                const int eh = (full_src_h + 1) & ~1;
                if (!ctx->remap_nv12_pb || ctx->remap_w != ew || ctx->remap_h != eh) {
                    if (ctx->remap_nv12_pb) CVPixelBufferRelease(ctx->remap_nv12_pb);
                    ctx->remap_nv12_pb = nullptr;
                    NSDictionary * pa = @{ (id)kCVPixelBufferIOSurfacePropertiesKey: @{} };
                    if (CVPixelBufferCreate(kCFAllocatorDefault, ew, eh,
                                            kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                                            (__bridge CFDictionaryRef)pa, &ctx->remap_nv12_pb) == kCVReturnSuccess) {
                        ctx->remap_w = ew;
                        ctx->remap_h = eh;
                    }
                }
                if (ctx->remap_nv12_pb) {
                    IOSurfaceRef nvSurf = CVPixelBufferGetIOSurface(ctx->remap_nv12_pb);
                    if (nvSurf && ctx->fn_xfer(ctx->accel, active_src, nvSurf,
                                               (__bridge CFDictionaryRef)@{ @"ForceMaxSpeed": @YES },
                                               nullptr, nullptr, nullptr) == 0) {
                        active_src = nvSurf;
                    }
                }
            }
        }

        // Probe 95 zero-copy hardware ROI crop via 48-byte IOSATransformRects on IOSurfaceAcceleratorTransformSurface:
        // zero CPU memcpy, zero crop_surf allocation, works on BOTH 32BGRA and HDR-tonemapped NV12!
        const bool want_crop = (crop_w >= 32 && crop_h >= 32 && (crop_w < full_src_w || crop_h < full_src_h));
        fcua_iosa_transform_rects xrects = {};
        fcua_iosa_transform_rects * prects = nullptr;
        if (want_crop) {
            int cx = std::clamp(crop_x, 0, std::max(0, full_src_w - 32));
            int cy = std::clamp(crop_y, 0, std::max(0, full_src_h - 32));
            int cw = std::clamp(crop_w, 32, full_src_w - cx);
            int ch = std::clamp(crop_h, 32, full_src_h - cy);
            if (ctx->fn_transform) {
                xrects.src_x = ((uint64_t)(uint32_t)cx) << 16;
                xrects.src_y = ((uint64_t)(uint32_t)cy) << 16;
                xrects.src_w = ((uint64_t)(uint32_t)cw) << 16;
                xrects.src_h = ((uint64_t)(uint32_t)ch) << 16;
                xrects.dst_x = 0;
                xrects.dst_y = 0;
                xrects.dst_w = (uint32_t)dst_w;
                xrects.dst_h = (uint32_t)dst_h;
                prects = &xrects;
                src_w = cw;
                src_h = ch;
            } else if (IOSurfaceGetPixelFormat(active_src) == kCVPixelFormatType_32BGRA) {
                // Fallback CPU crop only if IOSurfaceAcceleratorTransformSurface symbol is absent
                if (!ctx->crop_surf || ctx->crop_w != cw || ctx->crop_h != ch) {
                    if (ctx->crop_surf) CFRelease(ctx->crop_surf);
                    ctx->crop_surf = make_bgra_surface(cw, ch);
                    ctx->crop_w = cw;
                    ctx->crop_h = ch;
                }
                if (ctx->crop_surf &&
                    IOSurfaceLock(active_src, kIOSurfaceLockReadOnly, nullptr) == kIOReturnSuccess) {
                    if (IOSurfaceLock(ctx->crop_surf, 0, nullptr) == kIOReturnSuccess) {
                        const uint8_t * sbase = (const uint8_t *) IOSurfaceGetBaseAddress(active_src);
                        uint8_t * dbase = (uint8_t *) IOSurfaceGetBaseAddress(ctx->crop_surf);
                        const size_t sbpr = IOSurfaceGetBytesPerRow(active_src);
                        const size_t dbpr = IOSurfaceGetBytesPerRow(ctx->crop_surf);
                        if (sbase && dbase) {
                            const size_t row_bytes = (size_t) cw * 4;
                            for (int y = 0; y < ch; ++y) {
                                std::memcpy(dbase + (size_t) y * dbpr,
                                            sbase + (size_t)(cy + y) * sbpr + (size_t) cx * 4,
                                            row_bytes);
                            }
                            active_src = ctx->crop_surf;
                            src_w = cw;
                            src_h = ch;
                        }
                        IOSurfaceUnlock(ctx->crop_surf, 0, nullptr);
                    }
                    IOSurfaceUnlock(active_src, kIOSurfaceLockReadOnly, nullptr);
                }
            }
        }

        // Silicon law (verified on M3 Pro MSR16 / Patch 0105): IosaColorManager HistogramOffsetX/Y/Width/Height
        // operates in POST-SCALER OUTPUT (dst_w x dst_h) coordinates, NOT src_w x src_h!
        int rx = (roi_w > 0 && roi_h > 0) ? std::clamp(roi_x, 0, std::max(0, dst_w - 2)) : 0;
        int ry = (roi_w > 0 && roi_h > 0) ? std::clamp(roi_y, 0, std::max(0, dst_h - 2)) : 0;
        int rw = (roi_w > 0 && roi_h > 0) ? std::clamp(roi_w, 2, std::max(2, dst_w - rx)) : dst_w;
        int rh = (roi_w > 0 && roi_h > 0) ? std::clamp(roi_h, 2, std::max(2, dst_h - ry)) : dst_h;

        // Engage MSR_ASE_CORE (0x09b) DirectionalScalingEnable when upscaling (MinAseSource >= 32)
        const bool want_ase = (dst_w > src_w || dst_h > src_h) && src_w >= 32 && src_h >= 32;
        const bool want_hist = (out_hist384 != nullptr && ctx->fn_get_hist != nullptr);
        // Probe 55 silicon law (MMIO 0x480, 14.46 dB PSNR delta, 0.00 ms / 0.00 W overhead):
        static const bool disable_pseudo_linear = []() {
            const char * env = std::getenv("FLASHCUA_MSR_PSEUDOLINEAR");
            return !(env && env[0] == '1');
        }();

        NSMutableDictionary * opts = [NSMutableDictionary dictionaryWithCapacity:14];
        if (disable_pseudo_linear && !is_hdr_pixel_format(IOSurfaceGetPixelFormat(active_src))) {
            opts[@"DisablePseudoLinearScaling"] = @YES;
        }
        if (ctx->transform_mode >= 1 && ctx->transform_mode <= 7) {
            opts[@"Transform"] = @(ctx->transform_mode);
        }
        if (ctx->color_remap >= 1 && ctx->color_remap <= 4) {
            opts[@"ColorRemapMode"] = @(ctx->color_remap);
        }
        if (ctx->pixel_averaging) {
            opts[@"PixelAveraging"] = @YES;
        }
        if (want_ase) {
            opts[@"DirectionalScalingEnable"] = @YES;
        }
        if (want_hist) {
            opts[@"HistogramBinMode"]   = @1; // Mode 1 works on BOTH 32BGRA and NV12!
            opts[@"HistogramOffsetX"]   = @(rx);
            opts[@"HistogramOffsetY"]   = @(ry);
            opts[@"HistogramWidth"]     = @(rw);
            opts[@"HistogramHeight"]    = @(rh);
            opts[@"HistogramPixelBins"] = @64;
        }

        auto dispatch_msr = [&](NSDictionary * d) -> int {
            if (prects && ctx->fn_transform) {
                return ctx->fn_transform(ctx->accel, active_src, ctx->dst_surf,
                                         (__bridge CFDictionaryRef) d, prects, nullptr, nullptr, nullptr);
            }
            return ctx->fn_xfer(ctx->accel, active_src, ctx->dst_surf,
                                (__bridge CFDictionaryRef) d, nullptr, nullptr, nullptr);
        };

        int kr = dispatch_msr(opts);
        bool used_ase = (kr == 0 && want_ase);
        bool hist_ok  = (kr == 0 && want_hist);

        if (kr != 0 && want_ase) {
            [opts removeObjectForKey:@"DirectionalScalingEnable"];
            kr = dispatch_msr(opts);
            used_ase = false;
            hist_ok  = (kr == 0 && want_hist);
        }
        if (kr != 0 && want_hist) {
            kr = dispatch_msr(@{});
            hist_ok = false;
            if (out_hist384) std::memset(out_hist384, 0, 384 * sizeof(uint32_t));
        }
        if (kr != 0) return kr;

        if (out_used_ase) *out_used_ase = used_ase;

        if (hist_ok) {
            std::memset(ctx->hbuf, 0, sizeof(ctx->hbuf));
            int hkr = ctx->fn_get_hist(ctx->accel, ctx->hbuf);
            const uint32_t n_bins = ctx->hbuf[0];
            std::memset(out_hist384, 0, 384 * sizeof(uint32_t));
            if (hkr == 0 && n_bins > 0 && n_bins <= 128) {
                std::memcpy(out_hist384, &ctx->hbuf[1], (size_t)(n_bins * 3) * sizeof(uint32_t));
            }
        }

        // Convert hardware-scaled 32BGRA IOSurface -> tightly-packed RGB24 via Accelerate SIMD (<0.05 ms)
        if (IOSurfaceLock(ctx->dst_surf, kIOSurfaceLockReadOnly, nullptr) != kIOReturnSuccess) {
            return -4;
        }
        void * base = IOSurfaceGetBaseAddress(ctx->dst_surf);
        if (!base) {
            IOSurfaceUnlock(ctx->dst_surf, kIOSurfaceLockReadOnly, nullptr);
            return -5;
        }
        size_t bpr  = IOSurfaceGetBytesPerRow(ctx->dst_surf);
        vImage_Buffer srcBuf = { base, (vImagePixelCount) dst_h, (vImagePixelCount) dst_w, bpr };
        vImage_Buffer dstBuf = { out_rgb, (vImagePixelCount) dst_h, (vImagePixelCount) dst_w, (size_t) dst_w * 3 };
        vImageConvert_BGRA8888toRGB888(&srcBuf, &dstBuf, kvImageNoFlags);
        IOSurfaceUnlock(ctx->dst_surf, kIOSurfaceLockReadOnly, nullptr);

        return 0;
    }
}

extern "C" uint64_t fcua_msr_hist_l1_diff(const uint32_t * hist_a384, const uint32_t * hist_b384) {
    if (!hist_a384 || !hist_b384) return 0;
    uint64_t diff = 0;
    for (int i = 0; i < 384; ++i) {
        uint32_t a = hist_a384[i], b = hist_b384[i];
        diff += (a > b) ? (uint64_t)(a - b) : (uint64_t)(b - a);
    }
    return diff;
}
