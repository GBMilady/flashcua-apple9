#ifndef FLASHCUA_MSR_H
#define FLASHCUA_MSR_H

#include <CoreVideo/CoreVideo.h>
#include <IOSurface/IOSurface.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct fcua_msr_ctx fcua_msr_ctx;
typedef struct fcua_media_ctx fcua_media_ctx;

// =============================================================================
// 1. MSR17 / MSR_ASE_CORE (0x09b) Anti-Ringing Scaler, Post-Scaler ROI Histogram
//    & Probe 57 0%-GPU IosaColorManagerMSR16 HDR10/EDR -> SDR Tone-Mapping
// =============================================================================

fcua_msr_ctx * fcua_msr_create(void);
void           fcua_msr_destroy(fcua_msr_ctx * ctx);

int fcua_msr_scale_bgra_to_rgb_and_hist(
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
);

// Supports 32BGRA SDR AND HDR surfaces (P010 'x420' / RGhA 64RGBAHalf / L10r):
// automatically engages Probe 57 HDRProcessing + IosaColorManagerMSR16 (CommApi in_type=3)
// when an HDR surface is supplied, and MSR_ASE_CORE DirectionalScalingEnable on upscales.
int fcua_msr_crop_scale_bgra_to_rgb_and_hist(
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
);

// Explicit Probe 57 IosaColorManagerMSR16 HDR10 (PQ, op=1) / HLG (op=3) hardware tone-map
// of a P010 ('x420') BT.2020 surface into an SDR 420v NV12 or 32BGRA surface (0% GPU).
// Sets *out_cfg_bytes to the generated HDRProcessing MSR TLV size (48384 B when active).
int fcua_msr_hdr_tonemap_surface(
    fcua_msr_ctx * ctx,
    IOSurfaceRef   src_hdr_surface,
    IOSurfaceRef   dst_sdr_surface,
    uint32_t       hdr_op,        // 1 = HDR10/PQ, 3 = HLG
    float          max_panel_nits,// e.g. 100.0f for SDR
    size_t *       out_cfg_bytes
);

// Probe 107 Zero-GPU MSR17 pre-processing controls:
//   - transform_mode:  0=identity, 1=H-flip, 2=V-flip, 3=180deg, 4=90CW, 5=90CW+H, 6=90CW+V, 7=270CW
//   - color_remap:     0=off, 1=invert, 2=luma grayscale (0.299R+0.587G+0.114B), 3=RGB mean gray, 4=inv luma gray
//   - pixel_averaging: true -> hardware box/area downscaler (PixelAveraging=@YES)
void fcua_msr_set_preprocess(
    fcua_msr_ctx * ctx,
    int            transform_mode,
    int            color_remap,
    bool           pixel_averaging
);

// Compute exact L1 pixel-count delta between two 3x128-bin hardware histograms (0.1 us CPU!).
uint64_t fcua_msr_hist_l1_diff(const uint32_t * hist_a384, const uint32_t * hist_b384);

// =============================================================================
// 2. Probe 74 (AppleJPEGHalV8 CMPhoto 0%-GPU HW JPEG) &
//    Probe 71 (MediaAnalysis VCPImageSaliencyAnalyzer 1.56 ms H15 ANE Saliency)
// =============================================================================

typedef struct fcua_sal_box {
    int   x1;        // 0..999 top-left normalized
    int   y1;        // 0..999 top-left normalized
    int   x2;        // 0..999 top-left normalized
    int   y2;        // 0..999 top-left normalized
    float confidence;
} fcua_sal_box;

fcua_media_ctx * fcua_media_create(void);
void             fcua_media_destroy(fcua_media_ctx * ctx);

// Encode a CVPixelBuffer (32BGRA or 420f/420v NV12) via AppleJPEGHalV8 CMPhotoCompressionSession
// (QualityControllerType=3, RequireHardwareCodec=YES, ForceHighSpeed=YES, 0% GPU!).
// 32BGRA inputs are converted on-die to 420f NV12 via MSR17 before hardware JPEG encoding.
// Returns 0 on success and writes encoded JPEG bytes to out_path (and optional *out_bytes).
int fcua_hw_jpeg_save_pb(
    fcua_media_ctx * ctx,
    CVPixelBufferRef pb,
    const char *     out_path,
    float            quality,      // 0.10 .. 0.98 (e.g. 0.85)
    size_t *         out_bytes,
    bool *           out_used_hw
);

// Run MediaAnalysis.framework VCPImageSaliencyAnalyzer on H15 ANE + MSR17 (0% GPU, ~1.5-5 ms).
// Outputs top attention bounding boxes in FlashCUA top-left 0..999 coordinates.
int fcua_ane_saliency_boxes(
    fcua_media_ctx * ctx,
    CVPixelBufferRef pb,
    fcua_sal_box *   out_boxes,
    int              max_boxes,
    int *            out_count,
    double *         out_elapsed_ms
);

#ifdef __cplusplus
}
#endif

#endif // FLASHCUA_MSR_H
