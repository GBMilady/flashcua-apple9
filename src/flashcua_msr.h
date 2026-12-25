#ifndef FLASHCUA_MSR_H
#define FLASHCUA_MSR_H

#include <CoreVideo/CoreVideo.h>
#include <IOSurface/IOSurface.h>
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct fcua_msr_ctx fcua_msr_ctx;

// Create hardware Apple Silicon MSR_ASE_CORE (0x09b) + IosaColorManager context
// via stock unprivileged userspace IOSurfaceAccelerator.framework (0% GPU / 0% CPU).
// Returns NULL if unavailable (caller falls back gracefully to Accelerate vImage).
fcua_msr_ctx * fcua_msr_create(void);
void           fcua_msr_destroy(fcua_msr_ctx * ctx);

// Hardware scale srcSurface (32BGRA) -> RGB24 out_rgb (dst_w * dst_h * 3) AND compute
// hardware 3x128-bin IosaColorManager histogram on exact post-scaler output ROI
// (roi_x/y/w/h in dst_w x dst_h coordinates; roi_w/roi_h <= 0 => full dst_w x dst_h frame).
//   - Automatically engages MSR_ASE_CORE DirectionalScalingEnable (0.0 LSB anti-ringing!) on upscale.
//   - out_hist384 (optional, 384 uint32s = 3x128 bins) receives hardware pixel counts (exact to 1 px!).
//   - Returns: 0 on success (with *out_used_ase set true if DirectionalScalingEnable was active),
//              non-zero on failure (caller falls back to vImage).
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

// Hardware foveated crop + MSR_ASE_CORE 0.0-LSB anti-ringing upscale from a sub-rectangle
// (crop_x, crop_y, crop_w, crop_h in src_surface pixels; crop_w/crop_h <= 0 => full source)
// into dst_w x dst_h RGB24 + optional post-scaler IosaColorManager 3x128-bin ROI histogram.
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

// Compute exact L1 pixel-count delta between two 3x128-bin hardware histograms (0.1 us CPU!).
uint64_t fcua_msr_hist_l1_diff(const uint32_t * hist_a384, const uint32_t * hist_b384);

#ifdef __cplusplus
}
#endif

#endif // FLASHCUA_MSR_H
