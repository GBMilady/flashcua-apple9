#ifndef FLASHCUA_SILICON_COMPUTE_H
#define FLASHCUA_SILICON_COMPUTE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// =============================================================================
// 1. Probe 83: Pre-Shipped libBNNS.dylib BNNSGraph AMX Sidecar Engine
//    (0% GPU, 0% ANE, ~13-155 us FP16 AMX, automatic M in [5..15] -> 16 pad!)
// =============================================================================

typedef struct fcua_bnns_swiglu fcua_bnns_swiglu;

// Compile a dynamic-batch FP16 SwiGLU FFN:
//   y = (silu(x @ W_gate) * (x @ W_up)) @ W_down
// Shapes: W_gate [D, H], W_up [D, H], W_down [H, D] (row-major IEEE 754 FP16).
// Returns NULL if BNNSGraph is unavailable on this OS.
fcua_bnns_swiglu * fcua_bnns_swiglu_create(
    int              d_model,
    int              d_hidden,
    const uint16_t * w_gate_f16,
    const uint16_t * w_up_f16,
    const uint16_t * w_down_f16,
    bool             single_thread
);

void fcua_bnns_swiglu_destroy(fcua_bnns_swiglu * ctx);

// Execute on batch size M (x_f16: [M, D], y_f16: [M, D]).
// When auto_pad_m5_15 == true (recommended default!), any M in [5..15] is
// automatically zero-padded to M=16 to avoid Apple BNNSGraph's 30.1x L1D-miss
// unblocked AMX-repack cliff (instant 2.8x-5.0x speedup, bit-exact output!).
int fcua_bnns_swiglu_eval(
    fcua_bnns_swiglu * ctx,
    int                batch_m,
    const uint16_t *   x_f16,
    uint16_t *         y_f16,
    bool               auto_pad_m5_15,
    int *              out_exec_m,
    double *           out_elapsed_ms
);

// =============================================================================
// 2. Probe 81: Public Metal MPSGraph Bi-Directional H15 ANE / G15S GPU Engine
//    (ZERO private AppleNeuralEngine.framework loaded!)
//    - target_ane = true  -> optimizationProfile = 1 (PowerEfficiency -> H15 ANE!)
//    - target_ane = false -> allowedComputeDevices = 1 & optLevel = 0 (G15S GPU lock, 0.00 W ANE!)
// =============================================================================

typedef struct fcua_mps_swiglu fcua_mps_swiglu;

fcua_mps_swiglu * fcua_mps_swiglu_create(
    int              batch_m,
    int              d_model,
    int              d_hidden,
    const uint16_t * w_gate_f16,
    const uint16_t * w_up_f16,
    const uint16_t * w_down_f16,
    bool             target_ane
);

void fcua_mps_swiglu_destroy(fcua_mps_swiglu * ctx);

int fcua_mps_swiglu_eval(
    fcua_mps_swiglu * ctx,
    const uint16_t *  x_f16,
    uint16_t *        y_f16,
    double *          out_elapsed_ms
);

#ifdef __cplusplus
}
#endif

#endif // FLASHCUA_SILICON_COMPUTE_H
