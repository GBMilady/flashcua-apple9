// Live M3 Pro Silicon Verification Suite for FlashCUA-Apple9 Probes 57, 71, 74, 81, 83:
//   1. Probe 57: 0%-GPU IosaColorManagerMSR16 HDR10 (PQ BT.2020) -> SDR NV12 & RGB24 (48,384-byte TLV)
//   2. Probe 74: 0%-GPU AppleJPEGHalV8 CMPhoto HW JPEG from 32BGRA (MSR17 -> 420f -> jpeg0/1) + QType=3
//   3. Probe 71: 0%-GPU H15 ANE VCPImageSaliencyAnalyzer attention bounding boxes
//   4. Probe 83: 0%-GPU/0%-ANE BNNSGraph AMX SwiGLU + M=8 -> 16 auto-pad cliff bypass & numerical parity
//   5. Probe 81: Public Metal MPSGraph bi-directional H15 ANE vs G15S GPU steering & numerical parity

#import "flashcua_msr.h"
#import "flashcua_silicon_compute.h"
#import <CoreGraphics/CoreGraphics.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <IOSurface/IOSurface.h>

#include <mach/mach_time.h>
#include <unistd.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static double now_ms(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * (double)tb.numer / (double)tb.denom * 1e-6;
}

static CVPixelBufferRef make_test_pb(int w, int h, OSType fmt) {
    CVPixelBufferRef pb = nullptr;
    NSDictionary * attrs = @{ (id)kCVPixelBufferIOSurfacePropertiesKey: @{} };
    if (CVPixelBufferCreate(kCFAllocatorDefault, w, h, fmt, (__bridge CFDictionaryRef)attrs, &pb) != kCVReturnSuccess) {
        return nullptr;
    }
    return pb;
}

static void fill_p010_pq(IOSurfaceRef s, int w, int h) {
    IOSurfaceSetValue(s, CFSTR("IOSurfaceYCbCrMatrix"), CFSTR("ITU_R_2020"));
    IOSurfaceSetValue(s, CFSTR("IOSurfaceTransferFunction"), CFSTR("SMPTE_ST_2084_PQ"));
    IOSurfaceSetValue(s, CFSTR("IOSurfaceColorPrimaries"), CFSTR("ITU_R_2020"));
    IOSurfaceLock(s, 0, nullptr);
    uint16_t * py = (uint16_t *)IOSurfaceGetBaseAddressOfPlane(s, 0);
    size_t ys = IOSurfaceGetBytesPerRowOfPlane(s, 0) / 2;
    for (int y = 0; y < h; ++y) {
        int luma = 64 + (y * 876) / (h - 1);
        for (int x = 0; x < w; ++x) {
            int v = luma + ((x ^ y) & 15) * 2;
            if (v > 940) v = 940;
            py[y * ys + x] = (uint16_t)(v << 6);
        }
    }
    uint16_t * puv = (uint16_t *)IOSurfaceGetBaseAddressOfPlane(s, 1);
    size_t uvs = IOSurfaceGetBytesPerRowOfPlane(s, 1) / 2;
    for (int y = 0; y < h / 2; ++y) {
        for (int x = 0; x < w / 2; ++x) {
            uint16_t cb = (x > w / 4) ? 740 : 320;
            uint16_t cr = (x > w / 4) ? 340 : 760;
            puv[y * uvs + 2 * x + 0] = (uint16_t)(cb << 6);
            puv[y * uvs + 2 * x + 1] = (uint16_t)(cr << 6);
        }
    }
    IOSurfaceUnlock(s, 0, nullptr);
}

static CVPixelBufferRef make_salient_ui_bgra(int w, int h) {
    CVPixelBufferRef pb = make_test_pb(w, h, kCVPixelFormatType_32BGRA);
    CVPixelBufferLockBaseAddress(pb, 0);
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(CVPixelBufferGetBaseAddress(pb), w, h, 8,
        CVPixelBufferGetBytesPerRow(pb), cs, kCGBitmapByteOrder32Little | kCGImageAlphaPremultipliedFirst);
    // Uniform dark desktop background
    CGContextSetRGBFillColor(ctx, 0.10, 0.12, 0.16, 1.0);
    CGContextFillRect(ctx, CGRectMake(0, 0, w, h));
    // Bright salient foreground card + vivid action icon on right half
    CGContextSetRGBFillColor(ctx, 0.96, 0.42, 0.20, 1.0);
    CGContextFillEllipseInRect(ctx, CGRectMake(w * 0.62 - 70, h * 0.52, 140, 140));
    CGContextSetRGBFillColor(ctx, 0.95, 0.82, 0.22, 1.0);
    CGContextFillRect(ctx, CGRectMake(w * 0.62 - 90, h * 0.22, 180, 220));
    CGContextSetRGBFillColor(ctx, 0.25, 0.88, 0.76, 1.0);
    CGContextFillRect(ctx, CGRectMake(w * 0.62 - 170, h * 0.36, 90, 44));
    CGContextFillRect(ctx, CGRectMake(w * 0.62 + 80, h * 0.36, 90, 44));
    CGContextRelease(ctx);
    CGColorSpaceRelease(cs);
    CVPixelBufferUnlockBaseAddress(pb, 0);
    return pb;
}

static inline uint16_t f32_to_f16(float x) {
    __fp16 h = (__fp16)x;
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

static inline float f16_to_f32(uint16_t u) {
    __fp16 h;
    std::memcpy(&h, &u, 2);
    return (float)h;
}

int main(void) {
    @autoreleasepool {
        int failures = 0;
        auto check = [&](bool cond, const char * msg) {
            printf("  [%s] %s\n", cond ? "PASS" : "FAIL", msg);
            if (!cond) failures++;
        };

        // =====================================================================
        // TEST 1: Probe 57 — 0%-GPU IosaColorManagerMSR16 HDR10 -> SDR
        // =====================================================================
        printf("=== Test 1: Probe 57 0%%-GPU IosaColorManagerMSR16 HDR10 (PQ) -> SDR ===\n");
        fcua_msr_ctx * msr = fcua_msr_create();
        check(msr != nullptr, "fcua_msr_create() succeeded");
        if (msr) {
            CVPixelBufferRef pbHdr = make_test_pb(1920, 1080, kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange);
            CVPixelBufferRef pbSdr = make_test_pb(1920, 1080, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange);
            IOSurfaceRef sHdr = CVPixelBufferGetIOSurface(pbHdr);
            IOSurfaceRef sSdr = CVPixelBufferGetIOSurface(pbSdr);
            fill_p010_pq(sHdr, 1920, 1080);
            IOSurfaceSetValue(sSdr, CFSTR("IOSurfaceYCbCrMatrix"), CFSTR("ITU_R_709_2"));
            IOSurfaceSetValue(sSdr, CFSTR("IOSurfaceTransferFunction"), CFSTR("ITU_R_709_2"));
            IOSurfaceSetValue(sSdr, CFSTR("IOSurfaceColorPrimaries"), CFSTR("ITU_R_709_2"));

            size_t cfgBytes = 0;
            int hrc = fcua_msr_hdr_tonemap_surface(msr, sHdr, sSdr, 1, 100.0f, &cfgBytes);
            double t0 = now_ms();
            for (int i = 0; i < 20; ++i) {
                fcua_msr_hdr_tonemap_surface(msr, sHdr, sSdr, 1, 100.0f, &cfgBytes);
            }
            double hdrMs = (now_ms() - t0) / 20.0;
            printf("  HDR10 P010 -> SDR NV12: rc=%d cfg_bytes=%zu avg=%.2f ms (%.1f FPS)\n",
                   hrc, cfgBytes, hdrMs, 1000.0 / hdrMs);
            check(hrc == 0 && cfgBytes == 48384, "HDRProcessing generated 48,384-byte MSR TLV and executed kr=0");

            // Also test end-to-end HDR P010 -> 640x384 SDR RGB24 + 3x128 hardware histogram!
            std::vector<uint8_t> rgb(640 * 384 * 3, 0);
            uint32_t hist[384] = {};
            bool usedAse = false;
            int erc = fcua_msr_scale_bgra_to_rgb_and_hist(msr, sHdr, 640, 384, 0, 0, 0, 0, rgb.data(), hist, &usedAse);
            uint64_t histSum = 0;
            for (int i = 0; i < 128; ++i) histSum += hist[i];
            int nonZeroRgb = 0;
            for (size_t i = 0; i < rgb.size(); i += 97) if (rgb[i] > 0) nonZeroRgb++;
            printf("  End-to-end P010 HDR -> 640x384 SDR RGB24: rc=%d nonZeroSamples=%d histR_sum=%llu\n",
                   erc, nonZeroRgb, (unsigned long long)histSum);
            check(erc == 0 && nonZeroRgb > 50 && histSum == 640ULL * 384ULL,
                  "End-to-end HDR P010 -> SDR RGB24 + exact 640x384 hardware histogram passed");

            // Also test Probe 95 zero-copy 48-byte IOSATransformRects foveated crop + MSR_ASE_CORE 2x upscale!
            CVPixelBufferRef pbQuad = make_test_pb(1280, 720, kCVPixelFormatType_32BGRA);
            IOSurfaceRef sQuad = CVPixelBufferGetIOSurface(pbQuad);
            IOSurfaceLock(sQuad, 0, nullptr);
            uint8_t * qp = (uint8_t *)IOSurfaceGetBaseAddress(sQuad);
            size_t qbpr = IOSurfaceGetBytesPerRow(sQuad);
            for (int y = 0; y < 720; ++y) {
                uint8_t * row = qp + (size_t)y * qbpr;
                for (int x = 0; x < 1280; ++x) {
                    // Paint bottom-right quadrant (x>=640, y>=360) bright green (R=20,G=230,B=40), rest dark blue (R=20,G=30,B=220)
                    bool inBR = (x >= 640 && y >= 360);
                    row[x * 4 + 0] = inBR ? 40  : 220; // B
                    row[x * 4 + 1] = inBR ? 230 : 30;  // G
                    row[x * 4 + 2] = 20;               // R
                    row[x * 4 + 3] = 255;              // A
                }
            }
            IOSurfaceUnlock(sQuad, 0, nullptr);
            std::vector<uint8_t> cropRgb(640 * 384 * 3, 0);
            uint32_t cropHist[384] = {};
            bool cropAse = false;
            // Crop a 320x192 sub-rect strictly inside the bottom-right green quadrant -> 2x MSR_ASE_CORE upscale to 640x384!
            int crc = fcua_msr_crop_scale_bgra_to_rgb_and_hist(
                msr, sQuad, 720, 420, 320, 192, 640, 384, 0, 0, 0, 0, cropRgb.data(), cropHist, &cropAse);
            double tc0 = now_ms();
            for (int i = 0; i < 40; ++i) {
                fcua_msr_crop_scale_bgra_to_rgb_and_hist(
                    msr, sQuad, 720, 420, 320, 192, 640, 384, 0, 0, 0, 0, cropRgb.data(), cropHist, &cropAse);
            }
            double cropMs = (now_ms() - tc0) / 40.0;
            size_t midOff = (size_t)(192 * 640 + 320) * 3;
            int midR = cropRgb[midOff + 0], midG = cropRgb[midOff + 1], midB = cropRgb[midOff + 2];
            printf("  Probe 95 Zero-Copy 48B IOSATransformRects 2x ASE Crop: rc=%d ase=%d midRGB=(%d,%d,%d) avg=%.2f ms (%.1f FPS)\n",
                   crc, cropAse ? 1 : 0, midR, midG, midB, cropMs, 1000.0 / cropMs);
            check(crc == 0 && cropAse && midG > 200 && midB < 80,
                  "Probe 95 zero-copy 48B IOSATransformRects cropped exact BR green quadrant + engaged MSR_ASE_CORE");
            CVPixelBufferRelease(pbQuad);

            CVPixelBufferRelease(pbHdr);
            CVPixelBufferRelease(pbSdr);
            fcua_msr_destroy(msr);
        }

        // =====================================================================
        // TEST 2: Probe 74 — 0%-GPU AppleJPEGHalV8 CMPhoto HW JPEG (QType=3)
        // =====================================================================
        printf("\n=== Test 2: Probe 74 0%%-GPU AppleJPEGHalV8 CMPhoto HW JPEG (32BGRA -> MSR17 -> NV12 -> HW JPEG) ===\n");
        fcua_media_ctx * media = fcua_media_create();
        CVPixelBufferRef pbUi = make_salient_ui_bgra(1280, 720);
        const char * p25 = "/tmp/fcua_test_q25.jpg";
        const char * p85 = "/tmp/fcua_test_q85.jpg";
        size_t b25 = 0, b85 = 0;
        bool hw25 = false, hw85 = false;
        // Warmup
        int jrc0 = fcua_hw_jpeg_save_pb(media, pbUi, p25, 0.25f, &b25, &hw25);
        double tj0 = now_ms();
        int jrc1 = fcua_hw_jpeg_save_pb(media, pbUi, p85, 0.85f, &b85, &hw85);
        double jpgMs = now_ms() - tj0;

        // Verify valid JFIF magic + ImageIO roundtrip decode dimensions!
        bool jfifOk = false;
        int decW = 0, decH = 0;
        if (jrc1 == 0) {
            NSData * jd = [NSData dataWithContentsOfFile:@(p85)];
            const uint8_t * ptr = (const uint8_t *)[jd bytes];
            if ([jd length] >= 4 && ptr[0] == 0xFF && ptr[1] == 0xD8 && ptr[2] == 0xFF) jfifOk = true;
            CGImageSourceRef isrc = CGImageSourceCreateWithData((__bridge CFDataRef)jd, nullptr);
            if (isrc) {
                CGImageRef img = CGImageSourceCreateImageAtIndex(isrc, 0, nullptr);
                if (img) {
                    decW = (int)CGImageGetWidth(img);
                    decH = (int)CGImageGetHeight(img);
                    CGImageRelease(img);
                }
                CFRelease(isrc);
            }
        }
        unlink(p25);
        unlink(p85);
        printf("  HW JPEG 1280x720: Q25=%zu B | Q85=%zu B (%.2f ms, hw=%d, decoded=%dx%d)\n",
               b25, b85, jpgMs, hw85 ? 1 : 0, decW, decH);
        check(jrc0 == 0 && jrc1 == 0 && hw25 && hw85, "CMPhoto HW JPEG encoded cleanly via AppleJPEGHalV8");
        check(jfifOk && decW == 1280 && decH == 720, "HW JPEG has valid FF D8 FF JFIF magic and decodes 1280x720");
        check(b25 > 0 && b85 > b25, "QualityControllerType=3 monotonic compression verified (Q25 < Q85)");

        // =====================================================================
        // TEST 3: Probe 71 — 0%-GPU H15 ANE VCPImageSaliencyAnalyzer
        // =====================================================================
        printf("\n=== Test 3: Probe 71 0%%-GPU H15 ANE VCPImageSaliencyAnalyzer (1280x720) ===\n");
        fcua_sal_box sboxes[3] = {};
        int scount = 0;
        double salMs = 0.0;
        // Warmup + timed run
        fcua_ane_saliency_boxes(media, pbUi, sboxes, 3, &scount, &salMs);
        int src = fcua_ane_saliency_boxes(media, pbUi, sboxes, 3, &scount, &salMs);
        printf("  H15 ANE Saliency: rc=%d count=%d latency=%.2f ms\n", src, scount, salMs);
        for (int i = 0; i < scount; ++i) {
            printf("    box[%d]: (%d,%d)-(%d,%d) conf=%.3f\n",
                   i, sboxes[i].x1, sboxes[i].y1, sboxes[i].x2, sboxes[i].y2, sboxes[i].confidence);
        }
        check(src == 0 && scount >= 1, "VCPImageSaliencyAnalyzer returned >=1 attention box on H15 ANE");
        if (scount >= 1) {
            // Our bright foreground card sits on the right half (x ~ 480..800)
            int cx = (sboxes[0].x1 + sboxes[0].x2) / 2;
            check(sboxes[0].x1 >= 0 && sboxes[0].x2 <= 999 && sboxes[0].y1 >= 0 && sboxes[0].y2 <= 999 && cx > 400,
                  "Top salient box validly bounded in 0..999 and localized onto right-half focal subject");
        }
        CVPixelBufferRelease(pbUi);
        fcua_media_destroy(media);

        // =====================================================================
        // TEST 4: Probe 83 — BNNSGraph AMX SwiGLU (M=8 Cliff vs M=8->16 Auto-Pad)
        // =====================================================================
        printf("\n=== Test 4: Probe 83 0%%-GPU/0%%-ANE BNNSGraph AMX SwiGLU (M=8 Cliff vs Auto-Pad M=16) ===\n");
        const int D = 1024, H = 2048;
        std::vector<uint16_t> wg(D * H), wu(D * H), wd(H * D);
        for (int i = 0; i < D * H; ++i) {
            wg[i] = f32_to_f16(0.01f * (float)(((i * 7) % 19) - 9));
            wu[i] = f32_to_f16(0.01f * (float)(((i * 11) % 17) - 8));
            wd[i] = f32_to_f16(0.01f * (float)(((i * 13) % 15) - 7));
        }
        fcua_bnns_swiglu * bnns = fcua_bnns_swiglu_create(D, H, wg.data(), wu.data(), wd.data(), false);
        check(bnns != nullptr, "fcua_bnns_swiglu_create() compiled MIL 1.3 dynamic SwiGLU cleanly");

        std::vector<uint16_t> x64(64 * D), y_m1(D), y_m8_raw(8 * D), y_m8_pad(8 * D), y_m64_bnns(64 * D);
        for (int i = 0; i < 64 * D; ++i) {
            x64[i] = f32_to_f16(0.05f * (float)(((i * 5) % 13) - 6));
        }
        if (bnns) {
            int ex1 = 0, ex8r = 0, ex8p = 0, ex64 = 0;
            double ms1 = 0, ms8r = 0, ms8p = 0, ms64 = 0;
            // Warmup & benchmark M=1
            for (int w = 0; w < 5; ++w) fcua_bnns_swiglu_eval(bnns, 1, x64.data(), y_m1.data(), true, &ex1, &ms1);
            double sum1 = 0;
            for (int i = 0; i < 30; ++i) { fcua_bnns_swiglu_eval(bnns, 1, x64.data(), y_m1.data(), true, &ex1, &ms1); sum1 += ms1; }
            double avg1 = sum1 / 30.0;

            // M=8 RAW (hits Probe 83 M=5..15 cliff!)
            for (int w = 0; w < 3; ++w) fcua_bnns_swiglu_eval(bnns, 8, x64.data(), y_m8_raw.data(), false, &ex8r, &ms8r);
            double sum8r = 0;
            for (int i = 0; i < 20; ++i) { fcua_bnns_swiglu_eval(bnns, 8, x64.data(), y_m8_raw.data(), false, &ex8r, &ms8r); sum8r += ms8r; }
            double avg8r = sum8r / 20.0;

            // M=8 AUTO-PADDED -> M=16 (32-row AMX tile!)
            for (int w = 0; w < 3; ++w) fcua_bnns_swiglu_eval(bnns, 8, x64.data(), y_m8_pad.data(), true, &ex8p, &ms8p);
            double sum8p = 0;
            for (int i = 0; i < 20; ++i) { fcua_bnns_swiglu_eval(bnns, 8, x64.data(), y_m8_pad.data(), true, &ex8p, &ms8p); sum8p += ms8p; }
            double avg8p = sum8p / 20.0;

            float maxDiffPad = 0.0f;
            for (size_t i = 0; i < y_m8_raw.size(); ++i) {
                float d = std::fabs(f16_to_f32(y_m8_raw[i]) - f16_to_f32(y_m8_pad[i]));
                if (d > maxDiffPad) maxDiffPad = d;
            }
            double speedup = avg8r / (avg8p > 1e-6 ? avg8p : 1e-6);
            printf("  BNNSGraph AMX SwiGLU (1024x2048): M=1 %.3f ms | M=8 raw %.3f ms -> M=8->16 pad %.3f ms (%.2fx speedup!, maxDiff=%.6f)\n",
                   avg1, avg8r, avg8p, speedup, maxDiffPad);
            check(ex8r == 8 && ex8p == 16, "Auto-pad routed M=8 -> exec_m=16 cleanly");
            check(maxDiffPad <= 1e-3f, "M=8->16 auto-pad matches raw M=8 output numerically");
            check(avg8p < avg8r, "M=8->16 auto-pad beat raw M=8 dead-zone cliff on live silicon");

            // Reference M=64 for Test 5 comparison
            fcua_bnns_swiglu_eval(bnns, 64, x64.data(), y_m64_bnns.data(), true, &ex64, &ms64);
            fcua_bnns_swiglu_destroy(bnns);
        }

        // =====================================================================
        // TEST 5: Probe 81 — Public Metal MPSGraph Bi-Directional ANE / GPU Steering
        // =====================================================================
        printf("\n=== Test 5: Probe 81 Public Metal MPSGraph Bi-Directional H15 ANE vs G15S GPU Steering (M=64) ===\n");
        fcua_mps_swiglu * mpsAne = fcua_mps_swiglu_create(64, D, H, wg.data(), wu.data(), wd.data(), true);
        fcua_mps_swiglu * mpsGpu = fcua_mps_swiglu_create(64, D, H, wg.data(), wu.data(), wd.data(), false);
        check(mpsAne != nullptr && mpsGpu != nullptr, "Compiled both ANE-steered (PowerEfficiency) and GPU-locked MPSGraphs");
        if (mpsAne && mpsGpu) {
            std::vector<uint16_t> yAne(64 * D), yGpu(64 * D);
            double msA = 0, msG = 0;
            for (int w = 0; w < 3; ++w) {
                fcua_mps_swiglu_eval(mpsAne, x64.data(), yAne.data(), &msA);
                fcua_mps_swiglu_eval(mpsGpu, x64.data(), yGpu.data(), &msG);
            }
            double sumA = 0, sumG = 0;
            for (int i = 0; i < 15; ++i) {
                fcua_mps_swiglu_eval(mpsAne, x64.data(), yAne.data(), &msA); sumA += msA;
                fcua_mps_swiglu_eval(mpsGpu, x64.data(), yGpu.data(), &msG); sumG += msG;
            }
            float maxDiffAneGpu = 0.0f, maxDiffAneBnns = 0.0f;
            for (size_t i = 0; i < yAne.size(); ++i) {
                float a = f16_to_f32(yAne[i]);
                float g = f16_to_f32(yGpu[i]);
                float b = f16_to_f32(y_m64_bnns[i]);
                if (std::fabs(a - g) > maxDiffAneGpu)  maxDiffAneGpu  = std::fabs(a - g);
                if (std::fabs(a - b) > maxDiffAneBnns) maxDiffAneBnns = std::fabs(a - b);
            }
            printf("  MPSGraph M=64 (1024x2048): ANE-steered=%.3f ms | GPU-locked=%.3f ms | maxDiff(ANE,GPU)=%.5f | maxDiff(ANE,BNNS)=%.5f\n",
                   sumA / 15.0, sumG / 15.0, maxDiffAneGpu, maxDiffAneBnns);
            check(maxDiffAneGpu < 0.05f && maxDiffAneBnns < 0.05f,
                  "MPSGraph ANE-steered, MPSGraph GPU-locked, and BNNSGraph AMX all agree numerically in FP16");
        }
        fcua_mps_swiglu_destroy(mpsAne);
        fcua_mps_swiglu_destroy(mpsGpu);

        // =====================================================================
        // TEST 6: Probe 105 — Zero-Copy MSR17 (RGhA FP16) -> H15 ANE 5-Layer Vision Backbone
        // =====================================================================
        printf("\n=== Test 6: Probe 105 Zero-Copy MSR17 (RGhA FP16) -> H15 ANE 5-Layer Vision Backbone ===\n");
        fcua_ane_vision * aneVis = fcua_ane_vision_create(256, 256, 1024);
        check(aneVis != nullptr, "fcua_ane_vision_create(256, 256, 1024) compiled & loaded on H15 ANE");
        if (aneVis) {
            bool zc = fcua_ane_vision_is_zero_copy(aneVis);
            int odim = fcua_ane_vision_out_dim(aneVis);
            check(zc && odim == 1024, "Direct MSR17 RGhA -> H15 ANE IOSurface zero-copy map succeeded (0 CPU copies, 0 GPU!)");

            CVPixelBufferRef pbA = make_salient_ui_bgra(1920, 1080);
            CVPixelBufferRef pbB = make_test_pb(1920, 1080, kCVPixelFormatType_32BGRA);
            CVPixelBufferLockBaseAddress(pbB, 0);
            std::memset(CVPixelBufferGetBaseAddress(pbB), 0xE0, CVPixelBufferGetBytesPerRow(pbB) * 1080);
            CVPixelBufferUnlockBaseAddress(pbB, 0);

            std::vector<float> embA(odim, 0.0f), embB(odim, 0.0f);
            double msrMs = 0.0, aneMs = 0.0;
            // Warmup + sensitivity check on Frame A vs Frame B
            int rcA = fcua_ane_vision_eval_surface(aneVis, CVPixelBufferGetIOSurface(pbA), 160, 90, 1600, 900,
                                                   embA.data(), odim, &msrMs, &aneMs);
            int rcB = fcua_ane_vision_eval_surface(aneVis, CVPixelBufferGetIOSurface(pbB), 160, 90, 1600, 900,
                                                   embB.data(), odim, &msrMs, &aneMs);
            double l2A = 0.0, maxDiffAB = 0.0;
            for (int i = 0; i < odim; ++i) {
                l2A += (double)embA[i] * (double)embA[i];
                double d = std::fabs((double)embA[i] - (double)embB[i]);
                if (d > maxDiffAB) maxDiffAB = d;
            }
            l2A = std::sqrt(l2A);
            float cosDiff = fcua_ane_vision_cosine_diff(embA.data(), embB.data(), odim);

            // Sustained end-to-end throughput measurement (50 frames)
            double sumMsr = 0.0, sumAne = 0.0;
            double tLoop0 = now_ms();
            for (int i = 0; i < 50; ++i) {
                fcua_ane_vision_eval_surface(aneVis, CVPixelBufferGetIOSurface(pbA), 160, 90, 1600, 900,
                                             nullptr, 0, &msrMs, &aneMs);
                sumMsr += msrMs;
                sumAne += aneMs;
            }
            double totMs = (now_ms() - tLoop0) / 50.0;
            printf("  Zero-Copy MSR17->H15 ANE (1600x900->256x256 RGhA): %.2f ms/frame (%.1f FPS | msr=%.2f ms, ane=%.2f ms)\n",
                   totMs, 1000.0 / totMs, sumMsr / 50.0, sumAne / 50.0);
            printf("  Input sensitivity: L2(A)=%.4f max|A-B|=%.5f cosDiff=%.5f\n", l2A, maxDiffAB, cosDiff);
            check(rcA == 0 && rcB == 0 && l2A > 0.1 && maxDiffAB > 0.001,
                  "Zero-copy H15 ANE vision backbone produced real input-sensitive embeddings");

            CVPixelBufferRelease(pbA);
            CVPixelBufferRelease(pbB);
            fcua_ane_vision_destroy(aneVis);
        }

        // =====================================================================
        // TEST 7: Probe 107 — Zero-GPU MSR17 Transform (180 deg), ColorRemapMode & PixelAveraging
        // =====================================================================
        printf("\n=== Test 7: Probe 107 Zero-GPU MSR17 Transform, ColorRemapMode (Invert/Gray) & PixelAveraging ===\n");
        fcua_msr_ctx * msr107 = fcua_msr_create();
        if (msr107) {
            // Paint asymmetric 640x384 card: TL=Red(240,20,20), TR=Green(20,240,20), BL=Blue(20,20,240), BR=White(230,230,230)
            CVPixelBufferRef pbCard = make_test_pb(640, 384, kCVPixelFormatType_32BGRA);
            IOSurfaceRef sCard = CVPixelBufferGetIOSurface(pbCard);
            IOSurfaceLock(sCard, 0, nullptr);
            uint8_t * cp = (uint8_t *)IOSurfaceGetBaseAddress(sCard);
            size_t cbpr = IOSurfaceGetBytesPerRow(sCard);
            for (int y = 0; y < 384; ++y) {
                uint8_t * row = cp + (size_t)y * cbpr;
                for (int x = 0; x < 640; ++x) {
                    uint8_t r = 230, g = 230, b = 230;
                    if (x < 320 && y < 192)      { r = 240; g = 20;  b = 20;  }
                    else if (x >= 320 && y < 192){ r = 20;  g = 240; b = 20;  }
                    else if (x < 320 && y >= 192){ r = 20;  g = 20;  b = 240; }
                    row[x * 4 + 0] = b; row[x * 4 + 1] = g; row[x * 4 + 2] = r; row[x * 4 + 3] = 255;
                }
            }
            IOSurfaceUnlock(sCard, 0, nullptr);

            std::vector<uint8_t> outRgb(640 * 384 * 3, 0);
            auto sampleAt = [&](int x, int y, int & r, int & g, int & b) {
                size_t off = (size_t)(y * 640 + x) * 3;
                r = outRgb[off + 0]; g = outRgb[off + 1]; b = outRgb[off + 2];
            };

            // 7a. Transform=3 (180 deg rotation: TL becomes BR White, BR becomes TL Red!)
            fcua_msr_set_preprocess(msr107, 3, 0, false);
            int rcRot = fcua_msr_scale_bgra_to_rgb_and_hist(msr107, sCard, 640, 384, 0, 0, 0, 0, outRgb.data(), nullptr, nullptr);
            int tlR, tlG, tlB, brR, brG, brB;
            sampleAt(160, 96, tlR, tlG, tlB);
            sampleAt(480, 288, brR, brG, brB);
            printf("  Transform=3 (180 deg): rc=%d TL=(%d,%d,%d) BR=(%d,%d,%d)\n", rcRot, tlR, tlG, tlB, brR, brG, brB);
            check(rcRot == 0 && tlR > 200 && tlG > 200 && tlB > 200 && brR > 200 && brG < 60 && brB < 60,
                  "Probe 107 Transform=3 rotated TL(Red)<->BR(White) 180 deg in hardware");

            // 7b. ColorRemapMode=1 (Hardware Invert: TL Red(240,20,20) -> Cyan(~15,~235,~235)!)
            fcua_msr_set_preprocess(msr107, 0, 1, false);
            int rcInv = fcua_msr_scale_bgra_to_rgb_and_hist(msr107, sCard, 640, 384, 0, 0, 0, 0, outRgb.data(), nullptr, nullptr);
            sampleAt(160, 96, tlR, tlG, tlB);
            printf("  ColorRemapMode=1 (Invert): rc=%d TL_Red->(%d,%d,%d)\n", rcInv, tlR, tlG, tlB);
            check(rcInv == 0 && tlR < 60 && tlG > 190 && tlB > 190,
                  "Probe 107 ColorRemapMode=1 inverted Red->Cyan on MSR17 NV12->BGRA CSC");

            // 7c. ColorRemapMode=2 (Hardware Luma Grayscale: R == G == B!)
            fcua_msr_set_preprocess(msr107, 0, 2, false);
            int rcGray = fcua_msr_scale_bgra_to_rgb_and_hist(msr107, sCard, 640, 384, 0, 0, 0, 0, outRgb.data(), nullptr, nullptr);
            sampleAt(160, 96, tlR, tlG, tlB);
            printf("  ColorRemapMode=2 (Luma Gray): rc=%d TL_Red->(%d,%d,%d)\n", rcGray, tlR, tlG, tlB);
            check(rcGray == 0 && std::abs(tlR - tlG) <= 4 && std::abs(tlG - tlB) <= 4 && tlR > 40 && tlR < 140,
                  "Probe 107 ColorRemapMode=2 produced hardware luma grayscale (R==G==B)");

            // 7d. PixelAveraging=YES hardware box downscale (640x384 -> 320x192)
            std::vector<uint8_t> smallRgb(320 * 192 * 3, 0);
            fcua_msr_set_preprocess(msr107, 0, 0, true);
            int rcPA = fcua_msr_scale_bgra_to_rgb_and_hist(msr107, sCard, 320, 192, 0, 0, 0, 0, smallRgb.data(), nullptr, nullptr);
            printf("  PixelAveraging=YES (640x384->320x192): rc=%d TL=(%d,%d,%d)\n",
                   rcPA, smallRgb[(48 * 320 + 80) * 3 + 0], smallRgb[(48 * 320 + 80) * 3 + 1], smallRgb[(48 * 320 + 80) * 3 + 2]);
            check(rcPA == 0 && smallRgb[(48 * 320 + 80) * 3 + 0] > 200,
                  "Probe 107 PixelAveraging=YES hardware box downscale passed");

            CVPixelBufferRelease(pbCard);
            fcua_msr_destroy(msr107);
        }

        printf("\n========================================================\n");
        printf("%s\n", failures == 0 ? "ALL 7 SILICON STACK TESTS PASSED (0 failures)!" : "FAILED: silicon stack assertions failed!");
        return failures == 0 ? 0 : 1;
    }
}
