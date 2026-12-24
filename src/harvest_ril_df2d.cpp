// harvest_ril_df2d.cpp — Harvest exact vision-conditioned hc_mixed target features + top-32 logits
// from Qwen4-35B-A3B-Cyber across Aim Trainer & Desktop UI screenshots for DFlash2 RIL LoRA training!
//
// Writes standard DF2D v1 format directly consumed by /Volumes/External NVMe/Models/scripts/train_dflash2_lora.py.
// Layout per sequence (seq_len = 140):
//   [0 .. 111]  : 112 vision embeddings (448x256, 14x8 grid, exact 2D M-RoPE)
//   [112 .. 122]: 11 suffix tokens (<|vision_end|><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n«)
//   [123 .. 139]: 17 RIL completion tokens (e.g. click!384,712»<|im_end|> + padding)
// So at training time with --ctx-len 122, st=122 is '«' (seeing all 112 vision + 10 suffix hc_mixed features!)
// and DFlash2 learns to decode the entire RIL action (click!X,Y», double!X,Y», type!"...", key!..., noop!») in 1-2 blocks!

#include "llama.h"
#include "llama-ext.h"
#include "common.h"
#include "ggml.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

struct df2d_header {
    char     magic[4];       // "DF2D"
    uint32_t version;        // 1
    uint32_t n_seqs;
    uint32_t seq_len;
    uint32_t n_extract;
    uint32_t n_embd;
    uint32_t top_k;
    uint32_t n_vocab;
    int32_t  mask_tok;
    int32_t  target_layers[8];
};

static void fill_rect(std::vector<uint8_t> & rgb, int w, int h, int x0, int y0, int rw, int rh,
                      uint8_t r, uint8_t g, uint8_t b) {
    int x1 = std::min(w, x0 + rw), y1 = std::min(h, y0 + rh);
    x0 = std::max(0, x0); y0 = std::max(0, y0);
    for (int y = y0; y < y1; ++y) {
        uint8_t * row = rgb.data() + (size_t) y * w * 3;
        for (int x = x0; x < x1; ++x) {
            row[x * 3 + 0] = r; row[x * 3 + 1] = g; row[x * 3 + 2] = b;
        }
    }
}

static void make_aim_rgb(int w, int h, float tx, float ty, float r_scale, int bg_var, std::vector<uint8_t> & rgb) {
    rgb.resize((size_t) w * h * 3);
    const uint8_t bR = (uint8_t) std::clamp(43  + bg_var, 20, 80);
    const uint8_t bG = (uint8_t) std::clamp(135 + bg_var, 100, 170);
    const uint8_t bB = (uint8_t) std::clamp(209 - bg_var / 2, 160, 235);
    const float cx = w * tx, cy = h * ty;
    const float r  = std::max(8.0f, std::min(w, h) * 0.074f * r_scale);
    const float r1 = r * r, r2 = (r * 0.75f) * (r * 0.75f), r3 = (r * 0.45f) * (r * 0.45f), r4 = (r * 0.20f) * (r * 0.20f);
    for (int y = 0; y < h; ++y) {
        float dy = (float) y - cy, dy2 = dy * dy;
        uint8_t * row = rgb.data() + (size_t) y * w * 3;
        for (int x = 0; x < w; ++x) {
            float dx = (float) x - cx, d2 = dx * dx + dy2;
            uint8_t R = bR, G = bG, B = bB;
            if (d2 <= r4)      { R = 148; G = 194; B = 227; }
            else if (d2 <= r3) { R = 255; G = 255; B = 255; }
            else if (d2 <= r2) { R = 148; G = 194; B = 227; }
            else if (d2 <= r1) { R = 255; G = 255; B = 255; }
            row[x * 3 + 0] = R; row[x * 3 + 1] = G; row[x * 3 + 2] = B;
        }
    }
}

// Synthetic desktop form (dark & light themes, inputs, buttons, status banners) so DFlash2 v3
// learns EVERY desktop RIL verb: click/double/right/move/drag/scroll/type/key/noop/done/fail!
static void make_desktop_rgb(int w, int h, std::mt19937 & rng, std::vector<uint8_t> & rgb,
                             int & out_bx, int & out_by, std::string & out_color_name, bool show_done_banner) {
    const bool dark = (rng() % 2 == 0);
    rgb.assign((size_t) w * h * 3, dark ? 28 : 245);
    // Sidebar
    fill_rect(rgb, w, h, 0, 0, w / 5, h, dark ? 38 : 230, dark ? 42 : 234, dark ? 50 : 240);
    // Top titlebar
    fill_rect(rgb, w, h, 0, 0, w, h / 10, dark ? 22 : 40, dark ? 24 : 44, dark ? 30 : 52);
    // 3 input boxes (focused blue border on box 0 half the time)
    for (int i = 0; i < 3; ++i) {
        int bx = w / 3, by = h / 5 + i * (h / 5);
        uint8_t br = (i == 0 && !show_done_banner) ? 55 : (dark ? 75 : 160);
        uint8_t bg = (i == 0 && !show_done_banner) ? 135 : (dark ? 80 : 165);
        uint8_t bb = (i == 0 && !show_done_banner) ? 245 : (dark ? 90 : 175);
        fill_rect(rgb, w, h, bx - 2, by - 2, w / 2 + 4, h / 10 + 4, br, bg, bb);
        fill_rect(rgb, w, h, bx, by, w / 2, h / 10, dark ? 48 : 255, dark ? 52 : 255, dark ? 60 : 255);
    }
    if (show_done_banner) {
        fill_rect(rgb, w, h, w / 4, (int) (h * 0.80f), w / 2, h / 8, 28, 165, 85);
    }
    // Highlighted target button at random position
    struct Col { const char * name; uint8_t r, g, b; };
    const Col cols[3] = { {"blue", 45, 125, 240}, {"green", 38, 175, 96}, {"red", 225, 68, 68} };
    const auto & col = cols[rng() % 3];
    out_color_name = col.name;
    int bw = w / 6, bh = h / 9;
    int x0 = (int) (w * 0.12f) + (int) (rng() % std::max(1, (int) (w * 0.72f) - bw));
    int y0 = (int) (h * 0.15f) + (int) (rng() % std::max(1, (int) (h * 0.62f) - bh));
    fill_rect(rgb, w, h, x0, y0, bw, bh, col.r, col.g, col.b);
    out_bx = (int) ((x0 + bw * 0.5f) / w * 999.0f);
    out_by = (int) ((y0 + bh * 0.5f) / h * 999.0f);
}

static llama_token argmax_logits(const float * logits, int32_t n_vocab) {
    int32_t best = 0; float bv = logits[0];
    for (int32_t i = 1; i < n_vocab; ++i) {
        if (logits[i] > bv) { bv = logits[i]; best = i; }
    }
    return best;
}

int main(int argc, char ** argv) {
    const char * home_env = std::getenv("HOME");
    std::string model_path  = std::string(home_env ? home_env : "") + "/.local/share/qwen4-engine/models/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf";
    std::string mmproj_path = "/Volumes/External NVMe/Models/mmproj-Qwen4-35B-A3B-F16.gguf";
    std::string out_path    = "/Volumes/External NVMe/tmp/flashcua/ril_vision_df2d.bin";
    int n_seqs              = 160;
    int top_k               = 32;
    int img_w               = 448;
    int img_h               = 256; // 14x8 = 112 image tokens

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if      (a == "-o" && i + 1 < argc)        out_path    = argv[++i];
        else if (a == "--n-seqs" && i + 1 < argc)  n_seqs      = std::atoi(argv[++i]);
        else if (a == "--mmproj" && i + 1 < argc)  mmproj_path = argv[++i];
    }

    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
    }, nullptr);
    mtmd_helper_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
    }, nullptr);

    common_params params;
    params.model.path = model_path;
    params.n_gpu_layers = 99;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    params.warmup = false;
    params.cpuparams.n_threads = 6;
    params.cpuparams_batch.n_threads = 6;
    params.n_ctx = 4096;
    params.n_batch = 1024;
    params.n_ubatch = 512;
    params.n_parallel = 2;
    params.kv_unified = true;
    params.fit_params = false;
    params.cache_type_k = GGML_TYPE_Q4_0;
    params.cache_type_v = GGML_TYPE_Q4_0;

    llama_backend_init();
    auto llama_init = common_init_from_params(params);
    llama_model * model = llama_init->model();
    llama_context * ctx = llama_init->context();
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    const int32_t n_embd  = llama_model_n_embd(model);
    const int32_t n_embd_inp = llama_model_n_embd_inp(model);
    const int32_t mask_tok = llama_vocab_mask(vocab) >= 0 ? llama_vocab_mask(vocab) : 248077;

    // Enable exact DFlash2 target feature extraction (hc_mixed at layers 20,24,28,32,36)
    const std::vector<int32_t> target_layers = { 20, 24, 28, 32, 36 };
    const size_t n_extract = target_layers.size();
    llama_set_embeddings_layer_inp_attn(ctx, true);
    for (int32_t lid : target_layers) {
        llama_set_embeddings_layer_inp(ctx, (uint32_t) lid, true);
    }

    mtmd_context_params mparams = mtmd_context_params_default();
    mparams.use_gpu = true;
    mparams.n_threads = 6;
    mparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    mparams.warmup = false;
    mparams.media_marker = "<__media__>";
    mtmd_context * mctx = mtmd_init_from_file(mmproj_path.c_str(), model, mparams);
    const bool use_mrope = mtmd_decode_use_mrope(mctx);

    // Split template into Chunk 0 (prefix) and Chunk 2 (suffix ending at «)
    const std::string sys =
        "macOS desktop agent. Output ONLY ONE RIL command in « » per screenshot. No prose.\n"
        "Coords X,Y in 0..999 (0,0 top-left, 999,999 bottom-right).\n"
        "Commands: «click!X,Y» «double!X,Y» «right!X,Y» «middle!X,Y» «move!X,Y» «drag!X1,Y1,X2,Y2» «scroll!N,X,Y» «type!\"text\"» «key!cmd,a» «noop!» «done!\"summary\"» «fail!\"reason\"»";
    const std::string user_aim = "Click the bullseye target center.";
    auto split_tmpl = [&](const std::string & user_txt, llama_tokens & pre, llama_tokens & suf) {
        pre.clear(); suf.clear();
        std::string full = "<|im_start|>system\n" + sys + "<|im_end|>\n"
                           "<|im_start|>user\n" + user_txt + "<__media__><|im_end|>\n"
                           "<|im_start|>assistant\n<think>\n\n</think>\n\n«";
        std::vector<uint8_t> tiny(64 * 64 * 3, 128);
        mtmd_bitmap * bm = mtmd_bitmap_init(64, 64, tiny.data());
        mtmd_input_text it = { full.c_str(), full.size(), true, true };
        mtmd_input_chunks * chs = mtmd_input_chunks_init();
        const mtmd_bitmap * bms[1] = { bm };
        mtmd_tokenize(mctx, chs, &it, bms, 1);
        bool seen = false;
        for (size_t i = 0; i < mtmd_input_chunks_size(chs); ++i) {
            const mtmd_input_chunk * ch = mtmd_input_chunks_get(chs, i);
            if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_IMAGE) seen = true;
            else {
                size_t nt = 0;
                const llama_token * t = mtmd_input_chunk_get_tokens_text(ch, &nt);
                auto & dst = seen ? suf : pre;
                dst.insert(dst.end(), t, t + nt);
            }
        }
        mtmd_input_chunks_free(chs);
        mtmd_bitmap_free(bm);
    };

    llama_tokens pre_aim, suf_toks;
    split_tmpl(user_aim, pre_aim, suf_toks);

    // Pre-cache Aim Trainer Chunk 0 in seq 0!
    llama_memory_t mem = llama_get_memory(ctx);
    common_batch b0(ctx);
    for (size_t i = 0; i < pre_aim.size(); ++i) b0.add(pre_aim[i], (llama_pos) i, 0, false);
    llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b0.get());

    const int n_img_tok = (img_w / 32) * (img_h / 32); // 112
    const int n_suf     = (int) suf_toks.size();        // 11
    const int n_ril_max = 24;                           // full Pass-1 + Pass-2 span (st=123..133 covers click!X1X2X3,Y1Y2Y3»!)
    const int seq_len   = n_img_tok + n_suf + n_ril_max; // 112 + 11 + 24 = 147!
    const llama_token tok_im_end = common_tokenize(vocab, "<|im_end|>", false, true)[0];
    const llama_token tok_img_pad = 151655; // Qwen vision pad stand-in for DF2D token array

    std::ofstream ofs(out_path, std::ios::binary);
    df2d_header hdr = {};
    std::memcpy(hdr.magic, "DF2D", 4);
    hdr.version   = 1;
    hdr.n_seqs    = (uint32_t) n_seqs;
    hdr.seq_len   = (uint32_t) seq_len;
    hdr.n_extract = (uint32_t) n_extract;
    hdr.n_embd    = (uint32_t) n_embd;
    hdr.top_k     = (uint32_t) top_k;
    hdr.n_vocab   = (uint32_t) n_vocab;
    hdr.mask_tok  = mask_tok;
    for (size_t k = 0; k < n_extract; ++k) hdr.target_layers[k] = target_layers[k];
    ofs.write((const char *) &hdr, sizeof(hdr));

    std::fprintf(stderr, "[harvest] Starting %d vision-conditioned RIL sequences (seq_len=%d = %d img + %d suf + %d ril)\n",
                 n_seqs, seq_len, n_img_tok, n_suf, n_ril_max);

    std::mt19937 rng(20261224);
    std::uniform_real_distribution<float> dist_x(0.10f, 0.90f);
    std::uniform_real_distribution<float> dist_y(0.15f, 0.88f);
    std::uniform_real_distribution<float> dist_r(0.85f, 1.15f);

    std::vector<uint8_t> rgb;
    std::vector<int32_t>     seq_toks(seq_len);
    std::vector<ggml_fp16_t> hc_fp16((size_t) seq_len * n_extract * n_embd);
    std::vector<int32_t>     tk_ids((size_t) seq_len * top_k);
    std::vector<ggml_fp16_t> tk_val((size_t) seq_len * top_k);
    std::vector<int32_t>     vocab_idx((size_t) n_vocab);
    std::iota(vocab_idx.begin(), vocab_idx.end(), 0);

    auto extract_topk = [&](const float * logits, int row) {
        std::partial_sort(vocab_idx.begin(), vocab_idx.begin() + top_k, vocab_idx.end(),
                          [logits](int32_t a, int32_t b) { return logits[a] > logits[b]; });
        for (int k = 0; k < top_k; ++k) {
            tk_ids[(size_t) row * top_k + k] = vocab_idx[k];
            tk_val[(size_t) row * top_k + k] = ggml_fp32_to_fp16(logits[vocab_idx[k]]);
        }
    };

    const std::vector<std::string> type_samples = {
        "hello nei-chan", "flashcua-apple9", "https://github.com/GBMilady", "git status",
        "make all", "hello world", "test@example.com", "qwen4-cyber", "42", "meeting notes"
    };
    const std::vector<std::string> key_tasks = {
        "Press Command+A to select all text.",
        "Press Command+C to copy the selection.",
        "Press Command+V to paste.",
        "Press Return to submit.",
        "Press Tab to move to the next input field.",
        "Press Escape to close the popup.",
        "Press Command+Space to open Spotlight.",
        "Press Command+L to focus the browser address bar.",
        "Press Backspace to delete the last character."
    };

    auto t0 = std::chrono::steady_clock::now();
    for (int s = 0; s < n_seqs; ++s) {
        // 40% Aim Trainer (click!X,Y across full screen), 60% diverse multi-verb Desktop RIL!
        bool is_desktop = (s % 5 >= 2);
        std::string user_txt = user_aim;
        if (!is_desktop) {
            make_aim_rgb(img_w, img_h, dist_x(rng), dist_y(rng), dist_r(rng), (int) (rng() % 21) - 10, rgb);
        } else {
            int sub = s % 12;
            int bx, by; std::string col_name;
            bool show_done = (sub == 10);
            make_desktop_rgb(img_w, img_h, rng, rgb, bx, by, col_name, show_done);
            switch (sub) {
                case 0: case 1:
                    user_txt = "Click the " + col_name + " button."; break;
                case 2:
                    user_txt = "Double click the " + col_name + " button."; break;
                case 3:
                    user_txt = "Right click the " + col_name + " button."; break;
                case 4:
                    user_txt = "Move the cursor to the " + col_name + " button."; break;
                case 5:
                    user_txt = "Drag the " + col_name + " button to the bottom-right corner."; break;
                case 6:
                    user_txt = (rng() % 2 == 0) ? "Scroll down 5 steps in the center of the window." : "Scroll up 4 steps in the center of the window."; break;
                case 7: case 8:
                    user_txt = "The top text box is focused. Type \"" + type_samples[rng() % type_samples.size()] + "\" into it."; break;
                case 9:
                    user_txt = key_tasks[rng() % key_tasks.size()]; break;
                case 10:
                    user_txt = "The green confirmation banner at the bottom is now visible. Report task complete using done."; break;
                default:
                    user_txt = (rng() % 2 == 0)
                        ? "The page is still loading. Wait one frame using noop."
                        : "Click the purple Settings gear icon (if not present on screen, report fail).";
                    break;
            }
        }

        llama_pos prefix_n_pos = (llama_pos) pre_aim.size();
        llama_memory_seq_rm(mem, 1, -1, -1);
        if (!is_desktop) {
            llama_memory_seq_cp(mem, 0, 1, -1, -1);
        } else {
            llama_tokens pre_d, suf_d;
            split_tmpl(user_txt, pre_d, suf_d);
            common_batch bd(ctx);
            for (size_t i = 0; i < pre_d.size(); ++i) bd.add(pre_d[i], (llama_pos) i, 1, false);
            llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, bd.get());
            prefix_n_pos = (llama_pos) pre_d.size();
        }

        // Encode image on Metal GPU
        mtmd_bitmap * bm = mtmd_bitmap_init((uint32_t) img_w, (uint32_t) img_h, rgb.data());
        std::string marker = "<__media__>";
        mtmd_input_text it = { marker.c_str(), marker.size(), false, true };
        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
        const mtmd_bitmap * bms[1] = { bm };
        mtmd_tokenize(mctx, chunks, &it, bms, 1);
        const mtmd_input_chunk * img_ch = nullptr;
        for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
            if (mtmd_input_chunk_get_type(mtmd_input_chunks_get(chunks, i)) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                img_ch = mtmd_input_chunks_get(chunks, i); break;
            }
        }
        mtmd_encode_chunk(mctx, img_ch);
        float * embd = mtmd_get_output_embd(mctx);
        const llama_pos img_n_pos = mtmd_input_chunk_get_n_pos(img_ch);
        std::vector<mtmd_decoder_pos> rel_pos(n_img_tok);
        if (use_mrope) {
            mtmd_helper_image_get_decoder_pos(mtmd_input_chunk_get_tokens_image(img_ch), prefix_n_pos, rel_pos.data());
        }

        // Step A: Run fused [112 image + 11 suffix] batch (requesting logits on last suffix token '«'!)
        common_batch fused(ctx);
        for (int i = 0; i < n_img_tok; ++i) {
            llama_embd e = { embd + (size_t) i * n_embd_inp, 1, (size_t) n_embd_inp };
            llama_pos p[4] = { (llama_pos) rel_pos[i].t, (llama_pos) rel_pos[i].y, (llama_pos) rel_pos[i].x, (llama_pos) rel_pos[i].z };
            fused.add_embd(e, p, 1, false);
        }
        const llama_pos pos_after_img = prefix_n_pos + img_n_pos;
        for (int i = 0; i < n_suf; ++i) {
            const llama_pos sp = pos_after_img + i;
            // Request logits on ALL suffix tokens so top-K KL covers suffix boundary too!
            int32_t idx = fused.add(suf_toks[i], sp, 1, (i == n_suf - 1));
            if (use_mrope) fused.tokens[idx].pos = { sp, sp, sp, 0 };
        }
        llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, fused.get());
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(bm);

        // Save hc_mixed for rows [0 .. n_img_tok + n_suf - 1]
        std::fill(tk_ids.begin(), tk_ids.end(), 0);
        std::fill(tk_val.begin(), tk_val.end(), ggml_fp32_to_fp16(0.0f));
        for (int i = 0; i < n_img_tok; ++i) seq_toks[i] = tok_img_pad;
        for (int i = 0; i < n_suf; ++i)     seq_toks[n_img_tok + i] = suf_toks[i];
        const int n_fused = n_img_tok + n_suf;
        for (size_t k = 0; k < n_extract; ++k) {
            const float * src = llama_get_embeddings_layer_inp(ctx, (uint32_t) target_layers[k]);
            for (int t = 0; t < n_fused; ++t) {
                ggml_fp16_t * dst = hc_fp16.data() + ((size_t) t * n_extract + k) * n_embd;
                const float * row = src + (size_t) t * n_embd;
                for (int d = 0; d < n_embd; ++d) dst[d] = ggml_fp32_to_fp16(row[d]);
            }
        }
        // Extract teacher top-32 logits at '«' (row = n_fused - 1) and greedy token 0!
        const float * lg_init = llama_get_logits_ith(ctx, n_fused - 1);
        extract_topk(lg_init, n_fused - 1);
        llama_token tok = argmax_logits(lg_init, n_vocab);

        // Step B: Autoregressively decode exact teacher RIL tokens [n_fused .. seq_len - 1]
        // and harvest exact hc_mixed + top-32 logits at EVERY RIL step!
        llama_pos n_past = pos_after_img + n_suf;
        common_batch dec(ctx);
        std::string ril_str = "«";
        for (int j = 0; j < n_ril_max; ++j) {
            const int row_i = n_fused + j;
            seq_toks[row_i] = tok;
            if (tok != tok_im_end) ril_str += common_token_to_piece(vocab, tok, false);

            dec.clear();
            dec.add(tok, n_past, 1, true);
            llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, dec.get());
            n_past += 1;

            for (size_t k = 0; k < n_extract; ++k) {
                const float * src = llama_get_embeddings_layer_inp(ctx, (uint32_t) target_layers[k]);
                ggml_fp16_t * dst = hc_fp16.data() + ((size_t) row_i * n_extract + k) * n_embd;
                for (int d = 0; d < n_embd; ++d) dst[d] = ggml_fp32_to_fp16(src[d]);
            }
            const float * lg = llama_get_logits_ith(ctx, 0);
            extract_topk(lg, row_i);
            tok = (tok == tok_im_end) ? tok_im_end : argmax_logits(lg, n_vocab);
        }

        ofs.write((const char *) seq_toks.data(), seq_toks.size() * sizeof(int32_t));
        ofs.write((const char *) hc_fp16.data(),  hc_fp16.size()  * sizeof(ggml_fp16_t));
        ofs.write((const char *) tk_ids.data(),   tk_ids.size()   * sizeof(int32_t));
        ofs.write((const char *) tk_val.data(),   tk_val.size()   * sizeof(ggml_fp16_t));

        if ((s + 1) % 20 == 0 || s == 0) {
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "  [%3d/%d] %.1fs (%.2f seq/s) | sample=%s\n",
                         s + 1, n_seqs, dt, (s + 1) / std::max(0.01, dt), ril_str.c_str());
        }
    }

    mtmd_free(mctx);
    llama_backend_free();
    std::fprintf(stderr, "[harvest] DONE -> %s (%d sequences x %d tokens)\n", out_path.c_str(), n_seqs, seq_len);
    return 0;
}
