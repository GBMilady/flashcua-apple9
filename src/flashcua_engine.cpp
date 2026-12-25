// flashcua_engine.cpp — FlashCUA-Apple9 native C++ engine on Apple Silicon M3 Pro
//
// Zero-training, zero-HTTP, zero-JPEG real-time computer-use inference engine linking
// Qwen4-Hyperopt (libllama + libmtmd + G15S Metal + DFlash2 + PLE cache):
//   1. Pre-checkpointed Chunk 0 (system + task + <|vision_start|>) via seq_cp(0 -> 1) (<0.2 ms)
//   2. Zero-copy raw RGB -> mtmd_bitmap_init -> G15S Metal F16/Q8_0 ViT encode
//   3. Fused Single-Dispatch Mixed Multimodal Prefill (image embds + suffix text tokens in ONE llama_process!)
//   4. Fast DFlash2 speculative decoding (or pure AR via --no-draft) with immediate '»' stop
//   5. Both --bench (synthetic Aim Trainer sweep) and --pipe (binary stdin RGB -> JSON stdout RIL)

#include "llama.h"
#include "common.h"
#include "speculative.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static bool read_exact(FILE * f, void * dst, size_t n) {
    uint8_t * p = (uint8_t *) dst;
    size_t got = 0;
    while (got < n) {
        size_t r = std::fread(p + got, 1, n - got, f);
        if (r == 0) return false;
        got += r;
    }
    return true;
}

static void make_aim_rgb(int w, int h, float tx, float ty, std::vector<uint8_t> & rgb) {
    rgb.resize((size_t) w * h * 3);
    const float cx = w * tx;
    const float cy = h * ty;
    const float r  = std::max(10.0f, std::min(w, h) * 0.074f); // exact 40/544 ratio from CMU Stage.swift
    const float r1 = r * r;
    const float r2 = (r * 0.75f) * (r * 0.75f);
    const float r3 = (r * 0.45f) * (r * 0.45f);
    const float r4 = (r * 0.20f) * (r * 0.20f);

    for (int y = 0; y < h; ++y) {
        const float dy = (float) y - cy;
        const float dy2 = dy * dy;
        uint8_t * row = rgb.data() + (size_t) y * w * 3;
        for (int x = 0; x < w; ++x) {
            const float dx = (float) x - cx;
            const float d2 = dx * dx + dy2;
            uint8_t R = 43, G = 135, B = 209;
            if (d2 <= r4)      { R = 148; G = 194; B = 227; }
            else if (d2 <= r3) { R = 255; G = 255; B = 255; }
            else if (d2 <= r2) { R = 148; G = 194; B = 227; }
            else if (d2 <= r1) { R = 255; G = 255; B = 255; }
            row[x * 3 + 0] = R;
            row[x * 3 + 1] = G;
            row[x * 3 + 2] = B;
        }
    }
}

static std::string json_escape(const std::string & s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n";  break;
            case '\r': o += "\\r";  break;
            case '\t': o += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    o += buf;
                } else {
                    o.push_back((char) c);
                }
        }
    }
    return o;
}

static llama_token argmax_logits(const float * logits, int32_t n_vocab) {
    int32_t best = 0;
    float best_v = logits[0];
    for (int32_t i = 1; i < n_vocab; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    return best;
}

static std::string default_home_path(const char * rel) {
    const char * h = std::getenv("HOME");
    return std::string(h ? h : "") + rel;
}

struct EngineCfg {
    std::string model_path   = default_home_path("/.local/share/qwen4-engine/models/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf");
    std::string drafter_path = "/Volumes/External NVMe/Models/Qwen4-35B-A3B-DFlash2-RIL-v2-Q8_0.gguf";
    std::string dft_lora     = "";
    std::string mmproj_path  = "/Volumes/External NVMe/Models/mmproj-Qwen4-35B-A3B-F16.gguf";
    std::string sys_prompt   = "Real-time desktop agent. Output ONLY one RIL command in « » (e.g. «click!X,Y» with X,Y in 0..999). No thinking.";
    std::string user_prefix  = "Click the bullseye target center.";
    std::string asst_prefix  = "«";
    int n_ctx                = 8192;
    int n_threads            = 6;
    int max_tokens           = 14;
    int think_budget         = 0;  // 0 = zero-thinking reflex (<think>\n\n</think>\n\n«); >0 = bounded micro-CoT before «...»!
    int max_x_digits         = 3; // 3 for 0..999, 4 for 1280x720
    int rlt_budget           = 0; // 0 = dense; >0 = active-cell RLT budget K (e.g. 48 for 448x256/640x384)
    int rlt_thresh           = 10; // per-channel pixel diff threshold for changed 32x32 cells
    int rlt_halo             = 1;  // 1 = 3x3 halo around changed cells; 2 = Manhattan-2 diamond halo
    bool use_drafter         = true;
    bool ril_spec            = true;
    bool early_stop_2coord   = true; // Aim Trainer speed optimization; disable via --no-early-stop for general desktop RIL
    bool row_ckpt            = false;
    bool mmproj_ane          = false; // true -> host/H15 ANE MIL vision encoder (offloads G15S Metal GPU!)
    bool pipe_mode           = false;
    bool bench_mode          = false;
    bool quiet               = true;
};

struct FrameResult {
    std::string ril;
    double cp_ms     = 0.0;
    double vit_ms    = 0.0;
    double pre_ms    = 0.0;
    double dec_ms    = 0.0;
    double tot_ms    = 0.0;
    int    n_img_tok = 0;
    int    n_gen     = 0;
    int    n_drafted = 0;
    int    n_acc     = 0;
    int    ckpt_rows = 0;
};

class FlashCuaEngine {
public:
    EngineCfg cfg;
    common_params params;
    common_init_result_ptr llama_init;
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    const llama_vocab * vocab = nullptr;
    common_speculative_init_result_ptr spec_init;
    common_speculative * spec = nullptr;
    llama_adapter_lora * dft_lora_adapter = nullptr;
    mtmd_context * mctx = nullptr;

    // Pre-tokenized suffix tokens (after image): <|vision_end|> + post_img_note + tail (reflex OR think!)
    llama_tokens prefix_tokens;
    llama_tokens suffix_tokens;
    llama_tokens base_suffix_head;       // <|vision_end|>
    llama_tokens base_suffix_tail;       // active tail (reflex or think)
    llama_tokens base_suffix_tail_fast;  // <|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n + asst_prefix
    llama_tokens base_suffix_tail_think; // <|im_end|>\n<|im_start|>assistant\n<think>\n
    int          base_think_budget   = 0;
    int          active_think_budget = 0;
    uint64_t     dft_wipe_count      = 0;
    std::string  last_post_note;
    llama_pos    prefix_n_pos = 0;
    int32_t      n_vocab = 0;
    int32_t      n_embd_inp = 0;
    bool         use_mrope = false;
    llama_token  tok_close_guil = LLAMA_TOKEN_NULL;
    llama_token  tok_im_end     = LLAMA_TOKEN_NULL;
    llama_token  tok_bang       = LLAMA_TOKEN_NULL;
    llama_token  tok_comma      = LLAMA_TOKEN_NULL;
    llama_token  tok_quote      = LLAMA_TOKEN_NULL;
    llama_tokens close_think_tokens; // "</think>\n\n«" for exact budget-forced --think <N>!
    std::vector<llama_token> verb_tokens;
    std::vector<llama_token> quoted_verb_tokens; // type, done, fail, answer -> !"
    std::vector<llama_token> zero_verb_tokens;   // noop, wait, clear -> !»

    // Cached sequence 0 prompt prefix state + Patch-Delta E_cache (dense embedding splice cache)
    // + previous RGB frame for RLT patch-delta ViT!
    std::string cached_task;
    std::vector<uint8_t> prev_rgb;
    std::vector<float>   embd_cache;   // [total_cells * n_embd_inp] cached dense full-res ViT embeddings!
    int prev_w = 0, prev_h = 0;
    bool have_embd_cache = false;

    // Row-prefix checkpoints of the static background image stored directly in GPU-resident seq slots
    // (seq 2..15 via llama_memory_seq_cp -> ~0.15 ms GPU blit instead of ~20 ms CPU->GPU state copy!)
    static constexpr int MAX_GPU_ROW_SLOTS = 14; // seq_id 2..15 (n_parallel = 16)
    struct RowCkpt {
        int row_y = 0;               // number of image rows already in KV/GDN
        int n_img_tok = 0;           // row_y * pw
        llama_seq_id gpu_slot = -1;  // resident GPU seq_id in [2..15], or -1 for CPU blob fallback
        std::vector<uint8_t> state;  // CPU fallback if ph > MAX_GPU_ROW_SLOTS + 1
        std::vector<uint8_t> dft_state;
    };
    std::vector<RowCkpt> row_ckpts;
    std::vector<uint64_t> row_hashes;
    std::vector<uint8_t> bg_rgb;
    std::vector<float>   bg_embd;
    std::vector<uint8_t> bg_valid;
    std::vector<uint8_t> prev_is_chg;
    bool have_row_ckpts = false;
    bool row_ckpt_clean = false;

    void clear_gpu_row_slots() {
        if (!cfg.row_ckpt) return;
        if (ctx) {
            llama_memory_t mem = llama_get_memory(ctx);
            for (int s = 2; s < 2 + MAX_GPU_ROW_SLOTS; ++s) {
                llama_memory_seq_rm(mem, (llama_seq_id) s, -1, -1);
            }
        }
        if (spec && spec_init && spec_init->context()) {
            llama_memory_t dmem = llama_get_memory(spec_init->context());
            for (int s = 2; s < 2 + MAX_GPU_ROW_SLOTS; ++s) {
                llama_memory_seq_rm(dmem, (llama_seq_id) s, -1, -1);
            }
        }
    }

    void reset_temporal_caches() {
        clear_gpu_row_slots();
        prev_rgb.clear();
        prev_w = prev_h = 0;
        have_embd_cache = false;
        embd_cache.clear();
        row_ckpts.clear();
        row_hashes.clear();
        bg_rgb.clear();
        bg_embd.clear();
        bg_valid.clear();
        prev_is_chg.clear();
        have_row_ckpts = false;
        row_ckpt_clean = false;
    }

    static bool cell_rgb_diff(int w, const uint8_t * a, const uint8_t * b, int tx, int ty, int thresh) {
        for (int dy = 0; dy < 32; dy += 2) {
            const int y = ty * 32 + dy;
            const uint8_t * ra = a + (size_t) y * w * 3 + (size_t) tx * 32 * 3;
            const uint8_t * rb = b + (size_t) y * w * 3 + (size_t) tx * 32 * 3;
            for (int dx = 0; dx < 32; dx += 2) {
                const int off = dx * 3;
                if (std::abs((int) ra[off]   - (int) rb[off])   > thresh ||
                    std::abs((int) ra[off+1] - (int) rb[off+1]) > thresh ||
                    std::abs((int) ra[off+2] - (int) rb[off+2]) > thresh) {
                    return true;
                }
            }
        }
        return false;
    }

    static void copy_cell_rgb(int w, const uint8_t * src, uint8_t * dst, int tx, int ty) {
        for (int dy = 0; dy < 32; ++dy) {
            const size_t off = ((size_t) (ty * 32 + dy) * w + (size_t) tx * 32) * 3;
            std::memcpy(dst + off, src + off, 32 * 3);
        }
    }

    void build_row_checkpoints(int w, int h, const float * clean_embd, const std::vector<mtmd_decoder_pos> & rel_pos) {
        const int pw = w / 32;
        const int ph = h / 32;
        if (w % 32 != 0 || h % 32 != 0 || pw <= 0 || ph <= 1 || (int) rel_pos.size() != pw * ph) {
            clear_gpu_row_slots();
            row_ckpts.clear();
            row_hashes.clear();
            have_row_ckpts = false;
            return;
        }

        row_ckpts.clear();
        row_hashes.resize(ph);
        for (int ry = 0; ry < ph; ++ry) {
            uint64_t h64 = 1469598103934665603ULL;
            const uint32_t * p = (const uint32_t *) (clean_embd + (size_t) ry * pw * n_embd_inp);
            const size_t cnt = (size_t) pw * n_embd_inp;
            for (size_t i = 0; i < cnt; ++i) {
                h64 ^= (uint64_t) p[i];
                h64 *= 1099511628211ULL;
            }
            row_hashes[ry] = h64;
        }

        // Incrementally prefill 1 row at a time from seq 0 -> seq 1 and snapshot into GPU-resident seq slots 2..15!
        clear_gpu_row_slots();
        llama_memory_t mem = llama_get_memory(ctx);
        llama_memory_seq_rm(mem, 1, -1, -1);
        llama_memory_seq_cp(mem, 0, 1, -1, -1);
        if (spec && spec_init && spec_init->context()) {
            llama_memory_seq_rm(llama_get_memory(spec_init->context()), 1, -1, -1);
        }

        const int step = 1;
        for (int ry = 0; ry + step < ph; ry += step) {
            common_batch rb(ctx);
            const int i0 = ry * pw;
            const int i1 = (ry + step) * pw;
            for (int i = i0; i < i1; ++i) {
                llama_embd e = { clean_embd + (size_t) i * n_embd_inp, 1, (size_t) n_embd_inp };
                llama_pos p[4] = { (llama_pos) rel_pos[i].t, (llama_pos) rel_pos[i].y, (llama_pos) rel_pos[i].x, (llama_pos) rel_pos[i].z };
                rb.add_embd(e, p, 1, false);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, rb.get()) != 0) break;
            if (spec && spec_init && spec_init->context()) {
                common_batch dft_rb(ctx);
                for (int j = 0; j < rb.size(); ++j) {
                    dft_rb.add(0, (llama_pos) (i0 + j), /*seq_id=*/ 1, false);
                }
                common_speculative_process(spec, dft_rb);
            }
            RowCkpt ck;
            ck.row_y = ry + step;
            ck.n_img_tok = i1;
            const int slot_idx = (int) row_ckpts.size();
            if (slot_idx < MAX_GPU_ROW_SLOTS) {
                const llama_seq_id slot = (llama_seq_id) (2 + slot_idx);
                llama_memory_seq_cp(mem, 1, slot, -1, -1);
                if (spec && spec_init && spec_init->context()) {
                    llama_memory_seq_cp(llama_get_memory(spec_init->context()), 1, slot, -1, -1);
                }
                ck.gpu_slot = slot;
                row_ckpts.push_back(std::move(ck));
            } else {
                break; // Keep row checkpoints strictly GPU-resident (avoid slow CPU state memcpy on tall portrait grids!)
            }
        }
        have_row_ckpts = !row_ckpts.empty();
    }

    // Select active changed 32x32 cells + halo + anchor scaffold up to k_budget.
    // Also returns:
    //   - out_changed_only: cells to splice from Sparse ViT output into embd_cache (foreground + halo)
    //   - out_raw_diff_prev: exact cells whose pixels differed from prev_rgb (for static-BG confirmation)
    //   - out_bg_restore: cells with bg_valid==1 that match bg_rgb (restored bit-exact from bg_embd, 0 drift!)
    std::vector<int32_t> select_rlt_cells(int w, int h, const uint8_t * rgb, int k_budget, int thresh,
                                          std::vector<int32_t> & out_changed_only,
                                          std::vector<uint8_t> & out_raw_diff_prev,
                                          std::vector<uint8_t> & out_bg_restore) {
        out_changed_only.clear();
        out_raw_diff_prev.clear();
        out_bg_restore.clear();
        const int pw = w / 32;
        const int ph = h / 32;
        const int total = pw * ph;
        if (k_budget <= 0 || k_budget >= total || pw <= 0 || ph <= 0) {
            return {};
        }
        const bool have_prev = (prev_w == w && prev_h == h && prev_rgb.size() == (size_t) w * h * 3 && have_embd_cache);
        if (!have_prev) {
            return {}; // Frame 0: run full dense ViT once to populate embd_cache!
        }

        out_raw_diff_prev.assign(total, 0);
        out_bg_restore.assign(total, 0);
        const bool have_bg = (bg_valid.size() == (size_t) total && bg_rgb.size() == (size_t) w * h * 3);

        std::vector<std::pair<int, int>> cell_scores;
        cell_scores.reserve(total);
        for (int ty = 0; ty < ph; ++ty) {
            for (int tx = 0; tx < pw; ++tx) {
                const int cid = ty * pw + tx;
                const bool diff_prev = cell_rgb_diff(w, rgb, prev_rgb.data(), tx, ty, thresh);
                if (diff_prev) out_raw_diff_prev[cid] = 1;

                if (have_bg && bg_valid[cid]) {
                    const bool diff_bg = cell_rgb_diff(w, rgb, bg_rgb.data(), tx, ty, thresh);
                    if (!diff_bg) {
                        // Cell matches verified clean background! Restore bit-exact bg_embd (no Sparse ViT needed!)
                        out_bg_restore[cid] = 1;
                    } else {
                        cell_scores.push_back({1, cid});
                    }
                } else if (diff_prev) {
                    cell_scores.push_back({1, cid});
                }
            }
        }
        if ((int) cell_scores.size() >= k_budget) {
            return {}; // Scene cut (> k_budget cells changed): refresh full dense ViT!
        }

        std::vector<uint8_t> keep(total, 0);
        int kept = 0;
        auto add_cell = [&](int cid) {
            if (cid >= 0 && cid < total && !keep[cid] && kept < k_budget) {
                keep[cid] = 1;
                kept++;
            }
        };

        // 1. All active foreground / unverified-changed cells (must be refreshed in embd_cache!)
        for (auto & sc : cell_scores) {
            add_cell(sc.second);
            out_changed_only.push_back(sc.second);
            out_bg_restore[sc.second] = 0;
        }
        // 2. Halo around active cells (refreshed in embd_cache so foreground boundary context is crisp;
        //    do NOT overwrite clean bg_restore cells unless directly adjacent to active foreground!)
        const int hr = (cfg.rlt_halo >= 2) ? 2 : 1;
        for (int pass = 1; pass <= hr; ++pass) {
            for (auto & sc : cell_scores) {
                int cid = sc.second;
                int ty = cid / pw, tx = cid % pw;
                for (int dy = -pass; dy <= pass; ++dy) {
                    for (int dx = -pass; dx <= pass; ++dx) {
                        if (pass == 2 && (std::abs(dx) + std::abs(dy) > 2)) continue;
                        int ny = ty + dy, nx = tx + dx;
                        if (ny >= 0 && ny < ph && nx >= 0 && nx < pw) {
                            int ncid = ny * pw + nx;
                            if (!keep[ncid] && kept < k_budget) {
                                add_cell(ncid);
                                out_changed_only.push_back(ncid);
                                out_bg_restore[ncid] = 0;
                            }
                        }
                    }
                }
            }
        }
        // 3. 4 corners + uniform spatial anchors up to EXACT k_budget (constant ViT graph shape = 0 reallocs!)
        add_cell(0); add_cell(pw - 1); add_cell((ph - 1) * pw); add_cell(ph * pw - 1);
        if (kept < k_budget) {
            const int need = k_budget - kept;
            const double stride = (double) total / (double) (need + 1);
            for (int i = 1; kept < k_budget && i <= total; ++i) {
                add_cell(std::min(total - 1, (int) std::floor(i * stride)));
            }
            for (int cid = 0; kept < k_budget && cid < total; ++cid) add_cell(cid);
        }

        std::vector<int32_t> active;
        active.reserve(kept);
        for (int cid = 0; cid < total; ++cid) {
            if (keep[cid]) active.push_back(cid);
        }
        return active;
    }

    bool init(const EngineCfg & c) {
        cfg = c;
        if (cfg.quiet) {
            llama_log_set([](ggml_log_level level, const char * text, void *) {
                if (level >= GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
            }, nullptr);
            mtmd_helper_log_set([](ggml_log_level level, const char * text, void *) {
                if (level >= GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
            }, nullptr);
        }

        // Configure common_params for Qwen4-Hyperopt G15S Metal + DFlash2
        params.model.path        = cfg.model_path;
        params.n_gpu_layers      = 99;
        params.flash_attn_type   = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        params.warmup            = false;
        params.cpuparams.n_threads = cfg.n_threads;
        params.cpuparams_batch.n_threads = cfg.n_threads;
        params.n_ctx             = cfg.n_ctx;
        params.n_batch           = 2048;
        params.n_ubatch          = 512;
        params.n_parallel        = cfg.row_ckpt ? (2 + MAX_GPU_ROW_SLOTS) : 2; // seq 0=prefix, 1=live, 2..15=GPU row-ckpt slots!
        params.kv_unified        = true;
        params.fit_params        = false;
        params.cache_type_k      = GGML_TYPE_Q4_0;
        params.cache_type_v      = GGML_TYPE_Q4_0;
        params.no_kv_offload     = false;

        if (cfg.use_drafter && !cfg.drafter_path.empty()) {
            params.speculative.draft.mparams.path = cfg.drafter_path;
            params.speculative.draft.n_max = 11;
            params.speculative.draft.n_min = 0;
            params.speculative.draft.p_min = 0.0f;
            params.speculative.draft.n_gpu_layers = 99;
            params.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 };
        }

        llama_backend_init();
        llama_init = common_init_from_params(params);
        model = llama_init->model();
        ctx   = llama_init->context();
        if (!model || !ctx) {
            std::fprintf(stderr, "[flashcua] ERROR: failed to load model %s\n", cfg.model_path.c_str());
            return false;
        }
        vocab = llama_model_get_vocab(model);
        n_vocab = llama_vocab_n_tokens(vocab);
        n_embd_inp = llama_model_n_embd_inp(model);

        if (cfg.use_drafter && !cfg.drafter_path.empty()) {
            spec_init = common_speculative_init_from_params(params, model, ctx);
            if (spec_init && spec_init->context()) {
                if (!cfg.dft_lora.empty()) {
                    dft_lora_adapter = llama_adapter_lora_init(spec_init->model(), cfg.dft_lora.c_str());
                    if (dft_lora_adapter) {
                        float scale = 1.0f;
                        llama_set_adapters_lora(spec_init->context(), &dft_lora_adapter, 1, &scale);
                        std::fprintf(stderr, "[flashcua] Loaded DFlash2 RIL LoRA: %s\n", cfg.dft_lora.c_str());
                    } else {
                        std::fprintf(stderr, "[flashcua] WARN: failed to load DFlash2 LoRA %s\n", cfg.dft_lora.c_str());
                    }
                }
                params.speculative.draft.ctx_tgt = ctx;
                params.speculative.draft.ctx_dft = spec_init->context();
                spec = common_speculative_init(params.speculative, (uint32_t) params.n_parallel);
            }
            if (!spec) {
                std::fprintf(stderr, "[flashcua] WARN: speculative drafter init failed, running pure AR\n");
            }
        }

        // Load mmproj onto G15S Metal GPU (default) OR host+H15 ANE MIL (--mmproj-ane)!
        mtmd_context_params mparams = mtmd_context_params_default();
        mparams.use_gpu         = !cfg.mmproj_ane;
        mparams.print_timings   = false;
        mparams.n_threads       = cfg.n_threads;
        mparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        mparams.warmup          = false;
        mparams.media_marker    = "<__media__>";
        mctx = mtmd_init_from_file(cfg.mmproj_path.c_str(), model, mparams);
        if (!mctx) {
            std::fprintf(stderr, "[flashcua] ERROR: failed to load mmproj %s\n", cfg.mmproj_path.c_str());
            return false;
        }
        use_mrope = mtmd_decode_use_mrope(mctx);

        // Identify stop & RIL grammar-speculation tokens: '»', <|im_end|>, '!', ',' and RIL verbs
        {
            auto t1 = common_tokenize(vocab, "»", false, false);
            if (t1.size() == 1) tok_close_guil = t1[0];
            auto t2 = common_tokenize(vocab, "<|im_end|>", false, true);
            if (t2.size() == 1) tok_im_end = t2[0];
            auto t3 = common_tokenize(vocab, "!", false, false);
            if (t3.size() == 1) tok_bang = t3[0];
            auto t4 = common_tokenize(vocab, ",", false, false);
            if (t4.size() == 1) tok_comma = t4[0];
            auto t5 = common_tokenize(vocab, "\"", false, false);
            if (t5.size() == 1) tok_quote = t5[0];
            close_think_tokens = common_tokenize(vocab, "</think>\n\n«", false, true);
            for (const char * v : { "click", "right", "middle", "double", "double_click", "triple", "move", "drag", "scroll", "mousedown", "mouseup", "key", "keydown", "keyup", "type", "zoom", "unzoom", "noop", "wait", "answer", "done", "fail", "clear" }) {
                auto tv = common_tokenize(vocab, v, false, false);
                if (tv.size() == 1) verb_tokens.push_back(tv[0]);
            }
            for (const char * v : { "type", "done", "fail", "answer" }) {
                auto tv = common_tokenize(vocab, v, false, false);
                if (tv.size() == 1) quoted_verb_tokens.push_back(tv[0]);
            }
            for (const char * v : { "noop", "wait", "clear", "unzoom" }) {
                auto tv = common_tokenize(vocab, v, false, false);
                if (tv.size() == 1) zero_verb_tokens.push_back(tv[0]);
            }
        }

        // Pre-warm Chunk 0 (seq 0) + Suffix tokens
        base_think_budget = cfg.think_budget;
        active_think_budget = cfg.think_budget;
        return set_task_and_prefix(cfg.user_prefix, cfg.asst_prefix);
    }

    ~FlashCuaEngine() {
        if (mctx) mtmd_free(mctx);
        if (spec) common_speculative_free(spec);
        spec = nullptr;
        if (dft_lora_adapter) {
            // llama_adapter_lora is freed by model teardown in recent llama.cpp
            dft_lora_adapter = nullptr;
        }
        spec_init.reset();
        llama_init.reset();
        llama_backend_free();
    }

    bool set_task_and_prefix(const std::string & user_task, const std::string & asst_pfx) {
        cfg.user_prefix = user_task;
        cfg.asst_prefix = asst_pfx;

        // Build Chunk 0: system + user text + <|vision_start|>
        // Note: Qwen3VL/Qwen4VL mtmd_tokenize puts <|vision_start|> right before the image chunk
        // and <|vision_end|> right after. Let's inspect via a tiny dummy mtmd_tokenize OR tokenize directly!
        // Even cleaner: tokenize a template string with <__media__> once to extract exact prefix & suffix tokens
        // around the image chunk (guarantees 100% identical special tokens to mtmd_tokenize!).
        const std::string marker = "<__media__>";
        const std::string asst_lead = (cfg.think_budget > 0)
            ? "<|im_start|>assistant\n<think>\n"
            : ("<|im_start|>assistant\n<think>\n\n</think>\n\n" + cfg.asst_prefix);
        std::string full_tmpl =
            "<|im_start|>system\n" + cfg.sys_prompt + "<|im_end|>\n"
            "<|im_start|>user\n" + cfg.user_prefix + marker + "<|im_end|>\n"
            + asst_lead;

        std::vector<uint8_t> tiny_rgb(64 * 64 * 3, 128);
        mtmd_bitmap * bm = mtmd_bitmap_init(64, 64, tiny_rgb.data());
        mtmd_input_text inp_txt = { full_tmpl.c_str(), full_tmpl.size(), /*add_special=*/ true, /*parse_special=*/ true };
        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
        const mtmd_bitmap * bms[1] = { bm };
        int32_t rc = mtmd_tokenize(mctx, chunks, &inp_txt, bms, 1);
        if (rc != 0) {
            std::fprintf(stderr, "[flashcua] ERROR: template mtmd_tokenize failed rc=%d\n", rc);
            mtmd_input_chunks_free(chunks);
            mtmd_bitmap_free(bm);
            return false;
        }

        prefix_tokens.clear();
        suffix_tokens.clear();
        bool seen_img = false;
        size_t n_chunks = mtmd_input_chunks_size(chunks);
        for (size_t i = 0; i < n_chunks; ++i) {
            const mtmd_input_chunk * ch = mtmd_input_chunks_get(chunks, i);
            auto t = mtmd_input_chunk_get_type(ch);
            if (t == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                seen_img = true;
            } else if (t == MTMD_INPUT_CHUNK_TYPE_TEXT) {
                size_t nt = 0;
                const llama_token * toks = mtmd_input_chunk_get_tokens_text(ch, &nt);
                auto & dst = seen_img ? suffix_tokens : prefix_tokens;
                dst.insert(dst.end(), toks, toks + nt);
            }
        }
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(bm);

        if (!seen_img || prefix_tokens.empty() || suffix_tokens.empty()) {
            std::fprintf(stderr, "[flashcua] ERROR: bad template split (seen_img=%d, pre=%zu, suf=%zu)\n",
                         (int) seen_img, prefix_tokens.size(), suffix_tokens.size());
            return false;
        }

        // Split suffix_tokens into [<|vision_end|>] + [rest] so set_post_img_note() can inject
        // per-step rolling action history AFTER the image in <0.05 ms with ZERO Chunk-0 re-prefill
        // and ZERO GPU row-checkpoint invalidation — AND pre-tokenize both Reflex & Micro-CoT tails
        // so --pipe can shift gears per frame via (flags >> 16) & 0xFF with 0 ms overhead!
        base_suffix_head.assign(suffix_tokens.begin(), suffix_tokens.begin() + 1);
        base_suffix_tail_fast  = common_tokenize(vocab, "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" + cfg.asst_prefix, false, true);
        base_suffix_tail_think = common_tokenize(vocab, "<|im_end|>\n<|im_start|>assistant\n<think>\n", false, true);
        active_think_budget = base_think_budget;
        base_suffix_tail = (active_think_budget > 0) ? base_suffix_tail_think : base_suffix_tail_fast;
        last_post_note.clear();

        // Invalidate row_ckpts whenever Chunk 0 (seq 0) changes so GPU slots 2..15 never replay stale task/history!
        // Keep embd_cache/bg_embd intact (pixel embeddings are task-independent so Patch-Delta Sparse-RLT stays hot!).
        clear_gpu_row_slots();
        row_ckpts.clear();
        row_hashes.clear();
        have_row_ckpts = false;
        row_ckpt_clean = false;

        // Evaluate Chunk 0 ONCE into seq_id = 0 and keep it frozen!
        llama_memory_t mem = llama_get_memory(ctx);
        llama_memory_seq_rm(mem, 0, -1, -1);
        llama_memory_seq_rm(mem, 1, -1, -1);

        common_batch b0(ctx);
        for (size_t i = 0; i < prefix_tokens.size(); ++i) {
            b0.add(prefix_tokens[i], (llama_pos) i, /*seq_id=*/ 0, false);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b0.get()) != 0) {
            std::fprintf(stderr, "[flashcua] ERROR: Chunk 0 prefill failed\n");
            return false;
        }
        prefix_n_pos = (llama_pos) prefix_tokens.size();
        cached_task = user_task;
        return true;
    }

    void set_post_img_note(const std::string & note, int frame_think_budget = -1) {
        active_think_budget = (frame_think_budget >= 0) ? frame_think_budget : base_think_budget;
        base_suffix_tail = (active_think_budget > 0) ? base_suffix_tail_think : base_suffix_tail_fast;
        last_post_note = note;
        suffix_tokens = base_suffix_head;
        if (!note.empty()) {
            auto ntoks = common_tokenize(vocab, note, false, false);
            suffix_tokens.insert(suffix_tokens.end(), ntoks.begin(), ntoks.end());
        }
        suffix_tokens.insert(suffix_tokens.end(), base_suffix_tail.begin(), base_suffix_tail.end());
    }

    FrameResult infer_rgb(int w, int h, const uint8_t * rgb) {
        FrameResult res;
        const double t_all0 = now_ms();
        llama_memory_t mem = llama_get_memory(ctx);

        // 1. Zero-copy raw RGB -> Patch-Delta Sparse ViT + Dense Embedding Splice (preserves 100% GDN alignment!)
        const double t_vit0 = now_ms();
        std::vector<int32_t> changed_only;
        std::vector<uint8_t> raw_diff_prev;
        std::vector<uint8_t> bg_restore;
        std::vector<int32_t> rlt_cells;
        if (cfg.rlt_budget > 0 && w >= 64 && h >= 64 && (w % 32 == 0) && (h % 32 == 0)) {
            rlt_cells = select_rlt_cells(w, h, rgb, cfg.rlt_budget, cfg.rlt_thresh,
                                         changed_only, raw_diff_prev, bg_restore);
        }
        if (!rlt_cells.empty()) {
            mtmd_qwen3vl_set_active_cells(rlt_cells.data(), (int32_t) rlt_cells.size());
        } else {
            mtmd_qwen3vl_set_active_cells(nullptr, 0);
        }

        mtmd_bitmap * bm = mtmd_bitmap_init((uint32_t) w, (uint32_t) h, rgb);
        const std::string marker = "<__media__>";
        mtmd_input_text inp_txt = { marker.c_str(), marker.size(), /*add_special=*/ false, /*parse_special=*/ true };
        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
        const mtmd_bitmap * bms[1] = { bm };
        if (mtmd_tokenize(mctx, chunks, &inp_txt, bms, 1) != 0) {
            std::fprintf(stderr, "[flashcua] ERROR: frame mtmd_tokenize failed\n");
            mtmd_qwen3vl_set_active_cells(nullptr, 0);
            mtmd_input_chunks_free(chunks);
            mtmd_bitmap_free(bm);
            return res;
        }

        const mtmd_input_chunk * img_chunk = nullptr;
        for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
            const mtmd_input_chunk * ch = mtmd_input_chunks_get(chunks, i);
            if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                img_chunk = ch;
                break;
            }
        }
        if (!img_chunk || mtmd_encode_chunk(mctx, img_chunk) != 0) {
            std::fprintf(stderr, "[flashcua] ERROR: mtmd_encode_chunk failed\n");
            mtmd_qwen3vl_set_active_cells(nullptr, 0);
            mtmd_input_chunks_free(chunks);
            mtmd_bitmap_free(bm);
            return res;
        }
        mtmd_qwen3vl_set_active_cells(nullptr, 0);

        const float * raw_embd = mtmd_get_output_embd(mctx);
        const int32_t n_full_tok = (int32_t) mtmd_input_chunk_get_n_tokens(img_chunk);
        const llama_pos img_n_pos = mtmd_input_chunk_get_n_pos(img_chunk);

        // Reset temporal caches cleanly on resolution change
        if (prev_w != w || prev_h != h) {
            reset_temporal_caches();
        }

        // Update/splice dense full-res embd_cache so Qwen4's 30 GDN layers ALWAYS see exact full-grid token count!
        const float * embd = raw_embd;
        bool bg_just_completed = false;
        const int pw = w / 32;
        const int ph = h / 32;
        const bool grid_aligned = (w >= 64 && h >= 64 && (w % 32 == 0) && (h % 32 == 0) && pw * ph == n_full_tok);
        if (cfg.rlt_budget > 0 && grid_aligned) {
            if (!rlt_cells.empty() && have_embd_cache && (int32_t) embd_cache.size() == n_full_tok * n_embd_inp) {
                // 1. Restore verified clean background cells bit-exactly (0 float drift, 0 ghost halos!)
                if ((int32_t) bg_restore.size() == n_full_tok && bg_embd.size() == embd_cache.size()) {
                    for (int32_t cid = 0; cid < n_full_tok; ++cid) {
                        if (bg_restore[(size_t) cid]) {
                            std::memcpy(embd_cache.data() + (size_t) cid * n_embd_inp,
                                        bg_embd.data() + (size_t) cid * n_embd_inp,
                                        (size_t) n_embd_inp * sizeof(float));
                        }
                    }
                }
                // 2. Splice active foreground + halo cells from the Sparse ViT output into embd_cache!
                std::vector<uint8_t> is_chg((size_t) n_full_tok, 0);
                for (int32_t c : changed_only) is_chg[(size_t) c] = 1;
                for (size_t i = 0; i < rlt_cells.size(); ++i) {
                    const int32_t cid = rlt_cells[i];
                    if (is_chg[(size_t) cid]) {
                        std::memcpy(embd_cache.data() + (size_t) cid * n_embd_inp,
                                    raw_embd + i * (size_t) n_embd_inp,
                                    (size_t) n_embd_inp * sizeof(float));
                    }
                }
                // 3. Accumulate verified static background cells: a cell is ONLY certified clean static background
                //    when NEITHER the current frame NOR the previous frame touched it (or its 1-cell halo)!
                //    This mathematically guarantees zero target pixels and zero ViT halo bleed ever enter bg_embd!
                if (!row_ckpt_clean && (int32_t) bg_valid.size() == n_full_tok) {
                    int n_valid = 0;
                    const bool have_p = ((int32_t) prev_is_chg.size() == n_full_tok);
                    for (int32_t cid = 0; cid < n_full_tok; ++cid) {
                        const bool clean_now = !is_chg[(size_t) cid] && (!have_p || !prev_is_chg[(size_t) cid]);
                        if (clean_now && !bg_valid[(size_t) cid]) {
                            std::memcpy(bg_embd.data() + (size_t) cid * n_embd_inp,
                                        embd_cache.data() + (size_t) cid * n_embd_inp,
                                        (size_t) n_embd_inp * sizeof(float));
                            copy_cell_rgb(w, rgb, bg_rgb.data(), cid % pw, cid / pw);
                            bg_valid[(size_t) cid] = 1;
                        }
                        if (bg_valid[(size_t) cid]) n_valid++;
                    }
                    if (n_valid == n_full_tok) {
                        bg_just_completed = true;
                    }
                }
                prev_is_chg = is_chg;
            } else {
                // Full dense encode (frame 0 or scene cut): populate full embd_cache & seed bg buffers!
                embd_cache.assign(raw_embd, raw_embd + (size_t) n_full_tok * n_embd_inp);
                have_embd_cache = true;
                bg_embd = embd_cache;
                bg_rgb.assign(rgb, rgb + (size_t) w * h * 3);
                bg_valid.assign((size_t) n_full_tok, 0);
                prev_is_chg.assign((size_t) n_full_tok, 0);
                row_ckpt_clean = false;
            }
            prev_w = w; prev_h = h;
            prev_rgb.assign(rgb, rgb + (size_t) w * h * 3);
            embd = embd_cache.data();
        }

        const int32_t n_img_tok = n_full_tok;
        res.n_img_tok = !rlt_cells.empty() ? (int32_t) rlt_cells.size() : n_full_tok;

        std::vector<mtmd_decoder_pos> rel_pos(n_img_tok);
        if (use_mrope) {
            const auto * img_toks = mtmd_input_chunk_get_tokens_image(img_chunk);
            mtmd_helper_image_get_decoder_pos(img_toks, prefix_n_pos, rel_pos.data());
        }
        res.vit_ms = now_ms() - t_vit0;

        // Row-Prefix Checkpointing (100% bit-exact KV/GDN prefix reuse for unchanged top rows!):
        // Compare each row of embd_cache against cached background row hashes; restore highest matching row checkpoint!
        int start_img_tok = 0;

        auto row_hash = [&](const float * base, int row_y) -> uint64_t {
            uint64_t h64 = 1469598103934665603ULL;
            const uint32_t * p = (const uint32_t *) (base + (size_t) row_y * pw * n_embd_inp);
            const size_t cnt = (size_t) pw * n_embd_inp;
            for (size_t i = 0; i < cnt; ++i) {
                h64 ^= (uint64_t) p[i];
                h64 *= 1099511628211ULL;
            }
            return h64;
        };

        // 3. FUSED SINGLE-DISPATCH MIXED MULTIMODAL PREFILL:
        //    Restore GPU-resident Row-Checkpoint slot (0.15 ms blit) OR frozen Chunk 0 prefix (seq 0 -> seq 1),
        //    then pack [Image embds (start_img_tok..n_img_tok-1, 2D M-RoPE)] + [Suffix text tokens (1D M-RoPE)]!
        const double t_pre0 = now_ms();
        const int eff_max_tok = cfg.max_tokens + active_think_budget;
        const llama_pos pos_after_img = prefix_n_pos + img_n_pos;
        if (pos_after_img + (llama_pos) suffix_tokens.size() + eff_max_tok + 16 > cfg.n_ctx) {
            std::fprintf(stderr, "[flashcua] ERROR: context overflow (need %d > n_ctx=%d)\n",
                         (int)(pos_after_img + (llama_pos) suffix_tokens.size() + eff_max_tok + 16), cfg.n_ctx);
            mtmd_input_chunks_free(chunks);
            mtmd_bitmap_free(bm);
            return res;
        }
        int ckpt_used_rows = 0;
        const RowCkpt * best_ck = nullptr;
        if (cfg.row_ckpt && grid_aligned && have_row_ckpts && (int) row_hashes.size() == ph) {
            int first_dirty = ph;
            for (int ry = 0; ry < ph; ++ry) {
                if (row_hash(embd, ry) != row_hashes[ry]) {
                    first_dirty = ry;
                    break;
                }
            }
            for (const auto & ck : row_ckpts) {
                if (ck.row_y <= first_dirty && ck.row_y > 0) best_ck = &ck;
            }
        }
        const double t_cp0 = now_ms();
        llama_memory_seq_rm(mem, 1, -1, -1);
        if (best_ck) {
            if (best_ck->gpu_slot >= 2) {
                llama_memory_seq_cp(mem, best_ck->gpu_slot, 1, -1, -1);
                if (spec && spec_init && spec_init->context()) {
                    llama_memory_t dmem = llama_get_memory(spec_init->context());
                    llama_memory_seq_rm(dmem, 1, -1, -1);
                    llama_memory_seq_cp(dmem, best_ck->gpu_slot, 1, -1, -1);
                }
            } else {
                llama_state_seq_set_data(ctx, best_ck->state.data(), best_ck->state.size(), 1);
                if (spec && spec_init && spec_init->context() && !best_ck->dft_state.empty()) {
                    llama_memory_seq_rm(llama_get_memory(spec_init->context()), 1, -1, -1);
                    llama_state_seq_set_data(spec_init->context(), best_ck->dft_state.data(), best_ck->dft_state.size(), 1);
                }
            }
            start_img_tok = best_ck->n_img_tok;
            ckpt_used_rows = best_ck->row_y;
        } else {
            llama_memory_seq_cp(mem, 0, 1, -1, -1);
        }
        res.cp_ms = now_ms() - t_cp0;

        common_batch fused(ctx);
        for (int32_t i = start_img_tok; i < n_img_tok; ++i) {
            llama_embd e = { embd + (size_t) i * n_embd_inp, 1, (size_t) n_embd_inp };
            llama_pos p[4];
            if (use_mrope) {
                p[0] = (llama_pos) rel_pos[i].t;
                p[1] = (llama_pos) rel_pos[i].y;
                p[2] = (llama_pos) rel_pos[i].x;
                p[3] = (llama_pos) rel_pos[i].z;
            } else {
                p[0] = prefix_n_pos + i;
                p[1] = p[2] = p[3] = 0;
            }
            fused.add_embd(e, p, /*seq_id=*/ 1, false);
        }

        for (size_t i = 0; i < suffix_tokens.size(); ++i) {
            const bool is_last = (i + 1 == suffix_tokens.size());
            const llama_pos sp = pos_after_img + (llama_pos) i;
            const int32_t idx = fused.add(suffix_tokens[i], sp, /*seq_id=*/ 1, is_last);
            if (use_mrope) {
                fused.tokens[idx].pos = { sp, sp, sp, 0 };
            }
        }

        const int32_t n_fused = fused.size();
        const int32_t n_batch_lim = (int32_t) llama_n_batch(ctx);
        const bool have_dft = (spec && spec_init && spec_init->context());
        if (have_dft && ckpt_used_rows == 0) {
            llama_memory_seq_rm(llama_get_memory(spec_init->context()), 1, -1, -1);
        }
        int32_t rc = 0;
        for (int32_t off = 0; off < n_fused; off += n_batch_lim) {
            int32_t n_cur = std::min(n_batch_lim, n_fused - off);
            rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, fused.get_sub_batch(off, n_cur));
            if (rc != 0) break;
            // Feed target GPU features into DFlash2 per sub-batch (never exceeds n_batch device buffer rows!)
            if (have_dft) {
                common_batch dft_view(ctx);
                for (int32_t i = 0; i < n_cur; ++i) {
                    dft_view.add(0, (llama_pos) (start_img_tok + off + i), /*seq_id=*/ 1, false);
                }
                common_speculative_process(spec, dft_view);
            }
        }
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(bm);

        if (rc != 0) {
            std::fprintf(stderr, "[flashcua] ERROR: fused llama_process failed rc=%d\n", rc);
            return res;
        }

        llama_tokens dummy_prompt = suffix_tokens;
        llama_pos dft_pos = (llama_pos) (n_img_tok + (int32_t) suffix_tokens.size());
        if (have_dft) {
            common_speculative_begin(spec, /*seq_id=*/ 1, dummy_prompt);
        }

        // Sample Token 0 immediately from fused prefill logits!
        const int32_t last_idx = (n_fused - 1) % n_batch_lim;
        const float * logits0 = llama_get_logits_ith(ctx, last_idx);
        llama_token tok = argmax_logits(logits0, n_vocab);
        res.pre_ms = now_ms() - t_pre0;

        // 4. Ultra-fast RIL Decode Loop (DFlash2 speculative or Pure AR) with instant '»' stop!
        const double t_dec0 = now_ms();
        std::string gen_text = (active_think_budget > 0) ? "" : cfg.asst_prefix;
        llama_pos n_past = pos_after_img + (llama_pos) suffix_tokens.size();

        // Strictly isolate post-</think> output so quoted RIL commands inside <think> NEVER trigger
        // premature stop, grammar-polishing hijack, or stale action execution!
        auto post_think_view = [&](const std::string & s) -> std::string {
            if (active_think_budget <= 0) return s;
            size_t end_th = s.find("</think>");
            if (end_th == std::string::npos) return "";
            return s.substr(end_th + 8);
        };

        auto is_ril_verb = [&](llama_token t) -> bool {
            return std::find(verb_tokens.begin(), verb_tokens.end(), t) != verb_tokens.end();
        };
        auto is_quoted_verb = [&](llama_token t) -> bool {
            return std::find(quoted_verb_tokens.begin(), quoted_verb_tokens.end(), t) != quoted_verb_tokens.end();
        };
        auto is_zero_verb = [&](llama_token t) -> bool {
            return std::find(zero_verb_tokens.begin(), zero_verb_tokens.end(), t) != zero_verb_tokens.end();
        };

        // Track 2-coord RIL click state for exact 0-cost grammar-guided speculation:
        //   - After RIL verb (e.g. "click"), speculatively verify '!' in the same pass!
        //   - After 3 digits of X (max 0..999), speculatively verify ',' in the same pass!
        //   - After 3 digits of Y (max 0..999) for 2-coord verbs, the click is complete -> stop without waiting for '»'!
        auto parse_coord_state = [&](const std::string & s, int & x_digits, bool & seen_comma, int & y_digits, bool & is_2coord) {
            x_digits = 0; seen_comma = false; y_digits = 0; is_2coord = false;
            size_t b = s.find("«");
            if (b == std::string::npos) return;
            size_t bang = s.find('!', b);
            if (bang == std::string::npos) return;
            std::string verb = s.substr(b + 2, bang - (b + 2)); // "«" is 2 UTF-8 bytes (0xC2 0xAB)
            is_2coord = (verb == "click" || verb == "right" || verb == "middle" || verb == "double" || verb == "double_click" || verb == "triple" || verb == "move");
            if (!is_2coord) return;
            for (size_t i = bang + 1; i < s.size(); ++i) {
                char ch = s[i];
                if (ch >= '0' && ch <= '9') {
                    if (!seen_comma) x_digits++; else y_digits++;
                } else if (ch == ',' && !seen_comma) {
                    seen_comma = true;
                } else {
                    is_2coord = false;
                    return;
                }
            }
        };

        auto append_and_check_stop = [&](llama_token t) -> bool {
            res.n_gen++;
            if (t == tok_im_end || llama_vocab_is_eog(vocab, t)) return true;
            std::string piece = common_token_to_piece(vocab, t, false);
            gen_text += piece;
            const std::string ptv = post_think_view(gen_text);
            if (!ptv.empty() && ptv.find("»") != std::string::npos) {
                return true;
            }
            if (cfg.ril_spec && cfg.early_stop_2coord && active_think_budget == 0) {
                int xd = 0, yd = 0; bool sc = false, is2 = false;
                parse_coord_state(ptv, xd, sc, yd, is2);
                if (is2 && sc && xd >= 1 && yd == 3) {
                    gen_text += "»";
                    return true;
                }
            }
            return res.n_gen >= eff_max_tok;
        };

        bool done = append_and_check_stop(tok);
        bool forced_close_think = false;
        common_batch dec_batch(ctx);
        llama_tokens draft_out;
        llama_tokens running_prompt = suffix_tokens;
        running_prompt.push_back(tok);
        const int32_t max_rs = std::max<int32_t>(0, (int32_t) llama_n_rs_seq(ctx));

        while (!done) {
            // Exact budget-forcing for --think <N>: if thinking reaches active_think_budget without closing </think>,
            // inject "</think>\n\n«" cleanly into target & drafter KV so a valid RIL command is ALWAYS emitted!
            if (active_think_budget > 0 && !forced_close_think && res.n_gen >= active_think_budget &&
                gen_text.find("</think>") == std::string::npos && !close_think_tokens.empty()) {
                forced_close_think = true;
                dec_batch.clear();
                dec_batch.add(tok, n_past, /*seq_id=*/ 1, false);
                for (size_t k = 0; k < close_think_tokens.size(); ++k) {
                    const bool is_last = (k + 1 == close_think_tokens.size());
                    dec_batch.add(close_think_tokens[k], n_past + 1 + (llama_pos) k, /*seq_id=*/ 1, is_last);
                }
                if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, dec_batch.get()) != 0) break;
                const int32_t n_inj = dec_batch.size();
                if (have_dft) {
                    for (int32_t j = 0; j < n_inj; ++j) dec_batch.tokens[j].pos[0] = dft_pos + j;
                    common_speculative_process(spec, dec_batch);
                    dft_pos += n_inj;
                }
                n_past += n_inj;
                res.n_gen += (int) close_think_tokens.size();
                gen_text += "</think>\n\n«";
                for (auto ct : close_think_tokens) running_prompt.push_back(ct);
                tok = argmax_logits(llama_get_logits_ith(ctx, n_inj - 1), n_vocab);
                running_prompt.push_back(tok);
                done = append_and_check_stop(tok);
                continue;
            }
            if (have_dft && max_rs >= 1) {
                const int32_t max_draft_allowed = std::min<int32_t>(std::min<int32_t>(11, max_rs), std::max<int32_t>(0, eff_max_tok - res.n_gen));
                auto & dp = common_speculative_get_draft_params(spec, /*seq_id=*/ 1);
                dp.drafting = (max_draft_allowed > 0);
                dp.n_max    = max_draft_allowed;
                dp.pos0     = dft_pos;
                dp.id_last  = tok;
                dp.prompt   = &running_prompt;
                draft_out.clear();
                dp.result   = &draft_out;
                dp.result_q = nullptr;
                dp.temp     = 0.0f;

                if (dp.drafting) {
                    const llama_pos dft_max_before = llama_memory_seq_pos_max(llama_get_memory(spec_init->context()), 1);
                    if (dft_pos > 0 && dft_max_before >= 0 && dft_max_before + 1 != dft_pos) {
                        dft_wipe_count++;
                        std::fprintf(stderr, "[flashcua] WARN: dft KV desync (pos_max=%d vs dft_pos=%d, wipes=%llu)\n",
                                     (int) dft_max_before, (int) dft_pos, (unsigned long long) dft_wipe_count);
                    }
                    common_speculative_draft(spec);
                    // CRITICAL (matching llama-server server-context.cpp): remove the temporary noise-block
                    // KV cells [dft_pos .. dft_pos + n_block - 1] immediately after draft() so the next
                    // common_speculative_process() sees strictly consecutive p_first == p_last + 1 and
                    // NEVER wipes ctx_dft's prompt + image feature KV cache!
                    llama_memory_seq_rm(llama_get_memory(spec_init->context()), 1, dft_pos, -1);
                }

                // Lossless RIL Grammar-Constrained Draft Polishing (strictly on post-</think> view!):
                const std::string ptv = post_think_view(gen_text);
                if (cfg.ril_spec && max_draft_allowed > 0 && !ptv.empty()) {
                    if (tok_bang != LLAMA_TOKEN_NULL && is_ril_verb(tok) && ptv.find('!') == std::string::npos) {
                        if (is_zero_verb(tok) && tok_close_guil != LLAMA_TOKEN_NULL) {
                            draft_out = { tok_bang, tok_close_guil };
                        } else if (is_quoted_verb(tok) && tok_quote != LLAMA_TOKEN_NULL) {
                            if (draft_out.empty()) {
                                draft_out = { tok_bang, tok_quote };
                            } else if (draft_out.size() == 1) {
                                draft_out[0] = tok_bang;
                                draft_out.push_back(tok_quote);
                            } else {
                                draft_out[0] = tok_bang;
                                draft_out[1] = tok_quote;
                            }
                        } else {
                            if (draft_out.empty()) draft_out.push_back(tok_bang);
                            else draft_out[0] = tok_bang;
                        }
                    } else if (tok_comma != LLAMA_TOKEN_NULL) {
                        int xd = 0, yd = 0; bool sc = false, is2 = false;
                        parse_coord_state(ptv, xd, sc, yd, is2);
                        if (is2 && !sc && xd == cfg.max_x_digits) {
                            if (draft_out.empty()) draft_out.push_back(tok_comma);
                            else draft_out[0] = tok_comma;
                        } else if (is2 && sc && xd >= 1 && yd == 3 && tok_close_guil != LLAMA_TOKEN_NULL) {
                            draft_out = { tok_close_guil };
                        }
                    }
                    // Trim any wasted draft tokens after '»' or completed 3-digit Y coordinate
                    std::string sim = ptv;
                    for (size_t j = 0; j < draft_out.size(); ++j) {
                        if (draft_out[j] == tok_im_end || draft_out[j] == tok_close_guil) {
                            draft_out.resize(j + 1);
                            break;
                        }
                        sim += common_token_to_piece(vocab, draft_out[j], false);
                        int xd = 0, yd = 0; bool sc = false, is2 = false;
                        parse_coord_state(sim, xd, sc, yd, is2);
                        if (is2 && !sc && xd == cfg.max_x_digits && j + 1 < draft_out.size() && tok_comma != LLAMA_TOKEN_NULL) {
                            draft_out[j + 1] = tok_comma;
                        }
                        if (is2 && sc && xd >= 1 && yd == 3) {
                            if (cfg.early_stop_2coord) {
                                draft_out.resize(j + 1);
                                break;
                            } else if (tok_close_guil != LLAMA_TOKEN_NULL) {
                                if (j + 1 < draft_out.size()) {
                                    draft_out[j + 1] = tok_close_guil;
                                    draft_out.resize(j + 2);
                                } else {
                                    draft_out.push_back(tok_close_guil);
                                }
                                break;
                            }
                        }
                    }
                    // Strictly clamp polished draft length to max_draft_allowed (<= n_rs_seq!)
                    if ((int32_t) draft_out.size() > max_draft_allowed) {
                        draft_out.resize((size_t) max_draft_allowed);
                    }
                }

                // Verify [tok, draft_out[0..K-1]] in ONE single target forward pass!
                const int32_t n_draft = (int32_t) draft_out.size();
                res.n_drafted += n_draft;

                dec_batch.clear();
                dec_batch.add(tok, n_past, /*seq_id=*/ 1, true);
                for (int32_t j = 0; j < n_draft; ++j) {
                    dec_batch.add(draft_out[j], n_past + 1 + j, /*seq_id=*/ 1, true);
                }

                if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, dec_batch.get()) != 0) {
                    std::fprintf(stderr, "[flashcua] ERROR: spec verify failed\n");
                    break;
                }

                // Greedy verification!
                int32_t n_acc = 0;
                llama_token next_tok = LLAMA_TOKEN_NULL;
                for (int32_t j = 0; j <= n_draft; ++j) {
                    const float * lg = llama_get_logits_ith(ctx, j);
                    llama_token t_tgt = argmax_logits(lg, n_vocab);
                    if (j < n_draft && t_tgt == draft_out[j]) {
                        n_acc++;
                        running_prompt.push_back(t_tgt);
                        if (append_and_check_stop(t_tgt)) {
                            done = true;
                            break;
                        }
                    } else {
                        next_tok = t_tgt;
                        break;
                    }
                }
                res.n_acc += n_acc;

                // Roll back rejected KV entries on seq 1 if any
                const llama_pos keep_end = n_past + 1 + n_acc;
                if (n_acc < n_draft) {
                    llama_memory_seq_rm(mem, 1, keep_end, -1);
                }

                // Update DFlash2 with accepted tokens using exact consecutive dft_pos!
                if (!done) {
                    dec_batch.tokens.resize((size_t) (1 + n_acc));
                    for (int32_t j = 0; j <= n_acc; ++j) {
                        dec_batch.tokens[j].pos[0] = dft_pos + j;
                    }
                    common_speculative_process(spec, dec_batch);
                    common_speculative_accept(spec, /*seq_id=*/ 1, (uint16_t) n_acc);

                    dft_pos += 1 + n_acc;
                    n_past = keep_end;
                    tok = next_tok;
                    running_prompt.push_back(tok);
                    done = append_and_check_stop(tok);
                } else {
                    common_speculative_accept(spec, /*seq_id=*/ 1, (uint16_t) n_acc);
                }
            } else {
                // Pure AR + RIL Grammar-Guided Zero-Cost Speculation (gated on n_rs_seq >= 1 so recurrent GDN layers never desync!)
                llama_token spec_tok = LLAMA_TOKEN_NULL;
                const std::string ptv = post_think_view(gen_text);
                if (cfg.ril_spec && max_rs >= 1 && !ptv.empty()) {
                    if (tok_bang != LLAMA_TOKEN_NULL && is_ril_verb(tok) && ptv.find('!') == std::string::npos) {
                        spec_tok = tok_bang;
                    } else if (tok_comma != LLAMA_TOKEN_NULL) {
                        int xd = 0, yd = 0; bool sc = false, is2 = false;
                        parse_coord_state(ptv, xd, sc, yd, is2);
                        if (is2 && !sc && xd == cfg.max_x_digits) {
                            spec_tok = tok_comma;
                        }
                    }
                }

                dec_batch.clear();
                dec_batch.add(tok, n_past, /*seq_id=*/ 1, true);
                if (spec_tok != LLAMA_TOKEN_NULL) {
                    dec_batch.add(spec_tok, n_past + 1, /*seq_id=*/ 1, true);
                }
                if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, dec_batch.get()) != 0) {
                    std::fprintf(stderr, "[flashcua] ERROR: decode failed\n");
                    break;
                }

                llama_token t0 = argmax_logits(llama_get_logits_ith(ctx, 0), n_vocab);
                if (spec_tok != LLAMA_TOKEN_NULL) {
                    res.n_drafted += 1;
                    if (t0 == spec_tok) {
                        // Exact match! Accept spec_tok AND grab the next token from logits[1] in the SAME pass!
                        res.n_acc += 1;
                        n_past += 2;
                        if (append_and_check_stop(t0)) {
                            done = true;
                        } else {
                            tok = argmax_logits(llama_get_logits_ith(ctx, 1), n_vocab);
                            done = append_and_check_stop(tok);
                        }
                    } else {
                        // Roll back the speculative KV entry cleanly
                        llama_memory_seq_rm(mem, 1, n_past + 1, -1);
                        n_past += 1;
                        tok = t0;
                        done = append_and_check_stop(tok);
                    }
                } else {
                    n_past += 1;
                    tok = t0;
                    done = append_and_check_stop(tok);
                }
            }
        }
        res.dec_ms = now_ms() - t_dec0;
        res.ckpt_rows = ckpt_used_rows;
        res.tot_ms = now_ms() - t_all0;
        if (active_think_budget > 0) {
            // Strip <think>...</think> prefix and ONLY return a complete «...» strictly AFTER </think>
            // (never leak raw <think> text back to RilReader so quoted thoughts can NEVER execute!).
            const std::string ptv = post_think_view(gen_text);
            size_t b = ptv.find("«");
            size_t e = (b != std::string::npos) ? ptv.find("»", b) : std::string::npos;
            if (b != std::string::npos && e != std::string::npos) {
                res.ril = ptv.substr(b, e - b + 2); // "»" is 2 UTF-8 bytes
            } else {
                res.ril = "";
            }
        } else {
            res.ril = gen_text;
        }

        // Build/refresh GPU-resident top-row checkpoints immediately on Frame 0 / scene cut so
        // real desktop apps immediately reuse unchanged top rows (titlebar/toolbar/header) on Step 2+
        // without waiting for 100% full-screen static certification! Still upgrades to bit-exact bg_embd
        // whenever 100% clean background certification completes (e.g. Aim Trainer).
        if (cfg.row_ckpt && grid_aligned && have_embd_cache && (int) embd_cache.size() == n_img_tok * n_embd_inp) {
            if (!have_row_ckpts) {
                build_row_checkpoints(w, h, embd_cache.data(), rel_pos);
            } else if (bg_just_completed && !row_ckpt_clean) {
                build_row_checkpoints(w, h, bg_embd.data(), rel_pos);
                row_ckpt_clean = true;
            }
        }
        return res;
    }
};

int main(int argc, char ** argv) {
    EngineCfg cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if      (a == "--model"   && i + 1 < argc) cfg.model_path   = argv[++i];
        else if (a == "--drafter" && i + 1 < argc) cfg.drafter_path = argv[++i];
        else if (a == "--dft-lora"&& i + 1 < argc) cfg.dft_lora     = argv[++i];
        else if (a == "--mmproj"  && i + 1 < argc) cfg.mmproj_path  = argv[++i];
        else if (a == "--sys"     && i + 1 < argc) cfg.sys_prompt   = argv[++i];
        else if (a == "--task"    && i + 1 < argc) cfg.user_prefix  = argv[++i];
        else if (a == "--prefix"  && i + 1 < argc) cfg.asst_prefix  = argv[++i];
        else if (a == "--max-tok" && i + 1 < argc) cfg.max_tokens        = std::atoi(argv[++i]);
        else if (a == "--think"   && i + 1 < argc) cfg.think_budget      = std::atoi(argv[++i]);
        else if (a == "--max-xd"  && i + 1 < argc) cfg.max_x_digits      = std::atoi(argv[++i]);
        else if (a == "--rlt"     && i + 1 < argc) cfg.rlt_budget   = std::atoi(argv[++i]);
        else if (a == "--rlt-thr" && i + 1 < argc) cfg.rlt_thresh   = std::atoi(argv[++i]);
        else if (a == "--rlt-halo"&& i + 1 < argc) cfg.rlt_halo     = std::atoi(argv[++i]);
        else if (a == "--row-ckpt")                cfg.row_ckpt     = true;
        else if (a == "--mmproj-ane")              cfg.mmproj_ane   = true;
        else if (a == "--no-draft")                cfg.use_drafter      = false;
        else if (a == "--no-ril-spec")             cfg.ril_spec         = false;
        else if (a == "--no-early-stop")           cfg.early_stop_2coord = false;
        else if (a == "--pipe")                    cfg.pipe_mode        = true;
        else if (a == "--bench")                   cfg.bench_mode   = true;
        else if (a == "--verbose")                 cfg.quiet        = false;
    }
    if (!cfg.pipe_mode && !cfg.bench_mode) cfg.bench_mode = true;

    const double t0 = now_ms();
    FlashCuaEngine eng;
    if (!eng.init(cfg)) return 1;
    std::fprintf(stderr, "[flashcua] READY in %.0f ms (prefix=%zu tok, suffix=%zu tok, drafter=%s, mmproj=%s)\n",
                 now_ms() - t0, eng.prefix_tokens.size(), eng.suffix_tokens.size(),
                 eng.spec ? "DFlash2" : "PureAR", cfg.mmproj_path.c_str());

    if (cfg.bench_mode) {
        const std::vector<std::pair<int, int>> sizes = (cfg.rlt_budget > 0)
            ? std::vector<std::pair<int, int>>{ {640, 384}, {448, 256} }
            : std::vector<std::pair<int, int>>{ {640, 384}, {448, 256}, {320, 192}, {256, 160} };
        // Diverse 10-target accuracy & speed gauntlet across the full screen!
        const std::vector<std::pair<float, float>> targets = {
            {0.65f, 0.42f}, {0.31f, 0.71f}, {0.78f, 0.29f}, {0.48f, 0.62f}, {0.22f, 0.35f},
            {0.55f, 0.50f}, {0.36f, 0.78f}, {0.61f, 0.46f}, {0.82f, 0.68f}, {0.19f, 0.80f}
        };
        std::vector<uint8_t> rgb;
        for (const std::string & pfx : { std::string("«"), std::string("«click!") }) {
            eng.set_task_and_prefix(cfg.user_prefix, pfx);
            std::printf("\n=== PREFIX %s (drafter=%s, rlt=%d, halo=%d, row_ckpt=%d) ===\n",
                        pfx.c_str(), eng.spec ? "DFlash2" : "PureAR", cfg.rlt_budget, cfg.rlt_halo, (int) cfg.row_ckpt);
            for (auto [w, h] : sizes) {
                eng.reset_temporal_caches();
                std::vector<double> tots, vits, pres, decs, errs;
                int hits = 0, tested = 0, tot_dft = 0, tot_acc = 0, tot_rows = 0;
                int last_img = 0;
                for (size_t i = 0; i < targets.size(); ++i) {
                    make_aim_rgb(w, h, targets[i].first, targets[i].second, rgb);
                    FrameResult r = eng.infer_rgb(w, h, rgb.data());
                    if (i >= 1) { // skip 1st warmup for each shape
                        tots.push_back(r.tot_ms);
                        vits.push_back(r.vit_ms);
                        pres.push_back(r.pre_ms);
                        decs.push_back(r.dec_ms);
                        last_img = r.n_img_tok;
                        tot_dft += r.n_drafted;
                        tot_acc += r.n_acc;
                        tot_rows += r.ckpt_rows;
                        // Parse «click!X,Y» and compute pixel error on 960x544 Aim Trainer scale (r=40px)!
                        int gx = (int) (targets[i].first * 999), gy = (int) (targets[i].second * 999);
                        int px = -1, py = -1;
                        size_t b = r.ril.find('!');
                        if (b != std::string::npos) {
                            std::sscanf(r.ril.c_str() + b + 1, "%d,%d", &px, &py);
                        }
                        double err_px = (px >= 0 && py >= 0)
                            ? std::hypot((px - gx) / 999.0 * 960.0, (py - gy) / 999.0 * 544.0)
                            : 999.0;
                        errs.push_back(err_px);
                        if (err_px < 40.0) hits++;
                        tested++;
                        if (i <= 5) {
                            std::printf("    t%zu gt=(%3d,%3d) -> %-16s err=%4.1fpx | tot=%5.1f (vit=%4.1f pre=%5.1f dec=%5.1f) rows=%d acc=%d/%d\n",
                                        i, gx, gy, r.ril.c_str(), err_px, r.tot_ms, r.vit_ms, r.pre_ms, r.dec_ms, r.ckpt_rows, r.n_acc, r.n_drafted);
                        }
                    }
                }
                auto med = [](std::vector<double> v) {
                    std::sort(v.begin(), v.end());
                    return v[v.size() / 2];
                };
                double mean_err = 0.0;
                for (double e : errs) mean_err += e;
                mean_err /= std::max(1, tested);
                std::printf("  %4dx%-3d (%3d tok) | HITS=%d/%d (mean_err=%4.1fpx) | MED TOTAL=%5.1f ms (min=%5.1f) | vit=%4.1f pre=%5.1f dec=%5.1f | avg_rows=%.1f acc=%d/%d\n",
                            w, h, last_img, hits, tested, mean_err, med(tots), *std::min_element(tots.begin(), tots.end()),
                            med(vits), med(pres), med(decs), (double) tot_rows / std::max(1, tested), tot_acc, tot_dft);
                std::fflush(stdout);
            }
        }
        return 0;
    }

    // --pipe mode: signal ready on stdout, then loop reading binary frames!
    std::printf("{\"ready\":true,\"prefix_tok\":%zu,\"suffix_tok\":%zu}\n",
                eng.prefix_tokens.size(), eng.suffix_tokens.size());
    std::fflush(stdout);

    std::vector<uint8_t> rgb;
    while (true) {
        uint32_t hdr[5]; // magic, w, h, flags, task_len
        if (!read_exact(stdin, hdr, sizeof(hdr))) break;
        if (hdr[0] != 0x46435541u) { // 'FCUA'
            std::fprintf(stderr, "[flashcua] ERROR: bad frame magic 0x%08x\n", hdr[0]);
            break;
        }
        const uint32_t w = hdr[1], h = hdr[2], flags = hdr[3], task_len = hdr[4];
        if (w < 64 || h < 64 || w > 4096 || h > 4096 || (w % 32 != 0) || (h % 32 != 0) || task_len > (1u << 20)) {
            std::fprintf(stderr, "[flashcua] ERROR: invalid pipe header w=%u h=%u task_len=%u (must be 64..4096 & mult of 32)\n",
                         w, h, task_len);
            break;
        }
        if (flags & 1u) {
            eng.reset_temporal_caches();
        }
        // Optional dynamic per-frame gear shift: bit 2 (4) enables bits 16..23 as per-frame think_budget
        // (and restores base_think_budget cleanly when bit 2 is unset!).
        const int frame_think = (flags & 4u) ? (int) ((flags >> 16) & 0xFFu) : -1;
        if (task_len > 0) {
            std::string new_task(task_len, '\0');
            if (!read_exact(stdin, new_task.data(), task_len)) break;
            if (flags & 2u) {
                // Fast post-image suffix note update (keeps Chunk-0 & GPU row_ckpts 100% hot!)
                eng.set_post_img_note(new_task, frame_think);
            } else {
                if (new_task != eng.cached_task) {
                    eng.set_task_and_prefix(new_task, eng.cfg.asst_prefix);
                }
                eng.set_post_img_note(eng.last_post_note, frame_think);
            }
        } else {
            eng.set_post_img_note((flags & 2u) ? "" : eng.last_post_note, frame_think);
        }
        const size_t nbytes = (size_t) w * h * 3;
        rgb.resize(nbytes);
        if (!read_exact(stdin, rgb.data(), nbytes)) break;

        FrameResult r = eng.infer_rgb((int) w, (int) h, rgb.data());
        std::printf("{\"ril\":\"%s\",\"cp_ms\":%.2f,\"vit_ms\":%.2f,\"pre_ms\":%.2f,\"dec_ms\":%.2f,\"tot_ms\":%.2f,\"img_tok\":%d,\"rows\":%d,\"gen\":%d,\"acc\":%d,\"draft\":%d}\n",
                    json_escape(r.ril).c_str(), r.cp_ms, r.vit_ms, r.pre_ms, r.dec_ms, r.tot_ms,
                    r.n_img_tok, r.ckpt_rows, r.n_gen, r.n_acc, r.n_drafted);
        std::fflush(stdout);
    }
    return 0;
}
