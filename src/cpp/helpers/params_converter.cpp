#include "params_converter.h"

#include <cmath>
#include <string>
#include <utility>
#include <vector>

#include "image_helpers.h"

namespace ParamsConverter {

namespace {

// Reads one JS option object into a builder. `path` prefixes error messages
// (e.g. "sampleParams.guidance") so failures name the exact JS option.
class Reader {
  public:
    Reader(Napi::Object obj, std::string path, Native::OptBuilder& b)
        : obj_(obj), path_(std::move(path)), b_(b) {}

    Native::OptBuilder& builder() { return b_; }

    std::string Name(const char* js) const { return path_.empty() ? js : path_ + "." + js; }

    // Supplied = present and neither undefined nor null.
    bool Has(const char* js) const {
        Napi::Value v = obj_.Get(js);
        return !v.IsUndefined() && !v.IsNull();
    }

    Napi::Value Get(const char* js) const { return obj_.Get(js); }

    // Nested option object; returns false (and leaves `out` alone) when absent.
    bool Child(const char* js, Napi::Object& out) {
        if (!Has(js)) return false;
        Napi::Value v = obj_.Get(js);
        if (!v.IsObject() || v.IsArray()) {
            TypeError(js, "an object");
            return false;
        }
        out = v.As<Napi::Object>();
        return true;
    }

    bool ReadString(const char* js, std::string& out) {
        if (!Has(js)) return false;
        Napi::Value v = obj_.Get(js);
        if (!v.IsString()) return TypeError(js, "a string");
        out = v.As<Napi::String>().Utf8Value();
        return true;
    }

    bool ReadBool(const char* js, bool& out) {
        if (!Has(js)) return false;
        Napi::Value v = obj_.Get(js);
        if (!v.IsBoolean()) return TypeError(js, "a boolean");
        out = v.As<Napi::Boolean>().Value();
        return true;
    }

    bool ReadNumber(const char* js, double& out) {
        if (!Has(js)) return false;
        Napi::Value v = obj_.Get(js);
        if (!v.IsNumber()) return TypeError(js, "a number");
        out = v.As<Napi::Number>().DoubleValue();
        return true;
    }

    // Empty strings are treated as omitted: the previous C API read "" as
    // "not configured" for paths and modes, while the new setters would
    // store it as an explicit (usually invalid) value.
    void String(const char* js, const char* key) {
        std::string s;
        if (ReadString(js, s) && !s.empty()) {
            b_.Label(Name(js));
            b_.SetString(key, s);
        }
    }

    void Bool(const char* js, const char* key) {
        bool v;
        if (ReadBool(js, v)) {
            b_.Label(Name(js));
            b_.SetBool(key, v);
        }
    }

    // Integers truncate toward zero like the previous Int32Value() reads.
    // `skip_zero` keeps 0 meaning "automatic" for keys where the previous C
    // API treated 0 as unset but the new setters reject it.
    void Int(const char* js, const char* key, bool skip_zero = false) {
        double d;
        if (!ReadNumber(js, d)) return;
        if (!std::isfinite(d)) {
            TypeError(js, "a finite number");
            return;
        }
        const int64_t v = static_cast<int64_t>(std::trunc(d));
        if (skip_zero && v == 0) return;
        b_.Label(Name(js));
        b_.SetInt(key, v);
    }

    // Thread counts: zero and negative values meant "automatic" in the
    // previous C API (and -1 is the usual idiom); the new setter requires
    // >= 1, so those keep the library default instead of being rejected.
    void ThreadCount(const char* js, const char* key) {
        double d;
        if (!ReadNumber(js, d)) return;
        if (std::isnan(d)) {
            TypeError(js, "a finite number");
            return;
        }
        if (d < 1) return;
        b_.Label(Name(js));
        b_.SetInt(key, static_cast<int64_t>(std::trunc(d)));
    }

    // Non-finite values keep the library default (the previous structs used
    // INFINITY as the "automatic" sentinel for eta / flow shift).
    void Float(const char* js, const char* key, bool skip_zero = false) {
        double d;
        if (!ReadNumber(js, d) || !std::isfinite(d)) return;
        if (skip_zero && d == 0.0) return;
        b_.Label(Name(js));
        b_.SetFloat(key, d);
    }

    void Image(const char* js, const char* key) {
        if (!Has(js)) return;
        std::string error;
        Native::TensorPtr t = ImageHelpers::ToTensor(obj_.Get(js), Name(js), error);
        if (!t) {
            b_.Fail(SD_STATUS_INVALID_ARGUMENT, error);
            return;
        }
        b_.Label(Name(js));
        b_.SetTensor(key, t.get());  // the option retains the tensor
    }

    void ImageList(const char* js, const char* key) {
        Napi::Array arr;
        if (!Array(js, arr) || arr.Length() == 0) return;
        std::vector<Native::TensorPtr> owned;
        std::vector<const sd_tensor_t*> ptrs;
        for (uint32_t i = 0; i < arr.Length(); i++) {
            std::string error;
            Native::TensorPtr t = ImageHelpers::ToTensor(arr.Get(i), Name(js) + "[" + std::to_string(i) + "]", error);
            if (!t) {
                b_.Fail(SD_STATUS_INVALID_ARGUMENT, error);
                return;
            }
            ptrs.push_back(t.get());
            owned.push_back(std::move(t));
        }
        b_.Label(Name(js));
        b_.SetTensors(key, ptrs);
    }

    // Equal-sized frames packed into one U8 [C, W, H, T] tensor.
    void FrameSequence(const char* js, const char* key) {
        Napi::Array arr;
        if (!Array(js, arr) || arr.Length() == 0) return;
        std::vector<ImageHelpers::ImageView> views(arr.Length());
        std::vector<const void*> chunks;
        for (uint32_t i = 0; i < arr.Length(); i++) {
            std::string error;
            if (!ImageHelpers::ReadImage(arr.Get(i), Name(js) + "[" + std::to_string(i) + "]", views[i], error)) {
                b_.Fail(SD_STATUS_INVALID_ARGUMENT, error);
                return;
            }
            if (views[i].width != views[0].width || views[i].height != views[0].height ||
                views[i].channel != views[0].channel) {
                b_.Fail(SD_STATUS_INVALID_ARGUMENT, Name(js) + ": all frames must share width, height and channel");
                return;
            }
            chunks.push_back(views[i].data);
        }
        const int64_t shape[4] = {views[0].channel, views[0].width, views[0].height,
                                  static_cast<int64_t>(arr.Length())};
        Native::TensorPtr t(sd_tensor_create_from_chunks(SD_TENSOR_U8, 4, shape, chunks.data(), chunks.size(),
                                                         views[0].bytes));
        if (!t) {
            b_.Fail(SD_STATUS_INVALID_ARGUMENT,
                    Native::Failure::Capture(SD_STATUS_INVALID_ARGUMENT).Describe(Name(js) + ": tensor creation failed"));
            return;
        }
        b_.Label(Name(js));
        b_.SetTensor(key, t.get());
    }

    void Floats(const char* js, const char* key) {
        Napi::Array arr;
        if (!Array(js, arr) || arr.Length() == 0) return;
        std::vector<float> values(arr.Length());
        for (uint32_t i = 0; i < arr.Length(); i++) {
            Napi::Value v = arr.Get(i);
            if (!v.IsNumber()) {
                TypeError(js, "an array of numbers");
                return;
            }
            values[i] = v.As<Napi::Number>().FloatValue();
        }
        b_.Label(Name(js));
        b_.SetFloats(key, values);
    }

    void Loras(const char* js, const char* key) {
        Napi::Array arr;
        if (!Array(js, arr) || arr.Length() == 0) return;
        std::vector<std::string> paths(arr.Length());
        std::vector<sd_lora_t> loras(arr.Length());
        for (uint32_t i = 0; i < arr.Length(); i++) {
            Napi::Value v = arr.Get(i);
            const std::string item = Name(js) + "[" + std::to_string(i) + "]";
            if (!v.IsObject()) {
                b_.Fail(SD_STATUS_TYPE_MISMATCH, "option '" + item + "' must be an object { path, multiplier? }");
                return;
            }
            Reader r(v.As<Napi::Object>(), item, b_);
            if (!r.ReadString("path", paths[i]) || paths[i].empty()) {
                if (b_.ok()) b_.Fail(SD_STATUS_INVALID_ARGUMENT, "option '" + item + ".path' is required");
                return;
            }
            double mult = 1.0;
            r.ReadNumber("multiplier", mult);
            bool high = false;
            r.ReadBool("isHighNoise", high);
            if (!b_.ok()) return;
            loras[i].path = paths[i].c_str();
            loras[i].multiplier = static_cast<float>(mult);
            loras[i].is_high_noise = high;
        }
        b_.Label(Name(js));
        b_.SetLoras(key, loras);  // the setter copies the paths
    }

    void Embeddings(const char* js, const char* key) {
        Napi::Array arr;
        if (!Array(js, arr) || arr.Length() == 0) return;
        std::vector<std::string> names(arr.Length()), paths(arr.Length());
        std::vector<sd_embedding_t> embeddings(arr.Length());
        for (uint32_t i = 0; i < arr.Length(); i++) {
            Napi::Value v = arr.Get(i);
            const std::string item = Name(js) + "[" + std::to_string(i) + "]";
            if (!v.IsObject()) {
                b_.Fail(SD_STATUS_TYPE_MISMATCH, "option '" + item + "' must be an object { name, path }");
                return;
            }
            Reader r(v.As<Napi::Object>(), item, b_);
            r.ReadString("name", names[i]);
            r.ReadString("path", paths[i]);
            if (!b_.ok()) return;
            embeddings[i].name = names[i].c_str();
            embeddings[i].path = paths[i].c_str();
        }
        b_.Label(Name(js));
        b_.SetEmbeddings(key, embeddings);
    }

    // Rejects an option whose feature upstream moved to DGL-only workflows.
    void Removed(const char* js, const std::string& feature) {
        b_.Fail(SD_STATUS_UNSUPPORTED,
                "option '" + Name(js) + "' is no longer supported: " + feature +
                    " moved to explicit DGL workflows in stable-diffusion.cpp master-1278 "
                    "and is not available in this version");
    }

  private:
    bool Array(const char* js, Napi::Array& out) {
        if (!Has(js)) return false;
        Napi::Value v = obj_.Get(js);
        if (!v.IsArray()) return TypeError(js, "an array");
        out = v.As<Napi::Array>();
        return true;
    }

    bool TypeError(const char* js, const char* expected) {
        b_.Fail(SD_STATUS_TYPE_MISMATCH, "option '" + Name(js) + "' must be " + expected);
        return false;
    }

    Napi::Object obj_;
    std::string path_;
    Native::OptBuilder& b_;
};

void Guidance(Reader& s) {
    Napi::Object g;
    if (!s.Child("guidance", g)) return;
    Reader r(g, s.Name("guidance"), s.builder());
    r.Float("txtCfg", "sample.guidance.txt_cfg");
    r.Float("imgCfg", "sample.guidance.img_cfg");
    r.Float("distilledGuidance", "sample.guidance.distilled_guidance");

    // An slg object that does nothing (scale 0, no layers) stays accepted so
    // option objects built from the old defaults keep working.
    Napi::Object slg;
    if (r.Child("slg", slg)) {
        Reader sr(slg, r.Name("slg"), r.builder());
        double scale = 0.0;
        sr.ReadNumber("scale", scale);
        Napi::Value layers = slg.Get("layers");
        const bool has_layers = layers.IsArray() && layers.As<Napi::Array>().Length() > 0;
        if (scale != 0.0 || has_layers) r.Removed("slg", "skip-layer guidance (SLG)");
    }
}

void SampleParams(Reader& r) {
    Napi::Object sp;
    if (!r.Child("sampleParams", sp)) return;
    Reader s(sp, "sampleParams", r.builder());
    Guidance(s);
    s.String("scheduler", "sample.scheduler");
    s.String("sampleMethod", "sample.method");
    s.Int("sampleSteps", "sample.steps");
    s.Float("eta", "sample.eta");
    s.Float("flowShift", "sample.flow_shift");
    s.Floats("customSigmas", "sample.sigmas");
    s.String("extraArgs", "sample.args");
    double shifted = 0.0;
    if (s.ReadNumber("shiftedTimestep", shifted) && shifted != 0.0) s.Removed("shiftedTimestep", "timestep shifting");
}

void Tiling(Reader& r) {
    Napi::Object t;
    if (!r.Child("vaeTiling", t)) return;
    Reader v(t, "vaeTiling", r.builder());
    v.Bool("enabled", "vae_tiling.enabled");
    v.Bool("temporalTiling", "vae_tiling.temporal_tiling");
    // The JS names keep the older _x/_y spelling.
    v.Int("tileSizeX", "vae_tiling.tile_size_w", true);
    v.Int("tileSizeY", "vae_tiling.tile_size_h", true);
    v.Float("targetOverlap", "vae_tiling.target_overlap");
    v.Float("relSizeX", "vae_tiling.rel_size_w", true);
    v.Float("relSizeY", "vae_tiling.rel_size_h", true);
    v.String("extraTilingArgs", "vae_tiling.extra_tiling_args");
}

void Cache(Reader& r) {
    Napi::Object c;
    if (!r.Child("cache", c)) return;
    Reader v(c, "cache", r.builder());
    std::string mode;
    if (v.ReadString("mode", mode) && !mode.empty()) {
        if (mode == "cachedit") mode = "cache_dit";  // previous JS spelling
        v.builder().Label(v.Name("mode"));
        v.builder().SetString("cache.mode", mode);
    }
    v.Float("reuseThreshold", "cache.reuse_threshold");
    v.Float("startPercent", "cache.start_percent");
    v.Float("endPercent", "cache.end_percent");
    v.Float("errorDecayRate", "cache.error_decay_rate");
    v.Bool("useRelativeThreshold", "cache.use_relative_threshold");
    v.Bool("resetErrorOnCompute", "cache.reset_error_on_compute");
    v.Int("fnComputeBlocks", "cache.fn_compute_blocks");
    v.Int("bnComputeBlocks", "cache.bn_compute_blocks");
    v.Float("residualDiffThreshold", "cache.residual_diff_threshold");
    v.Int("maxWarmupSteps", "cache.max_warmup_steps");
    v.Int("maxCachedSteps", "cache.max_cached_steps");
    v.Int("maxContinuousCachedSteps", "cache.max_continuous_cached_steps");
    v.Int("taylorseerNDerivatives", "cache.taylorseer_n_derivatives");
    v.Int("taylorseerSkipInterval", "cache.taylorseer_skip_interval");
    v.String("scmMask", "cache.scm_mask");
    // Upstream bug (docs/UPSTREAM_BUGS.md #5): the setter accepts
    // cache.scm_policy_dynamic but the generated DGL rejects it, and the
    // runtime always behaves as `true`. Forwarding nothing for `true` is
    // therefore exact; `false` cannot be honoured.
    bool scm_dynamic;
    if (v.ReadBool("scmPolicyDynamic", scm_dynamic) && !scm_dynamic)
        v.builder().Fail(SD_STATUS_UNSUPPORTED,
                         "option 'cache.scmPolicyDynamic': false is not honoured by stable-diffusion.cpp "
                         "master-1278 (the engine always uses the dynamic policy)");
    v.Float("spectrumW", "cache.spectrum_w");
    v.Int("spectrumM", "cache.spectrum_m");
    v.Float("spectrumLam", "cache.spectrum_lam");
    v.Int("spectrumWindowSize", "cache.spectrum_window_size");
    v.Float("spectrumFlexWindow", "cache.spectrum_flex_window");
    v.Int("spectrumWarmupSteps", "cache.spectrum_warmup_steps");
    v.Float("spectrumStopPercent", "cache.spectrum_stop_percent");
}

void Hires(Reader& r) {
    Napi::Object h;
    if (!r.Child("hires", h)) return;
    Reader v(h, "hires", r.builder());
    v.Bool("enabled", "hires.enabled");
    v.String("upscaler", "hires.upscaler");  // upstream now takes the snake_case names directly
    v.String("modelPath", "hires.model_path");
    v.Float("scale", "hires.scale");
    v.Int("targetWidth", "hires.target_width");
    v.Int("targetHeight", "hires.target_height");
    v.Int("steps", "hires.steps");
    v.Float("denoisingStrength", "hires.denoising_strength");
    v.Int("upscaleTileSize", "hires.upscale_tile_size", true);
    v.Floats("customSigmas", "hires.sigmas");
}

// Fields shared by image and video generation.
void CommonGeneration(Reader& r) {
    r.String("prompt", "prompt");
    r.String("negativePrompt", "negative_prompt");
    r.Int("clipSkip", "clip_skip");
    r.Int("width", "width");
    r.Int("height", "height");
    r.Float("strength", "strength");
    r.Int("seed", "seed");
    r.Bool("circularX", "circular_x");
    r.Bool("circularY", "circular_y");
    r.Image("initImage", "init_image");
    r.Loras("loras", "loras");
    SampleParams(r);
    Tiling(r);
    Cache(r);
}

}  // namespace

Native::OptBuilder BuildContextOptions(const Napi::Object& opts) {
    Native::OptBuilder b(sd_ctx_opt_create());
    Reader r(opts, "", b);

    r.String("modelPath", "model_path");
    r.String("clipLPath", "clip_l_path");
    r.String("clipGPath", "clip_g_path");
    r.String("clipVisionPath", "clip_vision_path");
    r.String("t5xxlPath", "t5xxl_path");
    r.String("llmPath", "llm_path");
    r.String("llmVisionPath", "llm_vision_path");
    r.String("diffusionModelPath", "diffusion_model_path");
    r.String("highNoiseDiffusionModelPath", "high_noise_diffusion_model_path");
    r.String("uncondDiffusionModelPath", "uncond_diffusion_model_path");
    r.String("audioEncoderPath", "audio_encoder_path");
    r.String("audioVaePath", "audio_vae_path");
    r.String("embeddingsConnectorsPath", "embeddings_connectors_path");
    r.String("vaeFormat", "vae_format");
    r.String("vaePath", "vae_path");
    r.String("taesdPath", "taesd_path");
    r.String("controlNetPath", "control_net_path");
    r.String("tensorTypeRules", "tensor_type_rules");
    r.Embeddings("embeddings", "embeddings");

    std::string pm;
    if (r.ReadString("photoMakerPath", pm) && !pm.empty()) r.Removed("photoMakerPath", "PhotoMaker");

    r.ThreadCount("nThreads", "n_threads");
    r.String("wtype", "wtype");
    r.String("rngType", "rng_type");
    r.String("samplerRngType", "sampler_rng_type");
    std::string prediction;
    if (r.ReadString("prediction", prediction) && !prediction.empty()) {
        if (prediction == "flux2_flow") {
            b.Fail(SD_STATUS_UNSUPPORTED,
                   "option 'prediction': 'flux2_flow' was removed upstream; use 'auto' (or omit it) "
                   "so the model selects its own flow prediction");
        } else {
            b.Label("prediction");
            b.SetString("prediction", prediction);
        }
    }
    r.String("loraApplyMode", "lora_apply_mode");
    r.Bool("enableMmap", "enable_mmap");

    // The deprecated keep*OnCpu / offloadParamsToCpu booleans map onto backend
    // assignment strings the way upstream's CLI aliases do. Compat entries
    // come first so explicit `backend` / `paramsBackend` assignments win.
    {
        std::string backend;
        if (GetBool(opts, "keepClipOnCpu", false)) backend += "te=cpu,";
        if (GetBool(opts, "keepVaeOnCpu", false)) backend += "vae=cpu,";
        if (GetBool(opts, "keepControlNetOnCpu", false)) backend += "controlnet=cpu,";
        std::string explicit_backend;
        if (r.ReadString("backend", explicit_backend)) backend += explicit_backend;
        while (!backend.empty() && backend.back() == ',') backend.pop_back();
        if (!backend.empty()) b.SetString("backend", backend);

        std::string params_backend;
        if (GetBool(opts, "offloadParamsToCpu", false)) params_backend += "*=cpu,";
        std::string explicit_params;
        if (r.ReadString("paramsBackend", explicit_params)) params_backend += explicit_params;
        while (!params_backend.empty() && params_backend.back() == ',') params_backend.pop_back();
        if (!params_backend.empty()) b.SetString("params_backend", params_backend);
    }

    r.String("splitMode", "split_mode");
    r.String("maxVram", "max_vram");
    r.String("maxRam", "max_ram");
    r.Bool("autoFit", "auto_fit");
    r.String("rpcServers", "rpc_servers");
    r.String("tokenizer", "tokenizer");
    r.Bool("eagerLoad", "eager_load");
    r.Bool("disablePrefetch", "disable_prefetch");
    r.Int("conditioningCacheSize", "conditioning_cache_size");

    r.String("attnType", "attn_type");
    r.Float("attnScale", "attn_scale");
    r.String("linearType", "linear_type");
    r.Float("linearScale", "linear_scale");
    r.String("flashAttnMode", "flash_attn_mode");
    r.String("convDirectMode", "conv_direct_mode");
    r.Bool("batchedCfg", "batched_cfg");
    r.Bool("disableSegmentedCompute", "disable_segmented_compute");
    r.Bool("flashAttn", "flash_attn");
    r.Bool("sageAttn", "sage_attn");
    r.Bool("diffusionFlashAttn", "diffusion_flash_attn");
    r.Bool("taePreviewOnly", "tae_preview_only");
    r.Bool("diffusionConvDirect", "diffusion_conv_direct");
    r.Bool("vaeConvDirect", "vae_conv_direct");
    r.Bool("forceSdxlVaeConvScale", "force_sdxl_vae_conv_scale");

    // The chroma_* / qwen_image_* booleans live in the model_args key=value
    // list. An explicit `modelArgs` string comes last so it wins.
    {
        std::string model_args;
        auto add = [&](const std::string& entry) {
            if (!model_args.empty()) model_args += ",";
            model_args += entry;
        };
        bool flag;
        double num;
        if (r.ReadBool("chromaUseDitMask", flag)) add(std::string("chroma_use_dit_mask=") + (flag ? "true" : "false"));
        if (r.ReadBool("chromaUseT5Mask", flag)) add(std::string("chroma_use_t5_mask=") + (flag ? "true" : "false"));
        if (r.ReadNumber("chromaT5MaskPad", num)) add("chroma_t5_mask_pad=" + std::to_string(static_cast<int>(num)));
        if (r.ReadBool("qwenImageZeroCondT", flag)) add(std::string("qwen_image_zero_cond_t=") + (flag ? "true" : "false"));
        std::string extra;
        if (r.ReadString("modelArgs", extra) && !extra.empty()) add(extra);
        if (!model_args.empty()) b.SetString("model_args", model_args);
    }

    // vaeDecodeOnly / freeParamsImmediately / circularX / circularY on the
    // context options are accepted and ignored, as before.
    return b;
}

Native::OptBuilder BuildImageOptions(const Napi::Object& opts) {
    Native::OptBuilder b(sd_img_gen_opt_create());
    Reader r(opts, "", b);

    CommonGeneration(r);
    r.Int("batchCount", "batch_count");
    r.Float("controlStrength", "control_strength");
    r.Image("maskImage", "mask_image");
    r.Image("controlImage", "control_image");
    r.String("controlType", "control_type");
    r.Int("qwenImageLayers", "qwen_image_layers");
    r.ImageList("refImages", "ref_images");
    Hires(r);

    // Reference-image overrides and PhotoMaker are DGL-only upstream. Default
    // values (autoResizeRefImage: true, increaseRefIndex: false, an empty
    // photoMaker object) stay accepted.
    std::string ref_args;
    if (r.ReadString("refImageArgs", ref_args) && !ref_args.empty())
        r.Removed("refImageArgs", "custom reference-image handling");
    bool flag;
    if (r.ReadBool("autoResizeRefImage", flag) && !flag)
        r.Removed("autoResizeRefImage", "custom reference-image handling");
    if (r.ReadBool("increaseRefIndex", flag) && flag)
        r.Removed("increaseRefIndex", "custom reference-image handling");
    Napi::Object pm;
    if (r.Child("photoMaker", pm)) {
        Napi::Value ids = pm.Get("idImages");
        Napi::Value embed = pm.Get("idEmbedPath");
        if ((ids.IsArray() && ids.As<Napi::Array>().Length() > 0) ||
            (embed.IsString() && !embed.As<Napi::String>().Utf8Value().empty()))
            r.Removed("photoMaker", "PhotoMaker");
    }
    return b;
}

Native::OptBuilder BuildVideoOptions(const Napi::Object& opts) {
    Native::OptBuilder b(sd_vid_gen_opt_create());
    Reader r(opts, "", b);

    CommonGeneration(r);
    r.Image("endImage", "end_image");
    r.FrameSequence("controlFrames", "control_frames");
    r.Int("videoFrames", "video_frames");
    r.Int("fps", "fps");
    r.Float("moeBoundary", "moe_boundary");
    r.Float("vaceStrength", "vace_strength");

    // Only the high-noise step count is still a plain option; independent
    // high-noise CFG / sampler / scheduler settings require DGL upstream.
    Napi::Object hn;
    if (r.Child("highNoiseSampleParams", hn)) {
        Reader h(hn, "highNoiseSampleParams", b);
        h.Int("sampleSteps", "high_noise_sample.steps");
        Napi::Array keys = hn.GetPropertyNames();
        for (uint32_t i = 0; i < keys.Length() && b.ok(); i++) {
            std::string key = keys.Get(i).As<Napi::String>().Utf8Value();
            if (key == "sampleSteps" || !h.Has(key.c_str())) continue;
            h.Removed(key.c_str(), "independent high-noise sampling settings (other than sampleSteps)");
        }
    }
    return b;
}

Native::OptBuilder BuildUpscalerOptions(const Napi::Object& opts) {
    Native::OptBuilder b(sd_upscaler_opt_create());
    Reader r(opts, "", b);
    std::string path;
    if (!r.ReadString("esrganPath", path) || path.empty()) {
        if (b.ok()) b.Fail(SD_STATUS_INVALID_ARGUMENT, "option 'esrganPath' is required");
        return b;
    }
    b.SetString("model_path", path);
    r.ThreadCount("nThreads", "n_threads");
    r.String("linearType", "linear_type");
    if (GetBool(opts, "offloadParamsToCpu", false)) b.SetString("params_backend", "*=cpu");
    r.Bool("direct", "conv_direct");
    // 0 previously meant "default"; upstream's default tile is now 128.
    r.Int("tileSize", "tile_size", true);
    return b;
}

}  // namespace ParamsConverter
