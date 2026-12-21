#pragma once

#include <napi.h>
#include <stable-diffusion.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "../abort_helper.h"
#include "../helpers/image_helpers.h"

// Progress and preview delivery.
//
// The JS API sets one process-wide progress callback and one preview
// callback; upstream registers callbacks per native context, only while the
// context is idle, and fixes the preview options at registration time. Each
// native context therefore owns a Binding (the C callback's userdata) and is
// re-registered right before an operation whenever the global preview
// settings changed since its last registration.
//
// The C callback runs synchronously on the inference thread and must not
// throw into upstream code, with one deliberate exception: see Dispatch().
namespace Progress {

struct Binding {
    AbortHelper::AbortState* abort = nullptr;
    // Generation contexts: target for promoting an abort to native cancel.
    sd_ctx_t* sd_ctx = nullptr;
    // Upscalers have no native cancel entry point; abort by throwing.
    bool upscaler = false;
    // Global settings version this binding was registered with (0 = never).
    uint64_t registered_version = 0;
};

struct PreviewSettings {
    std::string mode = "proj";
    int interval = 1;
    bool denoised = true;
    bool noisy = false;
};

struct Sinks {
    std::mutex mu;
    Napi::ThreadSafeFunction progress;
    Napi::ThreadSafeFunction preview;
    PreviewSettings settings;
    std::atomic<uint64_t> version{1};
};

inline Sinks& sinks() {
    static Sinks s;
    return s;
}

struct ProgressData {
    int64_t step;
    int64_t steps;
    float time;
    std::string stage;
    std::string detail;
    std::string unit;
};

struct PreviewData {
    int64_t step;
    int64_t total_steps;
    int sample_pass;
    bool is_noisy;
    std::vector<ImageHelpers::OwnedImage> frames;
};

inline void DeliverPreview(Napi::ThreadSafeFunction& tsfn, const sd_generation_progress_t* p,
                           const sd_sampling_progress_t* s, const sd_progress_frames_t& set, bool noisy) {
    if (set.frame_count <= 0 || !set.frames) return;
    // Frames are borrowed until the callback returns: copy them now.
    auto* pd = new PreviewData{p->completed, p->total, s->sample_pass, noisy, {}};
    pd->frames.resize(static_cast<size_t>(set.frame_count));
    for (int i = 0; i < set.frame_count; i++) ImageHelpers::CopyImageTensor(set.frames[i], pd->frames[i]);

    napi_status st = tsfn.NonBlockingCall(pd, [](Napi::Env env, Napi::Function fn, PreviewData* data) {
        Napi::Object obj = Napi::Object::New(env);
        obj.Set("step", Napi::Number::New(env, static_cast<double>(data->step)));
        obj.Set("isNoisy", Napi::Boolean::New(env, data->is_noisy));
        obj.Set("samplePass", Napi::Number::New(env, data->sample_pass));
        obj.Set("totalSteps", Napi::Number::New(env, static_cast<double>(data->total_steps)));
        Napi::Array frames = Napi::Array::New(env, data->frames.size());
        for (size_t i = 0; i < data->frames.size(); i++)
            frames.Set(static_cast<uint32_t>(i), ImageHelpers::ImageToJS(env, data->frames[i]));
        obj.Set("frames", frames);
        delete data;
        fn.Call({obj});
    });
    if (st != napi_ok) delete pd;
}

inline void Dispatch(const sd_generation_progress_t* p, void* userdata) {
    auto* b = static_cast<Binding*>(userdata);
    const bool loading = p->stage && std::strcmp(p->stage, "loading") == 0;

    if (b && b->abort && AbortHelper::isRequested(*b->abort)) {
        // "loading" events can come from the loader's monitor while its worker
        // threads run; never cancel-promote or throw from there. The JS-side
        // abort() already called sd_cancel_generation directly, which covers
        // loading; this promotion covers an abort that landed before the
        // engine started executing (an idle cancel is not queued).
        if (!loading) {
            if (b->sd_ctx) {
                sd_cancel_generation(b->sd_ctx, AbortHelper::requestedMode(*b->abort));
            } else if (b->upscaler) {
                // Caught by upstream's API boundary (sd::api::call), which unwinds
                // the run exactly like its own cancellation checks around each
                // event; the worker maps the failure to "Aborted".
                throw AbortHelper::AbortException();
            }
        }
    }

    Sinks& s = sinks();
    std::lock_guard<std::mutex> lock(s.mu);

    if (s.progress && p->total > 0) {
        float time = 0.f;
        if (p->stage_data && p->stage) {
            if (std::strcmp(p->stage, "sampling") == 0)
                time = static_cast<const sd_sampling_progress_t*>(p->stage_data)->step_seconds;
            else if (loading)
                time = static_cast<const sd_loading_progress_t*>(p->stage_data)->elapsed_seconds;
        }
        auto* pd = new ProgressData{p->completed, p->total, time,
                                    p->stage ? p->stage : "", p->detail ? p->detail : "", p->unit ? p->unit : ""};
        napi_status st = s.progress.NonBlockingCall(pd, [](Napi::Env env, Napi::Function fn, ProgressData* data) {
            Napi::Object obj = Napi::Object::New(env);
            obj.Set("step", Napi::Number::New(env, static_cast<double>(data->step)));
            obj.Set("steps", Napi::Number::New(env, static_cast<double>(data->steps)));
            obj.Set("time", Napi::Number::New(env, data->time));
            obj.Set("stage", Napi::String::New(env, data->stage));
            if (!data->detail.empty()) obj.Set("detail", Napi::String::New(env, data->detail));
            if (!data->unit.empty()) obj.Set("unit", Napi::String::New(env, data->unit));
            delete data;
            fn.Call({obj});
        });
        if (st != napi_ok) delete pd;
    }

    if (s.preview && p->stage && p->stage_data && std::strcmp(p->stage, "sampling") == 0) {
        const auto* sampling = static_cast<const sd_sampling_progress_t*>(p->stage_data);
        DeliverPreview(s.preview, p, sampling, sampling->denoised, false);
        DeliverPreview(s.preview, p, sampling, sampling->noisy, true);
    }
}

inline void CCallback(const sd_generation_progress_t* p, void* userdata) {
    if (p) Dispatch(p, userdata);
}

// Snapshot of the registration options for the current global settings.
inline uint64_t CurrentOptions(sd_progress_options_t& opts, std::string& mode_storage) {
    Sinks& s = sinks();
    std::lock_guard<std::mutex> lock(s.mu);
    opts = {};
    opts.console_progress = false;  // our callback replaces the console bars, as before
    if (s.preview) {
        mode_storage = s.settings.mode;
        opts.preview.mode = mode_storage.c_str();
        opts.preview.interval = s.settings.interval;
        opts.preview.denoised = s.settings.denoised;
        opts.preview.noisy = s.settings.noisy;
    }  // else mode stays NULL: previews disabled
    return s.version.load();
}

// (Re)registers the callback on an idle generation context if the global
// settings changed since its last registration.
inline sd_status_t EnsureRegistered(sd_ctx_t* ctx, Binding& b) {
    sd_progress_options_t opts;
    std::string mode;
    const uint64_t version = CurrentOptions(opts, mode);
    if (b.registered_version == version) return SD_STATUS_OK;
    sd_status_t st = sd_ctx_set_progress_callback(ctx, CCallback, &b, &opts);
    if (st == SD_STATUS_OK) b.registered_version = version;
    return st;
}

// Upscalers never produce previews; register once with previews disabled.
inline sd_status_t RegisterUpscaler(sd_upscaler_t* up, Binding& b) {
    sd_progress_options_t opts = {};
    opts.console_progress = false;
    return sd_upscaler_set_progress_callback(up, CCallback, &b, &opts);
}

inline Napi::Value SetProgress(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    const bool clear = info.Length() < 1 || info[0].IsNull() || info[0].IsUndefined();
    if (!clear && !info[0].IsFunction()) {
        Napi::TypeError::New(env, "Expected function or null").ThrowAsJavaScriptException();
        return env.Undefined();
    }
    Napi::ThreadSafeFunction next;
    if (!clear) {
        next = Napi::ThreadSafeFunction::New(env, info[0].As<Napi::Function>(), "sd_progress_callback", 0, 1);
        // A registered callback must not keep the process alive on its own;
        // in-flight operations hold the event loop through their workers.
        next.Unref(env);
    }

    Sinks& s = sinks();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.progress) s.progress.Release();
    s.progress = next;
    return env.Undefined();
}

inline Napi::Value SetPreview(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    const bool clear = info.Length() < 1 || info[0].IsNull() || info[0].IsUndefined();
    if (!clear && !info[0].IsFunction()) {
        Napi::TypeError::New(env, "Expected function or null as first argument").ThrowAsJavaScriptException();
        return env.Undefined();
    }

    PreviewSettings settings;
    if (!clear && info.Length() >= 2 && info[1].IsObject()) {
        Napi::Object o = info[1].As<Napi::Object>();
        if (o.Get("mode").IsString()) settings.mode = o.Get("mode").As<Napi::String>().Utf8Value();
        if (o.Get("interval").IsNumber()) settings.interval = o.Get("interval").As<Napi::Number>().Int32Value();
        if (o.Get("denoised").IsBoolean()) settings.denoised = o.Get("denoised").As<Napi::Boolean>().Value();
        if (o.Get("noisy").IsBoolean()) settings.noisy = o.Get("noisy").As<Napi::Boolean>().Value();
    }
    if (settings.mode != "none" && settings.mode != "proj" && settings.mode != "tae" && settings.mode != "vae") {
        Napi::TypeError::New(env, "Preview mode must be one of 'none', 'proj', 'tae', 'vae'")
            .ThrowAsJavaScriptException();
        return env.Undefined();
    }

    Napi::ThreadSafeFunction next;
    if (!clear) {
        next = Napi::ThreadSafeFunction::New(env, info[0].As<Napi::Function>(), "sd_preview_callback", 0, 1);
        next.Unref(env);
    }

    Sinks& s = sinks();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.preview) s.preview.Release();
    s.preview = next;
    s.settings = settings;
    s.version.fetch_add(1);
    return env.Undefined();
}

}  // namespace Progress
