#include "sd_context.h"

#include <string>

#include "abort_helper.h"
#include "internal/model_defaults.h"
#include "workers/create_context_worker.h"
#include "workers/generation_workers.h"

Napi::FunctionReference StableDiffusionContext::constructor_;

Napi::Object StableDiffusionContext::Init(Napi::Env env, Napi::Object exports) {
    Napi::Function func = DefineClass(env, "StableDiffusionContext", {
        InstanceMethod<&StableDiffusionContext::GenerateImage>("generateImage"),
        InstanceMethod<&StableDiffusionContext::GenerateVideo>("generateVideo"),
        InstanceMethod<&StableDiffusionContext::GetDefaultSampleMethod>("getDefaultSampleMethod"),
        InstanceMethod<&StableDiffusionContext::GetDefaultScheduler>("getDefaultScheduler"),
        InstanceMethod<&StableDiffusionContext::GetModelVersionName>("getModelVersionName"),
        InstanceMethod<&StableDiffusionContext::LoadControlNet>("loadControlNet"),
        InstanceMethod<&StableDiffusionContext::UnloadControlNet>("unloadControlNet"),
        InstanceMethod<&StableDiffusionContext::HasControlNet>("hasControlNet"),
        InstanceMethod<&StableDiffusionContext::Abort>("abort"),
        InstanceMethod<&StableDiffusionContext::Close>("close"),
        // Runtime-pointer overload: the template form (InstanceAccessor<&T::IsClosed>)
        // hits an MSVC C1001 internal compiler error (constexpr.cpp) on current
        // VS 17.x toolsets.
        InstanceAccessor("isClosed", &StableDiffusionContext::IsClosed, nullptr),
        StaticMethod<&StableDiffusionContext::Create>("create"),
    });

    constructor_ = Napi::Persistent(func);
    constructor_.SuppressDestruct();

    exports.Set("StableDiffusionContext", func);
    return exports;
}

StableDiffusionContext::StableDiffusionContext(const Napi::CallbackInfo& info)
    : Napi::ObjectWrap<StableDiffusionContext>(info) {
    // Internal construction from Wrap(): receives an External<SdCtxPtr>.
    if (info.Length() >= 1 && info[0].IsExternal()) {
        handle_ = *info[0].As<Napi::External<SdCtxPtr>>().Data();
        return;
    }
    Napi::TypeError::New(info.Env(), "Use StableDiffusionContext.create() instead of new")
        .ThrowAsJavaScriptException();
}

Napi::Object StableDiffusionContext::Wrap(Napi::Env env, SdCtxPtr handle) {
    // The constructor copies the shared_ptr synchronously, so pointing the
    // External at this local is safe.
    return constructor_.New({Napi::External<SdCtxPtr>::New(env, &handle)});
}

Napi::Value StableDiffusionContext::Create(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (info.Length() < 1 || !info[0].IsObject()) {
        Napi::TypeError::New(env, "Expected options object").ThrowAsJavaScriptException();
        return env.Undefined();
    }
    return (new CreateContextWorker(env, info[0].As<Napi::Object>()))->Start();
}

bool StableDiffusionContext::EnsureOpen(Napi::Env env) {
    if (handle_) return true;
    Napi::Error::New(env, "Context is closed").ThrowAsJavaScriptException();
    return false;
}

Napi::Value StableDiffusionContext::GenerateImage(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (!EnsureOpen(env)) return env.Undefined();
    if (info.Length() < 1 || !info[0].IsObject()) {
        Napi::TypeError::New(env, "Expected options object").ThrowAsJavaScriptException();
        return env.Undefined();
    }
    // Clear stale abort state on the JS thread before queueing: clearing on
    // the worker thread would race with abort() landing between Queue() and
    // Execute() and silently drop it.
    AbortHelper::clearAbort(handle_->abort);
    return (new GenerateImageWorker(env, handle_, info[0].As<Napi::Object>()))->Start();
}

Napi::Value StableDiffusionContext::GenerateVideo(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (!EnsureOpen(env)) return env.Undefined();
    if (info.Length() < 1 || !info[0].IsObject()) {
        Napi::TypeError::New(env, "Expected options object").ThrowAsJavaScriptException();
        return env.Undefined();
    }
    AbortHelper::clearAbort(handle_->abort);
    return (new GenerateVideoWorker(env, handle_, info[0].As<Napi::Object>()))->Start();
}

Napi::Value StableDiffusionContext::GetDefaultSampleMethod(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (!EnsureOpen(env)) return env.Undefined();
    std::string out, error;
    if (!ModelDefaults::SampleMethod(handle_->ctx, out, error)) {
        Napi::Error::New(env, "Failed to read the default sample method: " + error).ThrowAsJavaScriptException();
        return env.Undefined();
    }
    return Napi::String::New(env, out);
}

Napi::Value StableDiffusionContext::GetDefaultScheduler(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (!EnsureOpen(env)) return env.Undefined();
    std::string method;
    if (info.Length() >= 1 && info[0].IsString()) method = info[0].As<Napi::String>().Utf8Value();
    std::string out, error;
    if (!ModelDefaults::Scheduler(handle_->ctx, method, out, error)) {
        Napi::Error::New(env, "Failed to read the default scheduler: " + error).ThrowAsJavaScriptException();
        return env.Undefined();
    }
    return Napi::String::New(env, out);
}

Napi::Value StableDiffusionContext::GetModelVersionName(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (!EnsureOpen(env)) return env.Undefined();
    return Napi::String::New(env, sd_get_model_version_name(handle_->ctx));
}

Napi::Value StableDiffusionContext::LoadControlNet(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (!EnsureOpen(env)) return env.Undefined();
    if (info.Length() < 1 || !info[0].IsString() || info[0].As<Napi::String>().Utf8Value().empty()) {
        Napi::TypeError::New(env, "Expected ControlNet model path string").ThrowAsJavaScriptException();
        return env.Undefined();
    }
    return (new ControlNetWorker(env, handle_, info[0].As<Napi::String>().Utf8Value()))->Start();
}

Napi::Value StableDiffusionContext::UnloadControlNet(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (!EnsureOpen(env)) return env.Undefined();
    return (new ControlNetWorker(env, handle_, std::string()))->Start();
}

Napi::Value StableDiffusionContext::HasControlNet(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (!EnsureOpen(env)) return env.Undefined();
    return Napi::Boolean::New(env, handle_->has_control_net.load());
}

void StableDiffusionContext::Abort(const Napi::CallbackInfo& info) {
    if (!handle_) return;
    // Default: hard cancel. { mode: 'skip-pending' } finishes the current
    // batch image, skips the remaining latents, and the generate call
    // resolves with the completed images (partial success, no AbortError).
    sd_cancel_mode_t mode = SD_CANCEL_ALL;
    if (info.Length() >= 1 && info[0].IsObject()) {
        Napi::Value m = info[0].As<Napi::Object>().Get("mode");
        if (m.IsString() && m.As<Napi::String>().Utf8Value() == "skip-pending") mode = SD_CANCEL_NEW_LATENTS;
    }
    AbortHelper::requestAbort(handle_->abort, mode);
    // Thread-safe, and a no-op on an idle context. Reaches the engine during
    // model loading too, where no progress callback runs. An abort landing
    // before the engine starts executing is promoted by the progress
    // callback instead (see Progress::Dispatch).
    sd_cancel_generation(handle_->ctx, mode);
}

void StableDiffusionContext::Close(const Napi::CallbackInfo& info) {
    // Abort any in-flight work, then drop the wrapper's reference; the native
    // context is freed when the last reference (worker or wrapper) drops.
    if (handle_) {
        AbortHelper::requestAbort(handle_->abort);
        sd_cancel_generation(handle_->ctx, SD_CANCEL_ALL);
    }
    handle_.reset();
}

Napi::Value StableDiffusionContext::IsClosed(const Napi::CallbackInfo& info) {
    return Napi::Boolean::New(info.Env(), !handle_);
}
