#pragma once

#include <napi.h>
#include <stable-diffusion.h>

#include <atomic>
#include <memory>
#include <string>

#include "abort_helper.h"
#include "callbacks/progress.h"
#include "helpers/native.h"

// Everything tied to one native generation context. Shared between the JS
// wrapper and in-flight workers so close() / GC cannot free the native
// context while a worker thread still uses it; the context is freed when the
// last reference drops.
struct SdHandle {
    sd_ctx_t* ctx = nullptr;
    // The model configuration the context was created with. Kept so
    // loadControlNet / unloadControlNet can re-apply it with a different
    // control_net_path (upstream replaced the hot-swap calls with whole-config
    // replacement). Only touched by serialized workers.
    Native::OptPtr model_opts;
    std::string control_net_path;  // "" = none; mirrors model_opts
    std::atomic<bool> has_control_net{false};
    AbortHelper::AbortState abort;
    // Progress callback userdata; registered on ctx, so it must outlive it.
    Progress::Binding binding;

    SdHandle(sd_ctx_t* c, Native::OptPtr opts) : ctx(c), model_opts(std::move(opts)) {
        binding.abort = &abort;
        binding.sd_ctx = ctx;
    }
    ~SdHandle() {
        if (ctx) sd_ctx_free(ctx);
    }
    SdHandle(const SdHandle&) = delete;
    SdHandle& operator=(const SdHandle&) = delete;
};

using SdCtxPtr = std::shared_ptr<SdHandle>;

class StableDiffusionContext : public Napi::ObjectWrap<StableDiffusionContext> {
  public:
    static Napi::Object Init(Napi::Env env, Napi::Object exports);
    static Napi::Value Create(const Napi::CallbackInfo& info);

    StableDiffusionContext(const Napi::CallbackInfo& info);

    // Takes ownership of a handle produced by CreateContextWorker.
    static Napi::Object Wrap(Napi::Env env, SdCtxPtr handle);

  private:
    static Napi::FunctionReference constructor_;

    Napi::Value GenerateImage(const Napi::CallbackInfo& info);
    Napi::Value GenerateVideo(const Napi::CallbackInfo& info);
    Napi::Value GetDefaultSampleMethod(const Napi::CallbackInfo& info);
    Napi::Value GetDefaultScheduler(const Napi::CallbackInfo& info);
    Napi::Value GetModelVersionName(const Napi::CallbackInfo& info);
    Napi::Value LoadControlNet(const Napi::CallbackInfo& info);
    Napi::Value UnloadControlNet(const Napi::CallbackInfo& info);
    Napi::Value HasControlNet(const Napi::CallbackInfo& info);
    void Abort(const Napi::CallbackInfo& info);
    void Close(const Napi::CallbackInfo& info);
    Napi::Value IsClosed(const Napi::CallbackInfo& info);

    bool EnsureOpen(Napi::Env env);

    SdCtxPtr handle_;
};
