#pragma once

#include <napi.h>
#include <stable-diffusion.h>

#include <memory>

#include "abort_helper.h"
#include "callbacks/progress.h"

// One native upscaler plus its cancellation state and progress binding,
// shared with in-flight workers (see SdHandle).
struct UpscalerHandle {
    sd_upscaler_t* upscaler = nullptr;
    AbortHelper::AbortState abort;
    Progress::Binding binding;

    explicit UpscalerHandle(sd_upscaler_t* u) : upscaler(u) {
        binding.abort = &abort;
        binding.upscaler = true;
    }
    ~UpscalerHandle() {
        if (upscaler) sd_upscaler_free(upscaler);
    }
    UpscalerHandle(const UpscalerHandle&) = delete;
    UpscalerHandle& operator=(const UpscalerHandle&) = delete;
};

using UpscalerCtxPtr = std::shared_ptr<UpscalerHandle>;

class UpscalerContext : public Napi::ObjectWrap<UpscalerContext> {
  public:
    static Napi::Object Init(Napi::Env env, Napi::Object exports);
    static Napi::Value Create(const Napi::CallbackInfo& info);
    static Napi::Object Wrap(Napi::Env env, UpscalerCtxPtr handle);

    UpscalerContext(const Napi::CallbackInfo& info);

  private:
    static Napi::FunctionReference constructor_;

    Napi::Value Upscale(const Napi::CallbackInfo& info);
    Napi::Value GetUpscaleFactor(const Napi::CallbackInfo& info);
    void Abort(const Napi::CallbackInfo& info);
    void Close(const Napi::CallbackInfo& info);
    Napi::Value IsClosed(const Napi::CallbackInfo& info);

    UpscalerCtxPtr handle_;
};
