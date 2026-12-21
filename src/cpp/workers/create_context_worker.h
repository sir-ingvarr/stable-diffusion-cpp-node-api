#pragma once

#include <napi.h>
#include <stable-diffusion.h>

#include <memory>
#include <string>

#include "../sd_context.h"
#include "helpers/native.h"
#include "helpers/params_converter.h"
#include "promise_worker.h"

// Creates a generation context and preloads its models.
//
// Upstream context creation is lazy: sd_ctx_create() succeeds even for a
// missing model, and loading errors surface on first use. Preloading here
// keeps the previous contract that create() rejects on a bad model or
// component path. Weight residency still follows `eagerLoad`: by default
// weights are read on first use, so the first generation pays the load;
// eagerLoad: true reads them during create() instead.
class CreateContextWorker : public PromiseWorker {
  public:
    CreateContextWorker(Napi::Env env, const Napi::Object& opts)
        : PromiseWorker(env), builder_(ParamsConverter::BuildContextOptions(opts)) {
        Napi::Value cn = opts.Get("controlNetPath");
        if (cn.IsString()) control_net_path_ = cn.As<Napi::String>().Utf8Value();
    }

    void Execute() override {
        if (!builder_.ok()) {
            Fail(builder_.failure());
            return;
        }
        sd_ctx_t* raw = nullptr;
        sd_status_t st = sd_ctx_create(builder_.get(), &raw);
        if (st != SD_STATUS_OK) {
            Fail(st, Native::Failure::Capture(st).Describe("Failed to create StableDiffusion context"));
            return;
        }
        auto handle = std::make_shared<SdHandle>(raw, builder_.release());
        handle->control_net_path = control_net_path_;
        handle->has_control_net = !control_net_path_.empty();

        st = Progress::EnsureRegistered(raw, handle->binding);
        if (st != SD_STATUS_OK) {
            Fail(st, Native::Failure::Capture(st).Describe("Failed to register progress callback"));
            return;  // handle drops here and frees the context
        }
        st = sd_ctx_preload_models(raw);
        if (st != SD_STATUS_OK) {
            Fail(st, Native::Failure::Capture(st).Describe(
                         "Failed to create StableDiffusion context (model loading failed)"));
            return;
        }
        handle_ = std::move(handle);
    }

    void OnOK() override {
        Napi::HandleScope scope(Env());
        deferred_.Resolve(StableDiffusionContext::Wrap(Env(), std::move(handle_)));
    }

  private:
    Native::OptBuilder builder_;
    std::string control_net_path_;
    SdCtxPtr handle_;
};

// Hot-swaps the context's ControlNet. Upstream removed the dedicated
// load/unload calls; the context now takes a whole replacement model
// configuration, so the retained creation options are re-applied with a
// different control_net_path. Component weights stay in the context's
// cache, so the base model is not reloaded. A failed load restores the
// previous configuration. Serialized by the JS queue (the context must be
// idle).
class ControlNetWorker : public PromiseWorker {
  public:
    // Empty path = unload.
    ControlNetWorker(Napi::Env env, SdCtxPtr handle, std::string path)
        : PromiseWorker(env), handle_(std::move(handle)), path_(std::move(path)) {}

    void Execute() override {
        SdHandle& h = *handle_;
        const std::string previous = h.control_net_path;

        Native::Failure f = Apply(h, path_);
        if (!f.failed() && !path_.empty()) {
            // Surface a bad path now instead of at the next generation.
            sd_status_t st = sd_ctx_preload_models(h.ctx);
            if (st != SD_STATUS_OK) f = Native::Failure::Capture(st);
        }
        if (f.failed()) {
            Apply(h, previous);  // best effort; the previous config was valid
            Fail(f.status, path_.empty() ? f.Describe("Failed to unload ControlNet")
                                         : f.Describe("Failed to load ControlNet: " + path_));
        }
    }

    void OnOK() override { deferred_.Resolve(Env().Undefined()); }

  private:
    static Native::Failure Apply(SdHandle& h, const std::string& path) {
        sd_status_t st = path.empty() ? sd_opt_unset(h.model_opts.get(), "control_net_path")
                                      : sd_opt_set_string(h.model_opts.get(), "control_net_path", path.c_str());
        if (st == SD_STATUS_OK) st = sd_ctx_set_model_options(h.ctx, h.model_opts.get());
        if (st != SD_STATUS_OK) return Native::Failure::Capture(st);
        h.control_net_path = path;
        h.has_control_net = !path.empty();
        return {};
    }

    SdCtxPtr handle_;
    std::string path_;
};
