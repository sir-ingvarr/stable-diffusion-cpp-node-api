#pragma once

#include <napi.h>
#include <stable-diffusion.h>

#include <memory>
#include <string>
#include <utility>

#include "../abort_helper.h"
#include "../upscaler_context.h"
#include "helpers/image_helpers.h"
#include "helpers/native.h"
#include "helpers/params_converter.h"
#include "promise_worker.h"

class CreateUpscalerWorker : public PromiseWorker {
  public:
    CreateUpscalerWorker(Napi::Env env, const Napi::Object& opts)
        : PromiseWorker(env), builder_(ParamsConverter::BuildUpscalerOptions(opts)) {}

    void Execute() override {
        if (!builder_.ok()) {
            Fail(builder_.failure());
            return;
        }
        sd_upscaler_t* raw = nullptr;
        sd_status_t st = sd_upscaler_create(builder_.get(), &raw);
        if (st != SD_STATUS_OK) {
            Fail(st, Native::Failure::Capture(st).Describe("Failed to create upscaler context"));
            return;
        }
        auto handle = std::make_shared<UpscalerHandle>(raw);
        st = Progress::RegisterUpscaler(raw, handle->binding);
        if (st != SD_STATUS_OK) {
            Fail(st, Native::Failure::Capture(st).Describe("Failed to register progress callback"));
            return;
        }
        handle_ = std::move(handle);
    }

    void OnOK() override {
        Napi::HandleScope scope(Env());
        deferred_.Resolve(UpscalerContext::Wrap(Env(), std::move(handle_)));
    }

  private:
    Native::OptBuilder builder_;
    UpscalerCtxPtr handle_;
};

// The upscale factor argument of the previous API was unused upstream and
// has been removed: the output scale is always the model's native scale.
class UpscaleWorker : public PromiseWorker {
  public:
    // `repeats` (optional) runs the model that many times in a row.
    UpscaleWorker(Napi::Env env, UpscalerCtxPtr handle, const Napi::Value& image, const Napi::Value& repeats)
        : PromiseWorker(env), handle_(std::move(handle)), builder_(sd_upscale_opt_create()) {
        std::string error;
        Native::TensorPtr t = ImageHelpers::ToTensor(image, "image", error);
        if (!t) {
            builder_.Fail(SD_STATUS_INVALID_ARGUMENT, error);
            return;
        }
        builder_.SetTensor("image", t.get());
        if (repeats.IsUndefined() || repeats.IsNull()) return;
        const double d = repeats.IsNumber() ? repeats.As<Napi::Number>().DoubleValue() : 0.0;
        if (!repeats.IsNumber() || d != d) {
            builder_.Fail(SD_STATUS_TYPE_MISMATCH, "option 'repeats' must be a number");
            return;
        }
        builder_.Label("repeats");
        builder_.SetInt("repeats", static_cast<int64_t>(d));
    }

    void Execute() override {
        UpscalerHandle& h = *handle_;
        AbortHelper::Scope abort_scope(h.abort);
        if (!builder_.ok()) {
            Fail(builder_.failure());
            return;
        }
        if (AbortHelper::isRequested(h.abort)) {
            Fail(SD_STATUS_CANCELLED, "Aborted");
            return;
        }
        sd_result_t* raw = nullptr;
        sd_status_t st = sd_upscale(h.upscaler, builder_.get(), &raw);
        const Native::Failure f = Native::Failure::Capture(st);
        Native::ResultPtr result(raw);
        if (st != SD_STATUS_OK) {
            if (AbortHelper::isRequested(h.abort))
                Fail(SD_STATUS_CANCELLED, "Aborted");
            else
                Fail(st, f.Describe("Upscaling failed"));
            return;
        }
        if (sd_result_get_image_count(result.get()) < 1 ||
            !ImageHelpers::CopyImageTensor(sd_result_get_image(result.get(), 0), image_)) {
            Fail(SD_STATUS_GENERATION_FAILED, "Upscaling failed: unexpected result layout");
        }
    }

    void OnOK() override {
        Napi::HandleScope scope(Env());
        deferred_.Resolve(ImageHelpers::ImageToJS(Env(), image_));
    }

  private:
    UpscalerCtxPtr handle_;
    Native::OptBuilder builder_;
    ImageHelpers::OwnedImage image_;
};
