#pragma once

#include <napi.h>
#include <stable-diffusion.h>

#include <cstring>
#include <utility>
#include <vector>

#include "../abort_helper.h"
#include "../sd_context.h"
#include "helpers/image_helpers.h"
#include "helpers/native.h"
#include "helpers/params_converter.h"
#include "promise_worker.h"

// Shared flow for one generation call on a context. Options are converted on
// the JS thread (tensors copy the JS buffers, so nothing borrowed crosses the
// thread boundary); results are copied out on the worker thread so the
// native result is freed before returning to JS.
class GenerationWorkerBase : public PromiseWorker {
  protected:
    GenerationWorkerBase(Napi::Env env, SdCtxPtr handle, Native::OptBuilder builder)
        : PromiseWorker(env), handle_(std::move(handle)), builder_(std::move(builder)) {}

    using GenerateFn = sd_status_t (*)(sd_ctx_t*, const sd_opt_t*, sd_result_t**);

    // Runs the generation; returns the result on success, null after Fail().
    Native::ResultPtr Run(GenerateFn generate, const char* what) {
        SdHandle& h = *handle_;
        AbortHelper::Scope abort_scope(h.abort);
        if (!builder_.ok()) {
            Fail(builder_.failure());
            return nullptr;
        }
        if (AbortHelper::isRequested(h.abort)) {
            Fail(SD_STATUS_CANCELLED, "Aborted");
            return nullptr;
        }
        sd_status_t st = Progress::EnsureRegistered(h.ctx, h.binding);
        if (st != SD_STATUS_OK) {
            Fail(st, Native::Failure::Capture(st).Describe("Failed to register progress callback"));
            return nullptr;
        }
        sd_result_t* raw = nullptr;
        st = generate(h.ctx, builder_.get(), &raw);
        const Native::Failure f = Native::Failure::Capture(st);
        Native::ResultPtr result(raw);
        if (st == SD_STATUS_OK) return result;
        // A hard abort surfaces as SD_STATUS_CANCELLED (or as a failure the
        // engine reported while unwinding); keep the "Aborted" contract.
        if (st == SD_STATUS_CANCELLED || AbortHelper::isRequested(h.abort))
            Fail(SD_STATUS_CANCELLED, "Aborted");
        else
            Fail(st, f.Describe(what));
        return nullptr;
    }

    // Copies every image of the result (batch images or video frames).
    bool CopyImages(const sd_result_t* result, std::vector<ImageHelpers::OwnedImage>& out) {
        const size_t n = sd_result_get_image_count(result);
        out.resize(n);
        for (size_t i = 0; i < n; i++) {
            if (!ImageHelpers::CopyImageTensor(sd_result_get_image(result, i), out[i])) {
                Fail(SD_STATUS_GENERATION_FAILED, "Unexpected image tensor layout in the native result");
                return false;
            }
        }
        return true;
    }

    SdCtxPtr handle_;
    Native::OptBuilder builder_;
};

class GenerateImageWorker : public GenerationWorkerBase {
  public:
    GenerateImageWorker(Napi::Env env, SdCtxPtr handle, const Napi::Object& opts)
        : GenerationWorkerBase(env, std::move(handle), ParamsConverter::BuildImageOptions(opts)) {}

    void Execute() override {
        Native::ResultPtr result = Run(sd_generate_image, "Image generation failed");
        // A batch soft-cancel (abort({ mode: 'skip-pending' })) succeeds with
        // fewer images than batchCount.
        if (result) CopyImages(result.get(), images_);
    }

    void OnOK() override {
        Napi::Env env = Env();
        Napi::HandleScope scope(env);
        Napi::Array arr = Napi::Array::New(env, images_.size());
        for (size_t i = 0; i < images_.size(); i++)
            arr.Set(static_cast<uint32_t>(i), ImageHelpers::ImageToJS(env, images_[i]));
        deferred_.Resolve(arr);
    }

  private:
    std::vector<ImageHelpers::OwnedImage> images_;
};

class GenerateVideoWorker : public GenerationWorkerBase {
  public:
    GenerateVideoWorker(Napi::Env env, SdCtxPtr handle, const Napi::Object& opts)
        : GenerationWorkerBase(env, std::move(handle), ParamsConverter::BuildVideoOptions(opts)) {}

    void Execute() override {
        Native::ResultPtr result = Run(sd_generate_video, "Video generation failed");
        if (!result) return;
        // Frames are read individually: sd_result_get_video() would assemble
        // a second contiguous copy of the whole clip.
        if (!CopyImages(result.get(), frames_)) return;
        fps_ = sd_result_get_fps(result.get());

        const sd_audio_t* audio = sd_result_get_audio(result.get());
        if (audio && audio->data) {
            const sd_tensor_t* t = audio->data;
            // F32 [channels, samples], channels interleaved.
            if (sd_tensor_type(t) == SD_TENSOR_F32 && sd_tensor_rank(t) == 2 && sd_tensor_dim(t, 0) > 0 &&
                sd_tensor_dim(t, 1) > 0) {
                const size_t n = static_cast<size_t>(sd_tensor_dim(t, 0)) * static_cast<size_t>(sd_tensor_dim(t, 1));
                if (sd_tensor_byte_size(t) == n * sizeof(float)) {
                    has_audio_ = true;
                    audio_channels_ = static_cast<int>(sd_tensor_dim(t, 0));
                    audio_rate_ = audio->sample_rate;
                    audio_samples_.resize(n);
                    std::memcpy(audio_samples_.data(), sd_tensor_data(t), n * sizeof(float));
                }
            }
        }
    }

    void OnOK() override {
        Napi::Env env = Env();
        Napi::HandleScope scope(env);
        Napi::Array arr = Napi::Array::New(env, frames_.size());
        for (size_t i = 0; i < frames_.size(); i++)
            arr.Set(static_cast<uint32_t>(i), ImageHelpers::ImageToJS(env, frames_[i]));

        // fps and the optional audio track ride on the frames array as
        // non-index properties, keeping the resolve shape backward compatible.
        arr.Set("fps", Napi::Number::New(env, fps_));
        if (has_audio_) {
            Napi::Object audio = Napi::Object::New(env);
            audio.Set("sampleRate", Napi::Number::New(env, audio_rate_));
            audio.Set("channels", Napi::Number::New(env, audio_channels_));
            auto buf = Napi::ArrayBuffer::New(env, audio_samples_.size() * sizeof(float));
            std::memcpy(buf.Data(), audio_samples_.data(), audio_samples_.size() * sizeof(float));
            audio.Set("data", Napi::Float32Array::New(env, audio_samples_.size(), buf, 0));
            arr.Set("audio", audio);
        }
        deferred_.Resolve(arr);
    }

  private:
    std::vector<ImageHelpers::OwnedImage> frames_;
    int fps_ = 0;
    bool has_audio_ = false;
    int audio_channels_ = 0;
    uint32_t audio_rate_ = 0;
    std::vector<float> audio_samples_;
};
