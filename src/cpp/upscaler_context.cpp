#include "upscaler_context.h"

#include "abort_helper.h"
#include "workers/upscale_worker.h"

Napi::FunctionReference UpscalerContext::constructor_;

Napi::Object UpscalerContext::Init(Napi::Env env, Napi::Object exports) {
    Napi::Function func = DefineClass(env, "UpscalerContext", {
        InstanceMethod<&UpscalerContext::Upscale>("upscale"),
        InstanceMethod<&UpscalerContext::GetUpscaleFactor>("getUpscaleFactor"),
        InstanceMethod<&UpscalerContext::Abort>("abort"),
        InstanceMethod<&UpscalerContext::Close>("close"),
        // Runtime-pointer overload: the template form (InstanceAccessor<&T::IsClosed>)
        // hits an MSVC C1001 internal compiler error (constexpr.cpp) on current
        // VS 17.x toolsets.
        InstanceAccessor("isClosed", &UpscalerContext::IsClosed, nullptr),
        StaticMethod<&UpscalerContext::Create>("create"),
    });

    constructor_ = Napi::Persistent(func);
    constructor_.SuppressDestruct();

    exports.Set("UpscalerContext", func);
    return exports;
}

UpscalerContext::UpscalerContext(const Napi::CallbackInfo& info)
    : Napi::ObjectWrap<UpscalerContext>(info) {
    if (info.Length() >= 1 && info[0].IsExternal()) {
        handle_ = *info[0].As<Napi::External<UpscalerCtxPtr>>().Data();
        return;
    }
    Napi::TypeError::New(info.Env(), "Use UpscalerContext.create() instead of new")
        .ThrowAsJavaScriptException();
}

Napi::Object UpscalerContext::Wrap(Napi::Env env, UpscalerCtxPtr handle) {
    // The constructor copies the shared_ptr synchronously.
    return constructor_.New({Napi::External<UpscalerCtxPtr>::New(env, &handle)});
}

Napi::Value UpscalerContext::Create(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (info.Length() < 1 || !info[0].IsObject()) {
        Napi::TypeError::New(env, "Expected options object").ThrowAsJavaScriptException();
        return env.Undefined();
    }
    return (new CreateUpscalerWorker(env, info[0].As<Napi::Object>()))->Start();
}

Napi::Value UpscalerContext::Upscale(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (!handle_) {
        Napi::Error::New(env, "Context is closed").ThrowAsJavaScriptException();
        return env.Undefined();
    }
    if (info.Length() < 1 || !info[0].IsObject()) {
        Napi::TypeError::New(env, "Expected image object").ThrowAsJavaScriptException();
        return env.Undefined();
    }
    // Second argument: optional repeat count (the JS wrapper drops the former
    // upscale factor, which upstream no longer takes).
    // Clear on the JS thread, not the worker thread, so an abort issued
    // between Queue() and Execute() is not lost.
    AbortHelper::clearAbort(handle_->abort);
    return (new UpscaleWorker(env, handle_, info[0], info.Length() >= 2 ? info[1] : env.Undefined()))->Start();
}

Napi::Value UpscalerContext::GetUpscaleFactor(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (!handle_) {
        Napi::Error::New(env, "Context is closed").ThrowAsJavaScriptException();
        return env.Undefined();
    }
    return Napi::Number::New(env, sd_upscaler_get_scale(handle_->upscaler));
}

void UpscalerContext::Abort(const Napi::CallbackInfo& info) {
    if (handle_) AbortHelper::requestAbort(handle_->abort);
}

void UpscalerContext::Close(const Napi::CallbackInfo& info) {
    if (handle_) AbortHelper::requestAbort(handle_->abort);
    handle_.reset();
}

Napi::Value UpscalerContext::IsClosed(const Napi::CallbackInfo& info) {
    return Napi::Boolean::New(info.Env(), !handle_);
}
