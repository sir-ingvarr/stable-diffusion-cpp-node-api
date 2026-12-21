#include "adetailer_context.h"

#include <stable-diffusion.h>

#include "helpers/native.h"

Napi::FunctionReference AdetailerContext::constructor_;

static const char* kUnsupported =
    "ADetailer is not supported in this version: stable-diffusion.cpp master-1278 removed the "
    "ADetailer C API in favour of explicit DGL workflows";

Napi::Object AdetailerContext::Init(Napi::Env env, Napi::Object exports) {
    Napi::Function func = DefineClass(env, "AdetailerContext", {
        StaticMethod<&AdetailerContext::Create>("create"),
    });
    constructor_ = Napi::Persistent(func);
    constructor_.SuppressDestruct();
    exports.Set("AdetailerContext", func);
    return exports;
}

AdetailerContext::AdetailerContext(const Napi::CallbackInfo& info)
    : Napi::ObjectWrap<AdetailerContext>(info) {
    Napi::Error::New(info.Env(), kUnsupported).ThrowAsJavaScriptException();
}

Napi::Value AdetailerContext::Create(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    auto deferred = Napi::Promise::Deferred::New(env);
    deferred.Reject(Native::MakeError(env, kUnsupported, SD_STATUS_UNSUPPORTED).Value());
    return deferred.Promise();
}
