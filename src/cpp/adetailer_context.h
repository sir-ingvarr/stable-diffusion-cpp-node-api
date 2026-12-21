#pragma once

#include <napi.h>

// ADetailer was removed from stable-diffusion.cpp's C API (master-1278): it is
// now an explicit DGL workflow. The class keeps the export surface so callers
// get a clear, catchable error instead of a missing-symbol failure.
class AdetailerContext : public Napi::ObjectWrap<AdetailerContext> {
  public:
    static Napi::Object Init(Napi::Env env, Napi::Object exports);
    static Napi::Value Create(const Napi::CallbackInfo& info);

    AdetailerContext(const Napi::CallbackInfo& info);

  private:
    static Napi::FunctionReference constructor_;
};
