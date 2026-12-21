#pragma once

#include <napi.h>
#include <stable-diffusion.h>

#include <string>
#include <vector>

#include "native.h"

// Maps the JS option objects onto upstream's typed, string-keyed options.
//
// A native key is set only when the JS caller supplied the option, so every
// omitted option keeps the library default (which is often model-dependent).
// null / undefined count as omitted. Wrong JS types and options whose
// features upstream moved to DGL-only workflows fail the conversion with a
// descriptive error instead of being silently ignored.
namespace ParamsConverter {

// Plain JS getters with defaults, for the few non-option-object call sites.
inline bool GetBool(const Napi::Object& obj, const char* key, bool defaultVal) {
    Napi::Value val = obj.Get(key);
    return val.IsBoolean() ? val.As<Napi::Boolean>().Value() : defaultVal;
}

inline int32_t GetInt(const Napi::Object& obj, const char* key, int32_t defaultVal) {
    Napi::Value val = obj.Get(key);
    return val.IsNumber() ? val.As<Napi::Number>().Int32Value() : defaultVal;
}

inline double GetDouble(const Napi::Object& obj, const char* key, double defaultVal) {
    Napi::Value val = obj.Get(key);
    return val.IsNumber() ? val.As<Napi::Number>().DoubleValue() : defaultVal;
}

// Each Build* returns a builder holding either the populated option object or
// the first error (builder.ok() == false).
Native::OptBuilder BuildContextOptions(const Napi::Object& opts);
Native::OptBuilder BuildImageOptions(const Napi::Object& opts);
Native::OptBuilder BuildVideoOptions(const Napi::Object& opts);
Native::OptBuilder BuildUpscalerOptions(const Napi::Object& opts);

}  // namespace ParamsConverter
