#pragma once

#include <napi.h>
#include <stable-diffusion.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "native.h"

namespace ImageHelpers {

// Decoded view of a JS image object { width, height, channel, data }.
struct ImageView {
    int64_t width = 0;
    int64_t height = 0;
    int64_t channel = 0;
    const uint8_t* data = nullptr;
    size_t bytes = 0;  // width * height * channel
};

// Validates a JS image object. On failure returns false with `error` set.
// The data must hold at least width*height*channel bytes: sd_tensor_create
// reads exactly that many from the pointer, so a short buffer would be an
// out-of-bounds read. Longer buffers are accepted (only the prefix is used),
// matching the previous wrapper behaviour.
inline bool ReadImage(const Napi::Value& value, const std::string& what, ImageView& out, std::string& error) {
    if (!value.IsObject()) {
        error = what + " must be an image object { width, height, channel, data }";
        return false;
    }
    Napi::Object obj = value.As<Napi::Object>();
    auto dim = [&](const char* key, int64_t& dst) {
        Napi::Value v = obj.Get(key);
        if (!v.IsNumber()) return false;
        double d = v.As<Napi::Number>().DoubleValue();
        if (!(d >= 1 && d <= (std::numeric_limits<int32_t>::max)()) || d != static_cast<double>(static_cast<int64_t>(d)))
            return false;
        dst = static_cast<int64_t>(d);
        return true;
    };
    if (!dim("width", out.width) || !dim("height", out.height) || !dim("channel", out.channel)) {
        error = what + ": width, height and channel must be positive integers";
        return false;
    }
    Napi::Value data = obj.Get("data");
    // Uint8ClampedArray covers canvas ImageData.data.
    const bool bytes_view = data.IsTypedArray() && (data.As<Napi::TypedArray>().TypedArrayType() == napi_uint8_array ||
                                                    data.As<Napi::TypedArray>().TypedArrayType() == napi_uint8_clamped_array);
    if (!bytes_view) {
        error = what + ": data must be a Buffer, Uint8Array or Uint8ClampedArray";
        return false;
    }
    Napi::TypedArray arr = data.As<Napi::TypedArray>();
    // Each factor is < 2^31, so width*height fits in 62 bits; check the final
    // multiply against SIZE_MAX explicitly.
    const uint64_t wh = static_cast<uint64_t>(out.width) * static_cast<uint64_t>(out.height);
    if (wh > (std::numeric_limits<uint64_t>::max)() / static_cast<uint64_t>(out.channel) ||
        wh * static_cast<uint64_t>(out.channel) > (std::numeric_limits<size_t>::max)()) {
        error = what + ": image dimensions overflow";
        return false;
    }
    out.bytes = static_cast<size_t>(wh * static_cast<uint64_t>(out.channel));
    if (arr.ByteLength() < out.bytes) {
        error = what + ": data has " + std::to_string(arr.ByteLength()) + " bytes, expected " +
                std::to_string(out.bytes) + " (width * height * channel)";
        return false;
    }
    out.data = static_cast<const uint8_t*>(arr.ArrayBuffer().Data()) + arr.ByteOffset();
    return true;
}

// Copies a validated image into a U8 [C, W, H] tensor (interleaved channels,
// row-major — the same byte layout as the JS buffer).
inline Native::TensorPtr MakeImageTensor(const ImageView& img) {
    const int64_t shape[3] = {img.channel, img.width, img.height};
    return Native::TensorPtr(sd_tensor_create(SD_TENSOR_U8, 3, shape, img.data, img.bytes));
}

// Reads and converts in one step; returns null with `error` set on failure.
inline Native::TensorPtr ToTensor(const Napi::Value& value, const std::string& what, std::string& error) {
    ImageView view;
    if (!ReadImage(value, what, view, error)) return nullptr;
    Native::TensorPtr t = MakeImageTensor(view);
    if (!t) error = what + ": " + Native::Failure::Capture(SD_STATUS_INVALID_ARGUMENT).Describe("tensor creation failed");
    return t;
}

// Copies a borrowed U8 [C, W, H] tensor into a standalone pixel buffer that
// outlives the native result.
struct OwnedImage {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t channel = 0;
    std::vector<uint8_t> data;
};

inline bool CopyImageTensor(const sd_tensor_t* t, OwnedImage& out) {
    if (!t || sd_tensor_type(t) != SD_TENSOR_U8 || sd_tensor_rank(t) != 3) return false;
    const int64_t c = sd_tensor_dim(t, 0), w = sd_tensor_dim(t, 1), h = sd_tensor_dim(t, 2);
    if (c <= 0 || w <= 0 || h <= 0) return false;
    const size_t bytes = sd_tensor_byte_size(t);
    if (bytes != static_cast<size_t>(c) * static_cast<size_t>(w) * static_cast<size_t>(h)) return false;
    const auto* src = static_cast<const uint8_t*>(sd_tensor_data(t));
    if (!src) return false;
    out.width = static_cast<uint32_t>(w);
    out.height = static_cast<uint32_t>(h);
    out.channel = static_cast<uint32_t>(c);
    out.data.assign(src, src + bytes);
    return true;
}

// JS image object { width, height, channel, data: Buffer }. The pixels are
// copied into V8-managed memory: Electron disallows external buffers.
inline Napi::Object ImageToJS(Napi::Env env, const OwnedImage& img) {
    Napi::Object obj = Napi::Object::New(env);
    obj.Set("width", Napi::Number::New(env, img.width));
    obj.Set("height", Napi::Number::New(env, img.height));
    obj.Set("channel", Napi::Number::New(env, img.channel));
    obj.Set("data", Napi::Buffer<uint8_t>::Copy(env, img.data.data(), img.data.size()));
    return obj;
}

}  // namespace ImageHelpers
