#pragma once

#include <stable-diffusion.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>

#include "image_helpers.h"
#include "native.h"

// Canny edge preprocessing through the DGL `image::canny` builtin, the public
// replacement for the removed preprocess_canny() C function.
namespace Canny {

struct Params {
    double high_threshold = 1.0;
    double low_threshold = 0.1;
    double weak = 0.2;
    double strong = 1.0;
    bool inverse = false;
};

// A DGL number literal, independent of the process locale.
inline std::string Number(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.9g", v);
    std::string s(buf);
    for (char& c : s)
        if (c == ',') c = '.';
    if (s.find_first_of(".eE") == std::string::npos) s += ".0";
    return s;
}

// Runs canny on `img` and writes the RGB result into `out` (same size).
// Returns false with `error` set; the builtin requires RGB input, thresholds
// in [0, 1] and low <= high.
inline bool Run(const ImageHelpers::ImageView& img, const Params& p, uint8_t* out, std::string& error) {
    for (double v : {p.high_threshold, p.low_threshold, p.weak, p.strong}) {
        if (!(v >= 0.0 && v <= 1.0)) {
            error = "thresholds and weak/strong values must be in [0, 1]";
            return false;
        }
    }
    if (p.low_threshold > p.high_threshold) {
        error = "lowThreshold must not exceed highThreshold";
        return false;
    }
    if (img.channel != 3) {
        error = "canny requires an RGB (3-channel) image";
        return false;
    }

    const std::string source = "fn main(image) {\n    return image::canny(image, high_threshold = " +
                               Number(p.high_threshold) + ", low_threshold = " + Number(p.low_threshold) +
                               ", weak = " + Number(p.weak) + ", strong = " + Number(p.strong) +
                               ", invert = " + (p.inverse ? "true" : "false") + ")\n}\n";

    Native::TensorPtr input = ImageHelpers::MakeImageTensor(img);
    if (!input) {
        error = Native::Failure::Capture(SD_STATUS_INVALID_ARGUMENT).Describe("tensor creation failed");
        return false;
    }

    // One process-wide DGL context (models are never loaded by this script);
    // a context runs one script at a time.
    static std::mutex mu;
    static sd_dgl_ctx_t* ctx = nullptr;
    std::lock_guard<std::mutex> lock(mu);
    if (!ctx && !(ctx = sd_dgl_ctx_create())) {
        error = "failed to create a DGL context";
        return false;
    }

    sd_dgl_input_t in = {};
    in.name = "image";
    in.kind = SD_DGL_INPUT_TENSOR;
    in.value.tensor = input.get();
    sd_dgl_result_t* result = nullptr;
    sd_status_t st = sd_dgl_run(ctx, source.c_str(), &in, 1, &result);
    if (st != SD_STATUS_OK) {
        error = Native::Failure::Capture(st).Describe("canny failed");
        sd_dgl_result_free(result);
        return false;
    }
    const sd_tensor_t* t = sd_dgl_value_tensor(sd_dgl_result_root(result));
    bool ok = t && sd_tensor_type(t) == SD_TENSOR_U8 && sd_tensor_byte_size(t) == img.bytes;
    if (ok)
        std::memcpy(out, sd_tensor_data(t), img.bytes);
    else
        error = "canny returned an unexpected tensor";
    sd_dgl_result_free(result);
    return ok;
}

}  // namespace Canny
