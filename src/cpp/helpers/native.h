#pragma once

#include <napi.h>
#include <stable-diffusion.h>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

// Ownership wrappers and status handling for the opaque upstream C API.
namespace Native {

struct OptDeleter {
    void operator()(sd_opt_t* p) const { sd_opt_free(p); }
};
struct TensorDeleter {
    void operator()(sd_tensor_t* p) const { sd_tensor_free(p); }
};
struct ResultDeleter {
    void operator()(sd_result_t* p) const { sd_result_free(p); }
};

using OptPtr = std::unique_ptr<sd_opt_t, OptDeleter>;
using TensorPtr = std::unique_ptr<sd_tensor_t, TensorDeleter>;
using ResultPtr = std::unique_ptr<sd_result_t, ResultDeleter>;

inline const char* StatusName(sd_status_t status) {
    switch (status) {
        case SD_STATUS_OK: return "SD_STATUS_OK";
        case SD_STATUS_INVALID_ARGUMENT: return "SD_STATUS_INVALID_ARGUMENT";
        case SD_STATUS_UNKNOWN_KEY: return "SD_STATUS_UNKNOWN_KEY";
        case SD_STATUS_TYPE_MISMATCH: return "SD_STATUS_TYPE_MISMATCH";
        case SD_STATUS_OUT_OF_RANGE: return "SD_STATUS_OUT_OF_RANGE";
        case SD_STATUS_UNSUPPORTED: return "SD_STATUS_UNSUPPORTED";
        case SD_STATUS_OUT_OF_MEMORY: return "SD_STATUS_OUT_OF_MEMORY";
        case SD_STATUS_LOAD_FAILED: return "SD_STATUS_LOAD_FAILED";
        case SD_STATUS_GENERATION_FAILED: return "SD_STATUS_GENERATION_FAILED";
        case SD_STATUS_BUSY: return "SD_STATUS_BUSY";
        case SD_STATUS_CANCELLED: return "SD_STATUS_CANCELLED";
    }
    return "SD_STATUS_UNKNOWN";
}

// sd_get_last_error() is thread-local and cleared by the next successful API
// call, so it must be read on the failing thread immediately after the call.
inline std::string LastError() {
    const char* e = sd_get_last_error();
    return e ? std::string(e) : std::string();
}

// A failed native call: status plus the diagnostic captured right after it.
struct Failure {
    sd_status_t status = SD_STATUS_OK;
    std::string message;

    bool failed() const { return status != SD_STATUS_OK; }

    static Failure Capture(sd_status_t status) { return Failure{status, LastError()}; }

    // "<prefix>: <diagnostic>" (or just the prefix without a diagnostic).
    std::string Describe(const std::string& prefix) const {
        return message.empty() ? prefix : prefix + ": " + message;
    }
};

// Builds a JS Error with a `code` property carrying the status name, so
// callers can branch on the failure class without parsing messages.
inline Napi::Error MakeError(Napi::Env env, const std::string& message, sd_status_t status) {
    Napi::Error err = Napi::Error::New(env, message);
    if (status != SD_STATUS_OK) err.Set("code", Napi::String::New(env, StatusName(status)));
    return err;
}

// Wraps an option object and records the first failing setter. Setters after
// a failure are skipped, so a conversion reports one precise error: the
// native key, the status and upstream's diagnostic.
class OptBuilder {
  public:
    explicit OptBuilder(sd_opt_t* opt) : opt_(opt) {
        if (!opt_) Fail(SD_STATUS_OUT_OF_MEMORY, "failed to allocate native options");
    }

    sd_opt_t* get() const { return opt_.get(); }
    OptPtr release() { return std::move(opt_); }

    bool ok() const { return !failure_.failed(); }
    const Failure& failure() const { return failure_; }

    // Records a wrapper-side validation error (no native call involved).
    void Fail(sd_status_t status, std::string message) {
        if (failure_.failed()) return;
        failure_ = Failure{status, std::move(message)};
    }

    // Names the JS option behind the next setter call, for error messages.
    void Label(std::string js_name) { label_ = std::move(js_name); }

    void SetString(const char* key, const std::string& value) {
        Check(key, ok() ? sd_opt_set_string(get(), key, value.c_str()) : SD_STATUS_OK);
    }
    void SetInt(const char* key, int64_t value) {
        Check(key, ok() ? sd_opt_set_int(get(), key, value) : SD_STATUS_OK);
    }
    void SetFloat(const char* key, double value) {
        Check(key, ok() ? sd_opt_set_float(get(), key, value) : SD_STATUS_OK);
    }
    void SetBool(const char* key, bool value) {
        Check(key, ok() ? sd_opt_set_bool(get(), key, value) : SD_STATUS_OK);
    }
    void SetFloats(const char* key, const std::vector<float>& values) {
        Check(key, ok() ? sd_opt_set_floats(get(), key, values.data(), values.size()) : SD_STATUS_OK);
    }
    void SetTensor(const char* key, const sd_tensor_t* tensor) {
        Check(key, ok() ? sd_opt_set_tensor(get(), key, tensor) : SD_STATUS_OK);
    }
    void SetTensors(const char* key, const std::vector<const sd_tensor_t*>& tensors) {
        Check(key, ok() ? sd_opt_set_tensors(get(), key, tensors.data(), tensors.size()) : SD_STATUS_OK);
    }
    void SetLoras(const char* key, const std::vector<sd_lora_t>& loras) {
        Check(key, ok() ? sd_opt_set_loras(get(), key, loras.data(), loras.size()) : SD_STATUS_OK);
    }
    void SetEmbeddings(const char* key, const std::vector<sd_embedding_t>& embeddings) {
        Check(key, ok() ? sd_opt_set_embeddings(get(), key, embeddings.data(), embeddings.size())
                        : SD_STATUS_OK);
    }
    void Unset(const char* key) { Check(key, ok() ? sd_opt_unset(get(), key) : SD_STATUS_OK); }

  private:
    void Check(const char* key, sd_status_t status) {
        std::string label = std::move(label_);
        label_.clear();
        if (status == SD_STATUS_OK || failure_.failed()) return;
        std::string diag = LastError();
        std::string message = label.empty()
                                  ? std::string("invalid option '") + key + "' (" + StatusName(status) + ")"
                                  : "invalid option '" + label + "' (" + key + ", " + StatusName(status) + ")";
        if (!diag.empty()) message += ": " + diag;
        failure_ = Failure{status, std::move(message)};
    }

    OptPtr opt_;
    Failure failure_;
    std::string label_;
};

}  // namespace Native
