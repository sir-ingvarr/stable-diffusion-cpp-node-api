#pragma once

#include <napi.h>
#include <stable-diffusion.h>

#include <string>

#include "helpers/native.h"

// AsyncWorker settled through a promise. Failures carry the native status,
// which OnError attaches to the rejected Error as `code`.
class PromiseWorker : public Napi::AsyncWorker {
  public:
    explicit PromiseWorker(Napi::Env env)
        : Napi::AsyncWorker(env), deferred_(Napi::Promise::Deferred::New(env)) {}

    // Queues the worker and returns its promise. The worker deletes itself.
    Napi::Promise Start() {
        Napi::Promise promise = deferred_.Promise();
        Queue();
        return promise;
    }

  protected:
    void Fail(sd_status_t status, const std::string& message) {
        status_ = status;
        SetError(message);
    }

    void Fail(const Native::Failure& failure) { Fail(failure.status, failure.message); }

    void OnError(const Napi::Error& e) override {
        deferred_.Reject(Native::MakeError(Env(), e.Message(), status_).Value());
    }

    Napi::Promise::Deferred deferred_;

  private:
    sd_status_t status_ = SD_STATUS_OK;
};
