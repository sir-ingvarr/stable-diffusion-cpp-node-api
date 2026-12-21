#include "model_defaults.h"

#include <mutex>

#include "api/api.h"
#include "api/generation.h"
#include "core/option_types.h"
#include "model_definition.h"

namespace ModelDefaults {

namespace {

struct Resolved {
    const ModelDefinition* definition = nullptr;
    prediction_t configured_prediction = PREDICTION_COUNT;
    prediction_t default_prediction = PREDICTION_COUNT;
};

// Same lookup as upstream's context_definition() in src/api/api.cpp.
bool Resolve(sd_ctx_t* ctx, Resolved& out, std::string& error) {
    sd_status_t status = sd::api::call(
        [&] {
            if (!ctx || !ctx->engine)
                return sd::api::error(SD_STATUS_INVALID_ARGUMENT, nullptr, "context is required");
            auto& engine = *ctx->engine;
            std::lock_guard<std::recursive_mutex> lock(engine.mutex);
            out.definition = engine.model.family != VERSION_COUNT ? find_model_definition(engine.model.family)
                                                                  : &engine.model.definition(engine);
            out.configured_prediction = engine.model.config.context.prediction;
            out.default_prediction = engine.model.default_prediction;
            return out.definition ? SD_STATUS_OK
                                  : sd::api::error(SD_STATUS_UNSUPPORTED, nullptr, "unknown model family");
        },
        SD_STATUS_LOAD_FAILED);
    if (status != SD_STATUS_OK) {
        const char* e = sd_get_last_error();
        error = e && *e ? e : "failed to identify the model";
        return false;
    }
    return true;
}

}  // namespace

bool SampleMethod(sd_ctx_t* ctx, std::string& out, std::string& error) {
    Resolved r;
    if (!Resolve(ctx, r, error)) return false;
    out = sd_sample_method_name(r.definition->sampling.default_sample_method);
    return true;
}

bool Scheduler(sd_ctx_t* ctx, const std::string& sample_method, std::string& out, std::string& error) {
    Resolved r;
    if (!Resolve(ctx, r, error)) return false;
    sample_method_t method = sample_method.empty() ? SAMPLE_METHOD_COUNT : str_to_sample_method(sample_method.c_str());
    if (method == SAMPLE_METHOD_COUNT) method = r.definition->sampling.default_sample_method;

    const bool edm_v = r.configured_prediction == EDM_V_PRED ||
                       (r.configured_prediction == PREDICTION_COUNT && r.default_prediction == EDM_V_PRED);
    scheduler_t scheduler;
    if (edm_v)
        scheduler = EXPONENTIAL_SCHEDULER;
    else if (method == LCM_SAMPLE_METHOD || method == TCD_SAMPLE_METHOD)
        scheduler = LCM_SCHEDULER;
    else if (method == DDIM_TRAILING_SAMPLE_METHOD)
        scheduler = SIMPLE_SCHEDULER;
    else
        scheduler = r.definition->sampling.default_scheduler;
    out = sd_scheduler_name(scheduler);
    return true;
}

}  // namespace ModelDefaults
