#pragma once

#include <stable-diffusion.h>

#include <string>

// Model-dependent sampling defaults. Upstream made these internal (the public
// API only accepts "auto"), so this is the one place the addon reaches into
// stable-diffusion.cpp's private generation context. It mirrors the
// selection in src/api/generation_program.cpp (generation_program()).
namespace ModelDefaults {

// Returns false with `error` set when the model cannot be identified.
bool SampleMethod(sd_ctx_t* ctx, std::string& out, std::string& error);

// `sample_method` may be empty or unknown: the model default method is used.
bool Scheduler(sd_ctx_t* ctx, const std::string& sample_method, std::string& out, std::string& error);

}  // namespace ModelDefaults
