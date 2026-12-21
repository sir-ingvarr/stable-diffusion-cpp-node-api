#pragma once

#include <stable-diffusion.h>

#include <atomic>
#include <exception>

namespace AbortHelper {

// Per-native-context cancellation state, owned by the context handle and
// observed by its in-flight workers, so aborts on one context never bleed
// into another.
//
// `mode` selects the engine-side behaviour for generate ops: SD_CANCEL_ALL
// stops as soon as possible; SD_CANCEL_NEW_LATENTS finishes the current batch
// image, skips the remaining latents, and the generate call succeeds with the
// completed images. Upscaler ops ignore the mode.
struct AbortState {
    std::atomic<bool> requested{false};
    std::atomic<int> mode{SD_CANCEL_ALL};
};

// Thrown from the upscaler's progress callback to stop an upscale, which has
// no public cancel entry point. Upstream's API boundary (sd::api::call)
// catches it and unwinds the run the same way as its own cancellation checks;
// the worker then reports "Aborted" because `requested` is set.
class AbortException : public std::exception {
  public:
    const char* what() const noexcept override { return "Operation aborted"; }
};

inline void requestAbort(AbortState& state, sd_cancel_mode_t mode = SD_CANCEL_ALL) {
    // Mode must be visible before the flag flips; the release-store on
    // `requested` publishes it to the worker's acquire-load.
    state.mode.store(mode, std::memory_order_relaxed);
    state.requested.store(true, std::memory_order_release);
}

inline void clearAbort(AbortState& state) {
    state.requested.store(false, std::memory_order_release);
    state.mode.store(SD_CANCEL_ALL, std::memory_order_relaxed);
}

inline bool isRequested(const AbortState& state) {
    return state.requested.load(std::memory_order_acquire);
}

inline sd_cancel_mode_t requestedMode(const AbortState& state) {
    return static_cast<sd_cancel_mode_t>(state.mode.load(std::memory_order_relaxed));
}

// Clears the abort flag when an operation ends so a leftover request from the
// run that just finished cannot trip the next one. The JS thread also clears
// before queueing each operation: clearing only on the worker thread would
// race with abort() calls landing between Queue() and Execute().
class Scope {
  public:
    explicit Scope(AbortState& state) : state_(state) {}
    ~Scope() { clearAbort(state_); }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

  private:
    AbortState& state_;
};

}  // namespace AbortHelper
