# Changelog

All notable changes to `stable-diffusion-cpp-node-api` are documented in this
file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Changelog entries start at the 2026-10-09 upstream bump; earlier history lives
in the git log.

## [0.16.1] - 2026-12-21

### Added

- **New options from upstream master-1278.** Context: `attnType`,
  `attnScale`, `linearType`, `linearScale`, `flashAttnMode`,
  `convDirectMode`, `batchedCfg`, `disableSegmentedCompute`, `maxRam`,
  `vaeFormat`, `uncondDiffusionModelPath`, `audioEncoderPath`,
  `audioVaePath`, `embeddingsConnectorsPath`. Image generation:
  `controlType`, `qwenImageLayers`. Sampling: `sampleParams.extraArgs`.
  Hires fix: `hires.customSigmas`. Upscaler: `linearType` on `create()` and
  `repeats` on `upscale()`.

### Changed

- **stable-diffusion.cpp updated master-951 (`f89d9b1`) → master-1278
  (`f5917dd`).** Upstream replaced its C API (opaque option objects, typed
  setters, `sd_result_t`, `sd_tensor_t`) and now runs every pipeline as a
  DGL graph. The native layer was rewritten against the new API; the JS API
  is unchanged except as listed below. Inherited upstream work includes new
  model families (FLUX.3 Klein, Anima / Anima Edit, Ideogram 4, MiniMax-H3,
  MOSS Image and others), new samplers/schedulers, quantized (INT8 /
  SageAttention) attention paths (see `attnType` / `linearType` under
  Added), and ggml v1.0. Model names and sampler
  names are passed through as strings, so new upstream values work without
  wrapper changes.
- **Errors now carry a `code`** naming the upstream status
  (`SD_STATUS_LOAD_FAILED`, `SD_STATUS_OUT_OF_RANGE`, `SD_STATUS_UNSUPPORTED`,
  `SD_STATUS_CANCELLED`, ...), and messages include upstream's diagnostic.
- **Recognised options are validated instead of silently coerced.** A
  wrongly typed option, an unknown sampler/scheduler/enum name, or an
  out-of-range value now rejects with a message naming the option. In
  particular `batchCount`, `width`, `height`, `sampleSteps`, `videoFrames`
  and `fps` must be at least 1 and `eta` must not be negative (omit the
  option for the default). `nThreads` of 0 or below still means automatic.
  Property names the wrapper does not know are still ignored. Only options
  the caller supplied are sent to the engine; everything else uses the
  (often model-dependent) library default.
- **Callbacks no longer keep the process alive.** A registered log,
  progress or preview callback used to hold the event loop open until it
  was cleared; in-flight operations still do.
- **Progress events** gain `stage` (`"sampling"`, `"loading"`, `"tiling"`, ...)
  plus optional `detail` / `unit`. Each sampling pass now starts with a
  `step: 0` event. Events with an unknown total are not delivered.
- **Model weights load on first use by default.** `create()` still validates
  every configured model file (and rejects on a bad path) but returns
  sooner, and the first generation pays the weight load. Pass
  `eagerLoad: true` to load weights during `create()`.
- **`abort()` is more responsive.** It now reaches the engine directly and
  takes effect after the current sampling step or pipeline stage, including
  during text encoding and VAE decode, which previously ran to completion.
  A single long stage (such as one VAE decode) still finishes first.
- `preprocessCanny()` runs through upstream's DGL `image::canny`. It now
  requires RGB input, thresholds in [0, 1] and `lowThreshold <=
  highThreshold`, returning `false` (pixels untouched) otherwise, and throws
  on a buffer shorter than width × height × channel.
- `loadControlNet()` / `unloadControlNet()` keep their behaviour but are
  implemented by re-applying the context's model configuration (upstream
  removed the dedicated hot-swap calls).
- `getDefaultSampleMethod()` / `getDefaultScheduler()` have no public
  upstream equivalent any more; they mirror upstream's internal selection.
- `extractMetaData()` reports upstream's model id and name for model
  families newer than the wrapper's own version table.
- Local patch `0004-ggml-extend-cancel-checkpoint` is dropped: upstream
  now checks for cancellation between pipeline stages itself.

### Removed (moved to DGL upstream)

Upstream master-1278 removed these from the C API in favour of explicit DGL
workflows. They now reject with code `SD_STATUS_UNSUPPORTED` instead of
being silently dropped; no-op defaults (e.g. `shiftedTimestep: 0`) are still
accepted.

- `AdetailerContext` (`create()` always rejects).
- PhotoMaker: `photoMakerPath`, `photoMaker`.
- Skip-layer guidance: an active `sampleParams.guidance.slg`.
- Timestep shifting: a non-zero `sampleParams.shiftedTimestep`.
- Custom reference-image handling: `refImageArgs`,
  `autoResizeRefImage: false`, `increaseRefIndex: true`.
- Independent high-noise sampling settings: `highNoiseSampleParams` now
  only takes `sampleSteps`.
- `prediction: 'flux2_flow'` (use `'auto'` or omit it).
- `cache.scmPolicyDynamic: false` (upstream bug: the engine always uses the
  dynamic policy, and forwarding the key breaks generation; `true` is
  accepted. See `docs/UPSTREAM_BUGS.md` #5).
- The `upscaleFactor` argument of `UpscalerContext#upscale` is ignored (it
  was already unused upstream); the output scale is the model's.

### Fixed

- `LogLevel` typing: levels are 0 = debug, 1 = verbose, 2 = info, 3 = warn,
  4 = error (the declaration listed four levels).
- `extractMetaData()` is built with the same tensor-name limit as the
  library (160 characters; the addon previously used ggml's default of 64).
- Image inputs accept `Uint8ClampedArray` data (canvas `ImageData.data`)
  and are bounds-checked: a buffer shorter than width × height × channel is
  rejected instead of being read out of bounds.

## [0.15.0] - 2026-10-11

### Added

- **Vulkan GPU support in the Linux and Windows prebuilds.** The
  `linux-x64`, `linux-arm64` (new) and `win32-x64` platform packages are now
  built with `GGML_BACKEND_DL`: ggml backends ship as runtime-loadable
  libraries next to the addon instead of one statically linked CPU backend.
  At runtime the best CPU variant for the machine is picked by score
  (SSE4.2 → AVX-512/AMX on x86-64, armv8/armv9 on ARM — previously the
  prebuilds were capped at a fixed baseline), and the Vulkan backend
  (NVIDIA / AMD / Intel through the system Vulkan loader) is used when a
  loader + driver are present, falling back to CPU silently otherwise.
  Nothing to configure; `GGML_BACKEND_PATH` is honoured for out-of-tree
  backends. macOS prebuilds are unchanged (static, embedded Metal).
- **`linux-arm64` prebuilt platform package** — Graviton/Ampere servers and
  Docker on Apple Silicon no longer need a source build.
- **`SD_NODE_BACKEND_DL=1` / `SD_NODE_VULKAN=1`** environment variables for
  source builds: enable the backend-DL layout and the ggml Vulkan backend
  respectively (cmake-js does not reliably forward `-D` flags, hence env
  vars). Vulkan needs the Vulkan SDK (glslc + headers) at build time only.

### Changed

- stable-diffusion.cpp submodule updated master-948 (`228c707`) →
  master-951 (`f89d9b1`): Iris-3B text-to-image support, fix for LoRA
  merging dropping a singleton output dimension, RPC protocol patch-version
  bump. No public C API changes; all local patches still apply.

## [0.14.1] - 2026-10-10

### Changed

- CI only, no library changes: GitHub Actions bumped off deprecated
  Node 20 versions (`checkout@v6`, `setup-node@v6`, artifacts v7/v8,
  `gh-release@v3`); the linux release build is pinned to `ubuntu-24.04`
  so the prebuild's glibc floor no longer follows the `ubuntu-latest`
  label; release notes fall back to the latest changelog entry when a
  patch release has no dedicated section.

## [0.14.0] - 2026-10-09

### Added

- **Batch soft-cancel.** `ctx.abort({ mode: 'skip-pending' })` finishes the
  image currently being sampled, skips the rest of the batch, and
  `generateImage` *resolves* with the completed images instead of rejecting.
  Plain `abort()` still cancels immediately with an `AbortError`.
- **ControlNet hot-swap.** `ctx.loadControlNet(path)`,
  `ctx.unloadControlNet()`, and `ctx.hasControlNet()` attach or drop a
  ControlNet on a live context — no need to reload the base model. Calls are
  queued safely behind any running generation.
- **ADetailer** — the automatic face/hand detail-fix pass known from SD UIs.
  Create a detector once with
  `AdetailerContext.create({ detectorPath })`, then
  `adetailer.adetail(ctx, image, { prompt, inpaint })` detects faces/hands in
  an image and re-inpaints them at higher quality using your existing
  `StableDiffusionContext`. The `inpaint` options take the same shape as
  `generateImage`.
- **`listDevices()`** — enumerates the available compute devices
  (`{ name, description }`, e.g. GPU and CPU backends). The names are what
  the `backend` / `paramsBackend` options accept, so you can build a device
  picker with it.
- **`ctx.getModelVersionName()`** — a friendly name for the loaded model
  ("SDXL", "SD 3.5 Large", …), no metadata digging required.
- **Video results now include sound and frame rate.** For audio-capable
  video models, the array returned by `generateVideo` carries an `audio`
  property (`{ sampleRate, channels, data: Float32Array }`) and an `fps`
  property with the effective frame rate. Previously the audio track was
  discarded.
- **Importance-matrix (imatrix) quantization.** Collect importance data
  during generations with `enableImatrixCollection()`, save it with
  `saveImatrix(path)`, and `loadImatrix(path)` before `convert()` to get
  higher-quality quantized models.
- **Multi-component conversion.** `convert()` can now assemble a model from
  separate component files — pass any of `clipLPath`, `clipGPath`,
  `t5xxlPath`, `diffusionModelPath` (and optionally `loras` to bake adapters
  into the output).
- **`getUpscalerModelScale(path)`** — read an ESRGAN model's native scale
  (x2/x4/…) straight from the file, without creating an upscaler context.
- **Better multi-pass progress.** Preview callbacks now include `samplePass`
  and `totalSteps`, so UIs can show accurate progress for hires-fix and
  other multi-pass flows.
- **Test suite.** `npm test` runs unit tests (no model required) and
  functional tests against a real model — set `SD_NODE_MODEL_PATH` or answer
  the prompt; `SD_NODE_ESRGAN_MODEL_PATH` additionally enables the
  upscaler tests. Generated images are validated for sanity (not black, not
  white, healthy color variety). `npm run hooks:install` adds a pre-commit
  hook that runs the suite; unit tests also run on every platform in the
  release pipeline before anything is published. Replaces `test/basic.js`;
  a `smoke_features.js` demo script covers the new features end to end.
- README now carries live Build / Tests status badges and links to this
  changelog, and GitHub release notes are generated from the matching
  changelog section automatically.

## [0.13.0] - 2026-10-09

### Security

- **Bumped `deps/stable-diffusion.cpp` from `3d6064b` (master-593, April 2026)
  to `228c707` (master-948, 2026-10-09)** — 355 upstream commits, including two
  fixes the old pin was missing:
  - heap out-of-bounds write in `load_imatrix()` on duplicate tensor names
    (upstream `4fcc6fe`, #1750);
  - out-of-bounds read from invalid SafeTensors `data_offsets`
    (upstream `e22272e`, #1754).

### Changed

- **Abort now uses upstream's native cancellation** (`sd_cancel_generation`)
  for `generateImage` / `generateVideo` instead of throwing an exception
  through upstream frames — the old mechanism hit `std::terminate`
  mid-generation on the new upstream. The engine polls its cancel flag every
  sampling step; measured abort latency is ~1 step. The `AbortError` contract
  and post-abort context reuse are unchanged. The upscaler keeps the legacy
  throw path (no native cancel API upstream).
- **Progress callback semantics**: upstream now reports lazy tensor-loading
  and other long phases through the same progress callback (with their own
  `steps` totals). To track sampling only, filter on `steps` matching your
  `sampleSteps`, or use the preview callback for step-accurate UI.
- CPU-placement options are deprecated in favour of upstream's backend
  assignment strings and map onto them transparently:
  `keepClipOnCpu` → `backend: "te=cpu"`, `keepVaeOnCpu` → `"vae=cpu"`,
  `keepControlNetOnCpu` → `"controlnet=cpu"`,
  `offloadParamsToCpu` → `paramsBackend: "*=cpu"`.
- `chromaUseDitMask` / `chromaUseT5Mask` / `chromaT5MaskPad` /
  `qwenImageZeroCondT` now fold into upstream's `model_args` key=value list
  (prefer the new `modelArgs` option).
- `autoResizeRefImage` / `increaseRefIndex` now fold into upstream's
  `ref_image_args` list (prefer the new `refImageArgs` option).
- `circularX` / `circularY` moved from context options to per-generation
  options (`generateImage` / `generateVideo`), following upstream. Setting
  them on the context is now a no-op.
- `vaeDecodeOnly` and `freeParamsImmediately` are **no-ops**: the upstream
  device residency manager now loads components on demand and manages weight
  lifetime (see `maxVram` / `paramsBackend`). Both are still accepted for
  back-compat. Pixel-space hires upscalers no longer require
  `vaeDecodeOnly: false`.
- `generateImage` can now return fewer than `batchCount` images when a
  generation is cancelled with upstream's `SD_CANCEL_NEW_LATENTS` mode.

### Added

- New context options passed through to upstream: `backend`, `paramsBackend`,
  `splitMode`, `maxVram`, `autoFit`, `sageAttn`, `rpcServers`, `tokenizer`,
  `eagerLoad`, `disablePrefetch`, `conditioningCacheSize`, `modelArgs`.
- New generation options: `refImageArgs` (images), `fps` (video),
  `circularX` / `circularY` (both).
- New `vaeTiling` options: `temporalTiling`, `extraTilingArgs`.

### Fixed

- Windows build: worked around an MSVC C1001 internal compiler error on
  current VS 17.x toolsets by switching the two `isClosed` accessors from the
  templated `InstanceAccessor<&T::IsClosed>` form to the runtime-pointer
  overload (`napi-inl.h` constexpr instantiation was the crash site). No
  behaviour change.
- Pointer-stability hazard in the options string store: short strings could
  dangle after internal reallocation (vector → deque).
- Video generation no longer leaks the audio track returned by audio-capable
  models (freed until audio output is surfaced to JS).

### Removed

- `patches/0002-conditioner-sd3-chunk-overrun.patch` — fixed upstream by
  [leejet/stable-diffusion.cpp#2111](https://github.com/leejet/stable-diffusion.cpp/pull/2111)
  with the same approach. Patches 0001 (SD3 pooled-rank fallback), 0003
  (AYS SD2 crash) and 0004 (cancellation checkpoint) were regenerated against
  the reorganised upstream tree; the underlying upstream bugs are still
  present (see `docs/UPSTREAM_BUGS.md`).

### Notes

- Known cosmetic issue: exiting the process without disposing a live context
  can hit a ggml assert during `exit()` teardown on the new upstream. Dispose
  contexts before exit.
