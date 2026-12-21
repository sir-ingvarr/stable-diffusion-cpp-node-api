/// <reference types="node" />

// --- Enum string literal types ---

export type SampleMethod =
    | 'euler'
    | 'euler_a'
    | 'heun'
    | 'dpm2'
    | 'dpm++2s_a'
    | 'dpm++2m'
    | 'dpm++2mv2'
    | 'ipndm'
    | 'ipndm_v'
    | 'lcm'
    | 'ddim_trailing'
    | 'tcd'
    | 'res_multistep'
    | 'res_2s'
    | 'er_sde'
    | 'euler_cfg_pp'
    | 'euler_a_cfg_pp'
    | 'euler_ge'
    | 'dpm++2m_sde'
    | 'dpm++2m_sde_bt'
    | 'lms'
    /** Let the model choose (same as omitting the option). */
    | 'auto';

export type Scheduler =
    | 'discrete'
    | 'karras'
    | 'exponential'
    | 'ays'
    | 'gits'
    | 'sgm_uniform'
    | 'simple'
    | 'smoothstep'
    | 'kl_optimal'
    | 'lcm'
    | 'bong_tangent'
    | 'ltx2'
    | 'logit_normal'
    | 'flux2'
    | 'flux'
    | 'beta'
    | 'llada_image'
    /** Alias of 'discrete'. */
    | 'normal'
    /** Let the model choose (same as omitting the option). */
    | 'auto';

export type SdType =
    | 'f32'
    | 'f16'
    | 'q4_0'
    | 'q4_1'
    | 'q5_0'
    | 'q5_1'
    | 'q8_0'
    | 'q8_1'
    | 'q2_k'
    | 'q3_k'
    | 'q4_k'
    | 'q5_k'
    | 'q6_k'
    | 'q8_k'
    | 'iq2_xxs'
    | 'iq2_xs'
    | 'iq3_xxs'
    | 'iq1_s'
    | 'iq4_nl'
    | 'iq3_s'
    | 'iq2_s'
    | 'iq4_xs'
    | 'i8'
    | 'i16'
    | 'i32'
    | 'i64'
    | 'f64'
    | 'iq1_m'
    | 'bf16'
    | 'tq1_0'
    | 'tq2_0'
    | 'mxfp4';

export type RngType = 'std_default' | 'cuda' | 'cpu' | 'auto';

/**
 * 'flux2_flow' was removed upstream (master-1278) and is rejected; omit the
 * option or use 'auto' so the model selects its own flow prediction.
 */
export type Prediction =
    | 'auto'
    | 'eps'
    | 'v'
    | 'edm_v'
    | 'flow'
    | 'flux_flow'
    | 'sefi_flow'
    | 'minit2i_flow'
    | 'sensenova_u1_flow'
    | 'flux3_flow'
    | 'h3_av_flow'
    | 'ming_image_flow';

export type PreviewMode = 'none' | 'proj' | 'tae' | 'vae';

export type LogLevel = 0 | 1 | 2 | 3 | 4; // debug, verbose, info, warn, error

/** 'immediately' / 'at_runtime' are deprecated upstream aliases of 'merge' / 'forward'. */
export type LoraApplyMode = 'auto' | 'merge' | 'forward' | 'immediately' | 'at_runtime';

/** 'cachedit' is accepted as the previous spelling of 'cache_dit'. */
export type CacheMode = 'disabled' | 'easycache' | 'ucache' | 'dbcache' | 'taylorseer' | 'cache_dit' | 'cachedit' | 'spectrum';

export type HiresUpscaler =
    | 'none'
    | 'latent'
    | 'latent_nearest'
    | 'latent_nearest_exact'
    | 'latent_antialiased'
    | 'latent_bicubic'
    | 'latent_bicubic_antialiased'
    | 'lanczos'
    | 'nearest'
    | 'model';

// --- Data interfaces ---

export interface SdImage {
    width: number;
    height: number;
    channel: number;
    data: Buffer;
}

export interface LoraDefinition {
    path: string;
    multiplier?: number;
    isHighNoise?: boolean;
}

export interface EmbeddingDefinition {
    name: string;
    path: string;
}

/**
 * @deprecated Skip-layer guidance moved to DGL-only workflows upstream
 * (master-1278). A non-zero `scale` or non-empty `layers` now rejects the
 * generation with code 'SD_STATUS_UNSUPPORTED'.
 */
export interface SlgParams {
    layers?: number[];
    layerStart?: number;
    layerEnd?: number;
    scale?: number;
}

export interface GuidanceParams {
    txtCfg?: number;
    imgCfg?: number;
    distilledGuidance?: number;
    /** @deprecated See {@link SlgParams}: active SLG settings are rejected. */
    slg?: SlgParams;
}

export interface SampleParams {
    guidance?: GuidanceParams;
    scheduler?: Scheduler;
    sampleMethod?: SampleMethod;
    sampleSteps?: number;
    eta?: number;
    /**
     * @deprecated Timestep shifting moved to DGL-only workflows upstream; a
     * non-zero value is rejected with code 'SD_STATUS_UNSUPPORTED'.
     */
    shiftedTimestep?: number;
    flowShift?: number;
    /** Sampler-specific extra arguments as a key=value list (upstream `sample.args`). */
    extraArgs?: string;
    customSigmas?: number[];
}

export interface CacheParams {
    mode?: CacheMode;
    reuseThreshold?: number;
    startPercent?: number;
    endPercent?: number;
    errorDecayRate?: number;
    useRelativeThreshold?: boolean;
    resetErrorOnCompute?: boolean;
    fnComputeBlocks?: number;
    bnComputeBlocks?: number;
    residualDiffThreshold?: number;
    maxWarmupSteps?: number;
    maxCachedSteps?: number;
    maxContinuousCachedSteps?: number;
    taylorseerNDerivatives?: number;
    taylorseerSkipInterval?: number;
    scmMask?: string;
    scmPolicyDynamic?: boolean;
    spectrumW?: number;
    spectrumM?: number;
    spectrumLam?: number;
    spectrumWindowSize?: number;
    spectrumFlexWindow?: number;
    spectrumWarmupSteps?: number;
    spectrumStopPercent?: number;
}

export interface HiresParams {
    enabled?: boolean;
    upscaler?: HiresUpscaler;
    modelPath?: string;
    scale?: number;
    targetWidth?: number;
    targetHeight?: number;
    steps?: number;
    denoisingStrength?: number;
    upscaleTileSize?: number;
    /** Complete sigma schedule for the refinement pass (overrides steps / denoisingStrength). */
    customSigmas?: number[];
}

export interface TilingParams {
    enabled?: boolean;
    tileSizeX?: number;
    tileSizeY?: number;
    targetOverlap?: number;
    relSizeX?: number;
    relSizeY?: number;
    /** Tile along the temporal axis too (video models). */
    temporalTiling?: boolean;
    /** Extra upstream tiling args as a key=value list. */
    extraTilingArgs?: string;
}

/**
 * @deprecated PhotoMaker moved to DGL-only workflows upstream (master-1278).
 * Supplying idImages or idEmbedPath rejects the generation with code
 * 'SD_STATUS_UNSUPPORTED'.
 */
export interface PhotoMakerParams {
    idImages?: SdImage[];
    idEmbedPath?: string;
    styleStrength?: number;
}

// --- Errors ---

/**
 * Native failures reject with an `Error` whose `code` names the upstream
 * status, e.g. a missing model rejects `create()` with
 * 'SD_STATUS_LOAD_FAILED' and an invalid option with
 * 'SD_STATUS_OUT_OF_RANGE' / 'SD_STATUS_TYPE_MISMATCH'. Hard aborts reject
 * with message "Aborted" and code 'SD_STATUS_CANCELLED' (or an AbortError
 * when an AbortSignal was used).
 */
export type SdErrorCode =
    | 'SD_STATUS_INVALID_ARGUMENT'
    | 'SD_STATUS_UNKNOWN_KEY'
    | 'SD_STATUS_TYPE_MISMATCH'
    | 'SD_STATUS_OUT_OF_RANGE'
    | 'SD_STATUS_UNSUPPORTED'
    | 'SD_STATUS_OUT_OF_MEMORY'
    | 'SD_STATUS_LOAD_FAILED'
    | 'SD_STATUS_GENERATION_FAILED'
    | 'SD_STATUS_BUSY'
    | 'SD_STATUS_CANCELLED';

export interface SdError extends Error {
    code?: SdErrorCode;
}

// --- Abort support ---

export interface AbortableOptions {
    signal?: AbortSignal;
}

// --- Context creation options ---

export interface ContextOptions extends AbortableOptions {
    modelPath?: string;
    clipLPath?: string;
    clipGPath?: string;
    clipVisionPath?: string;
    t5xxlPath?: string;
    llmPath?: string;
    llmVisionPath?: string;
    diffusionModelPath?: string;
    highNoiseDiffusionModelPath?: string;
    /** Separate diffusion model for the unconditional pass. */
    uncondDiffusionModelPath?: string;
    /** Audio encoder for audio-conditioned video models. */
    audioEncoderPath?: string;
    /** Audio VAE for models that generate a soundtrack. */
    audioVaePath?: string;
    /** Embeddings connector weights (LTX-2 style text-encoder connectors). */
    embeddingsConnectorsPath?: string;
    vaePath?: string;
    /** VAE layout override when auto-detection picks the wrong one. */
    vaeFormat?: 'auto' | 'flux' | 'sd3' | 'flux2' | 'wan';
    taesdPath?: string;
    controlNetPath?: string;
    /** @deprecated PhotoMaker moved to DGL upstream; a non-empty path is rejected. */
    photoMakerPath?: string;
    tensorTypeRules?: string;
    embeddings?: EmbeddingDefinition[];
    /** @deprecated No-op since the 2026-10 upstream bump (the device residency manager owns param lifetime). */
    vaeDecodeOnly?: boolean;
    /** @deprecated No-op since the 2026-10 upstream bump (the device residency manager owns param lifetime). */
    freeParamsImmediately?: boolean;
    /** CPU threads. Omitted, 0 or negative = automatic (physical core count). */
    nThreads?: number;
    wtype?: SdType;
    rngType?: RngType;
    samplerRngType?: RngType;
    prediction?: Prediction;
    loraApplyMode?: LoraApplyMode;
    /** @deprecated Maps to `paramsBackend: "*=cpu"`; prefer `paramsBackend`. */
    offloadParamsToCpu?: boolean;
    enableMmap?: boolean;
    /** @deprecated Maps to a `te=cpu` entry in `backend`; prefer `backend`. */
    keepClipOnCpu?: boolean;
    /** @deprecated Maps to a `controlnet=cpu` entry in `backend`; prefer `backend`. */
    keepControlNetOnCpu?: boolean;
    /** @deprecated Maps to a `vae=cpu` entry in `backend`; prefer `backend`. */
    keepVaeOnCpu?: boolean;
    /**
     * Runtime backend assignments per module, e.g. "te=cpu,vae=cpu" or
     * "diffusion=cuda0". See upstream docs/backend.md.
     */
    backend?: string;
    /**
     * Parameter (weight) placement assignments, e.g. "*=cpu" or "te=disk".
     * A nonempty value disables autoFit.
     */
    paramsBackend?: string;
    /** Weight distribution for multi-device modules: "layer" (default), "row", or per-module, e.g. "diffusion=row". */
    splitMode?: string;
    /** Optional per-device GiB budget for managed weights/buffers. */
    maxVram?: string;
    /** Optional GiB budget for system RAM (same syntax as maxVram). */
    maxRam?: string;
    /** Automatic compute placement (default true upstream). */
    autoFit?: boolean;
    /** Comma-separated ggml RPC server addresses. */
    rpcServers?: string;
    /** tokenizer.json path or per-encoder assignments; required for PiD and Lens. */
    tokenizer?: string;
    /** Load all params at model-load time instead of lazily on first use. */
    eagerLoad?: boolean;
    /** Disable asynchronous next-segment weight prefetch. */
    disablePrefetch?: boolean;
    /** Max cached conditioning entries per context; 0 disables (upstream default 4). */
    conditioningCacheSize?: number;
    flashAttn?: boolean;
    /** SageAttention (quantized attention). */
    sageAttn?: boolean;
    /**
     * Attention implementation: 'auto', 'flash', 'sage', 'sage1', 'sage2',
     * 'sage2++', 'sage3', 'int8', 'sol', 'spark', 'off', or per-module
     * assignments such as "auto,diffusion=sol". The sage / int8 / sol / spark
     * modes are diffusion-only. Supersedes flashAttn / sageAttn.
     */
    attnType?: string;
    /** Scale for quantized attention (see upstream docs/guides/sage_attention.md). */
    attnScale?: number;
    /** Linear-layer execution: 'auto', 'i8', 'raw', or per-module, e.g. "dit=i8,te=raw". */
    linearType?: string;
    /** Scale for INT8 linear layers (see upstream docs/guides/int8_convrot.md). */
    linearScale?: number;
    /** Flash attention 'on' | 'off' | 'auto', optionally per module. */
    flashAttnMode?: string;
    /** Direct convolution mode, optionally per module (upstream docs/guides/backend.md). */
    convDirectMode?: string;
    /** Evaluate the conditional and unconditional passes as one batch. */
    batchedCfg?: boolean;
    /** Disable segmented (streamed) compute of large models. */
    disableSegmentedCompute?: boolean;
    diffusionFlashAttn?: boolean;
    taePreviewOnly?: boolean;
    diffusionConvDirect?: boolean;
    vaeConvDirect?: boolean;
    /** @deprecated Moved to per-generation options (ImageGenerationOptions / VideoGenerationOptions). */
    circularX?: boolean;
    /** @deprecated Moved to per-generation options (ImageGenerationOptions / VideoGenerationOptions). */
    circularY?: boolean;
    forceSdxlVaeConvScale?: boolean;
    /** Maps to model_args `chroma_use_dit_mask=...`; prefer `modelArgs`. */
    chromaUseDitMask?: boolean;
    /** Maps to model_args `chroma_use_t5_mask=...`; prefer `modelArgs`. */
    chromaUseT5Mask?: boolean;
    /** Maps to model_args `chroma_t5_mask_pad=...`; prefer `modelArgs`. */
    chromaT5MaskPad?: number;
    /** Maps to model_args `qwen_image_zero_cond_t=...`; prefer `modelArgs`. */
    qwenImageZeroCondT?: boolean;
    /**
     * Extra model args as a key=value list, e.g.
     * "qwen_image_zero_cond_t=true,chroma_use_dit_mask=false".
     */
    modelArgs?: string;
}

// --- Generation options ---

export interface ImageGenerationOptions extends AbortableOptions {
    prompt?: string;
    negativePrompt?: string;
    clipSkip?: number;
    initImage?: SdImage;
    refImages?: SdImage[];
    /**
     * @deprecated Custom reference-image handling moved to DGL upstream:
     * reference images follow the model defaults. `false` is rejected.
     */
    autoResizeRefImage?: boolean;
    /** @deprecated See autoResizeRefImage; `true` is rejected. */
    increaseRefIndex?: boolean;
    /** @deprecated See autoResizeRefImage; a non-empty value is rejected. */
    refImageArgs?: string;
    maskImage?: SdImage;
    width?: number;
    height?: number;
    sampleParams?: SampleParams;
    strength?: number;
    seed?: number;
    batchCount?: number;
    controlImage?: SdImage;
    controlStrength?: number;
    /** Control mode for union ControlNets, e.g. 'canny', 'depth', 'pose', 'scribble', 'segment', 'repaint'. */
    controlType?: string;
    /** Number of layers for layered Qwen-Image generation. */
    qwenImageLayers?: number;
    /** Seamless tiling along x (moved here from ContextOptions upstream). */
    circularX?: boolean;
    /** Seamless tiling along y (moved here from ContextOptions upstream). */
    circularY?: boolean;
    /** @deprecated See {@link PhotoMakerParams}. */
    photoMaker?: PhotoMakerParams;
    vaeTiling?: TilingParams;
    cache?: CacheParams;
    hires?: HiresParams;
    loras?: LoraDefinition[];
}

export interface VideoGenerationOptions extends AbortableOptions {
    prompt?: string;
    negativePrompt?: string;
    clipSkip?: number;
    initImage?: SdImage;
    endImage?: SdImage;
    controlFrames?: SdImage[];
    width?: number;
    height?: number;
    sampleParams?: SampleParams;
    /**
     * High-noise expert settings for two-stage video models. Only
     * `sampleSteps` is supported (-1 = split `sampleParams.sampleSteps` by
     * `moeBoundary`); independent high-noise CFG / sampler / scheduler
     * settings moved to DGL upstream and are rejected.
     */
    highNoiseSampleParams?: Pick<SampleParams, 'sampleSteps'>;
    moeBoundary?: number;
    strength?: number;
    seed?: number;
    videoFrames?: number;
    /** Target frames per second (model-dependent). */
    fps?: number;
    vaceStrength?: number;
    /** Seamless tiling along x. */
    circularX?: boolean;
    /** Seamless tiling along y. */
    circularY?: boolean;
    vaeTiling?: TilingParams;
    cache?: CacheParams;
    loras?: LoraDefinition[];
}

export interface UpscalerOptions extends AbortableOptions {
    esrganPath: string;
    offloadParamsToCpu?: boolean;
    direct?: boolean;
    /** CPU threads. Omitted, 0 or negative = automatic. */
    nThreads?: number;
    tileSize?: number;
    /** Linear-layer execution: 'auto', 'i8', 'raw'. */
    linearType?: string;
}

export interface UpscaleOptions extends AbortableOptions {
    /** Run the model this many times in a row (1-16, default 1). */
    repeats?: number;
}

export interface ConvertOptions extends AbortableOptions {
    inputPath?: string;
    outputPath: string;
    vaePath?: string;
    outputType?: SdType;
    tensorTypeRules?: string;
    convertName?: boolean;
    /**
     * Multi-component conversion (upstream `convert_with_components`):
     * supplying any of the component paths below — or `loras` / explicit
     * `nThreads` behaviour — assembles the output from separate component
     * files instead of a single input file. `inputPath` is then the optional
     * base model.
     */
    clipLPath?: string;
    clipGPath?: string;
    t5xxlPath?: string;
    diffusionModelPath?: string;
    /** Threads for the components conversion. Default: physical core count. */
    nThreads?: number;
    /** LoRAs baked into the converted output (components conversion only). */
    loras?: LoraDefinition[];
}

export type SDVersionSlug =
    | 'sd1' | 'sd1_inpaint' | 'sd1_pix2pix' | 'sd1_tiny_unet'
    | 'sd2' | 'sd2_inpaint' | 'sd2_tiny_unet'
    | 'sdxs_512_ds' | 'sdxs_09'
    | 'sdxl' | 'sdxl_inpaint' | 'sdxl_pix2pix' | 'sdxl_vega' | 'sdxl_ssd1b'
    | 'svd'
    | 'sd3'
    | 'flux' | 'flux_fill' | 'flux_controls' | 'flex2'
    | 'chroma_radiance'
    | 'wan2' | 'wan2_2_i2v' | 'wan2_2_ti2v'
    | 'qwen_image'
    | 'flux2' | 'flux2_klein'
    | 'z_image'
    | 'ovis_image'
    | 'unknown'
    /** Model families newer than this list report upstream's own model id. */
    | (string & {});

export interface ModelMetadata {
    /** Detected version as a stable programmatic slug. */
    version: SDVersionSlug;
    /** Human-readable version label (e.g. "SD3.x", "Flux", "SDXL Inpaint"). */
    versionLabel: string;

    isUnet: boolean;
    isDit: boolean;
    isSd1: boolean;
    isSd2: boolean;
    isSdxl: boolean;
    isSd3: boolean;
    isFlux: boolean;
    isFlux2: boolean;
    isWan: boolean;
    isQwenImage: boolean;
    isZImage: boolean;
    isInpaint: boolean;
    isControl: boolean;

    hasDiffusionModel: boolean;
    hasVae: boolean;
    hasClipL: boolean;
    hasClipG: boolean;
    hasT5xxl: boolean;
    hasControlNet: boolean;
    isLora: boolean;

    tensorCount: number;
    /** Estimated bytes occupied by parameters once loaded (file dtypes, no conversion). */
    estParamsBytes: number;

    /** Tensor count grouped by ggml type name (e.g. { f16: 1234, f32: 56 }). */
    weightTypes: Record<string, number>;
    diffusionWeightTypes: Record<string, number>;
    vaeWeightTypes: Record<string, number>;
    conditionerWeightTypes: Record<string, number>;
}

export interface CannyOptions {
    highThreshold?: number;
    lowThreshold?: number;
    weak?: number;
    strong?: number;
    inverse?: boolean;
}

export interface PreviewOptions {
    mode?: PreviewMode;
    interval?: number;
    denoised?: boolean;
    noisy?: boolean;
}

// --- Callback data types ---

export interface LogCallbackData {
    level: LogLevel;
    text: string;
}

export interface ProgressCallbackData {
    /** Completed units of the current stage (sampling starts each pass at 0). */
    step: number;
    /** Total units of the current stage. Events with an unknown total are not delivered. */
    steps: number;
    /** Seconds: last step time while sampling, elapsed time while loading, otherwise 0. */
    time: number;
    /** Engine stage, e.g. "sampling", "loading", "tiling". */
    stage: string;
    /** Optional stage detail. */
    detail?: string;
    /** Unit of step/steps, e.g. "steps", "tensors", "tiles", "frames". */
    unit?: string;
}

export interface PreviewCallbackData {
    step: number;
    isNoisy: boolean;
    /**
     * Sampling pass this preview belongs to, numbered from 1 since the last
     * setPreviewCallback call (multi-pass flows like hires fix run several).
     * 0 before sampling starts.
     */
    samplePass: number;
    /** Actual step count of that pass (0 before sampling starts). */
    totalSteps: number;
    frames: SdImage[];
}

// --- Video / audio results ---

export interface SdAudio {
    sampleRate: number;
    channels: number;
    /** Interleaved samples, `sampleCount * channels` floats. */
    data: Float32Array;
}

/**
 * generateVideo resolves with the frames array; audio-capable models also
 * attach the decoded `audio` track, and `fps` carries the effective encoding
 * frame rate reported by the engine.
 */
export type VideoGenerationResult = SdImage[] & { audio?: SdAudio; fps: number };

// --- ADetailer ---

/** @deprecated ADetailer is not supported in this version; see {@link AdetailerContext}. */
export interface AdetailerOptions extends AbortableOptions {
    /** Path to the detector model (YOLO-style face/hand detector). */
    detectorPath: string;
    nThreads?: number;
    /** Runtime backend assignments, same syntax as ContextOptions.backend. */
    backend?: string;
    /** Parameter placement assignments, same syntax as ContextOptions.paramsBackend. */
    paramsBackend?: string;
}

export interface AdetailOptions extends AbortableOptions {
    /** Prompt for the detail inpaint pass. */
    prompt?: string;
    negativePrompt?: string;
    /** Extra upstream ADetailer args as a key=value list. */
    extraAdArgs?: string;
    /**
     * Generation parameters for the inpaint pass (same surface as
     * generateImage: strength, sampleParams, seed, ...). Defaults otherwise.
     */
    inpaint?: Omit<ImageGenerationOptions, 'signal'>;
}

// --- Classes ---

export class StableDiffusionContext {
    private constructor();
    static create(options: ContextOptions): Promise<StableDiffusionContext>;
    generateImage(options: ImageGenerationOptions): Promise<SdImage[]>;
    generateVideo(options: VideoGenerationOptions): Promise<VideoGenerationResult>;
    getDefaultSampleMethod(): SampleMethod;
    getDefaultScheduler(sampleMethod?: SampleMethod): Scheduler;
    /**
     * Friendly model-version string for the loaded model (e.g. "SDXL",
     * "SD 3.5 Large", "Flux"), or "Unknown".
     */
    getModelVersionName(): string;
    /**
     * Attach a ControlNet to this live context without reloading the base
     * model (replaces any currently attached one). Serialized on the same
     * per-ctx queue as generateImage / generateVideo, because the hot-swap
     * is unsafe while a generation is in flight.
     */
    loadControlNet(path: string): Promise<void>;
    /** Detach and free the currently attached ControlNet. Serialized like loadControlNet. */
    unloadControlNet(): Promise<void>;
    /** Whether a ControlNet is currently attached. */
    hasControlNet(): boolean;
    /**
     * Cancel any in-flight or queued generateImage / generateVideo
     * call on this context. Concurrent calls on a different context
     * are unaffected.
     *
     * `{ mode: 'skip-pending' }` is a batch soft-cancel: the engine
     * finishes the image currently being sampled, skips the remaining
     * batch latents, and the generate call resolves with the completed
     * images (no AbortError). The default `'all'` stops at the next
     * step and rejects with AbortError.
     */
    abort(options?: { mode?: 'all' | 'skip-pending' }): void;
    /**
     * Cancel any in-flight work on this context, then release the native
     * resources. Returns immediately; the worker observes the abort at its
     * next checkpoint and the native ctx is freed when the last reference
     * (wrapper or worker) drops.
     */
    close(): void;
    readonly isClosed: boolean;
}

/**
 * @deprecated stable-diffusion.cpp master-1278 removed the ADetailer C API in
 * favour of explicit DGL workflows. In this version `create()` always rejects
 * with code 'SD_STATUS_UNSUPPORTED'.
 */
export class AdetailerContext {
    private constructor();
    /** Always rejects in this version (see the class note). */
    static create(options: AdetailerOptions): Promise<AdetailerContext>;
    /**
     * Run an automatic detail-fix pass (face/hand inpaint) over an image.
     * The inpaint generation runs on `sdCtx`; the call is serialized on both
     * this adetailer's queue and that context's generate queue, and an abort
     * maps to `sdCtx.abort()`.
     */
    adetail(sdCtx: StableDiffusionContext, image: SdImage, options?: AdetailOptions): Promise<SdImage>;
    /** Release the detector context. See {@link StableDiffusionContext#close}. */
    close(): void;
    readonly isClosed: boolean;
}

export class UpscalerContext {
    private constructor();
    static create(options: UpscalerOptions): Promise<UpscalerContext>;
    /**
     * Upscale an image by the model's native scale ({@link getUpscaleFactor}).
     * @param upscaleFactor Ignored: the output scale is fixed by the model
     *   (upstream removed the unused factor argument).
     */
    upscale(image: SdImage, upscaleFactor?: number, options?: UpscaleOptions): Promise<SdImage>;
    getUpscaleFactor(): number;
    /**
     * Cancel any in-flight or queued upscale call on this context.
     * Concurrent calls on a different context are unaffected.
     */
    abort(): void;
    /**
     * Cancel any in-flight work, then release native resources. See
     * {@link StableDiffusionContext#close}.
     */
    close(): void;
    readonly isClosed: boolean;
}

// --- Free functions ---

export function convert(options: ConvertOptions): Promise<boolean>;
/**
 * Read model metadata (version, components, weight type stats, estimated
 * memory) directly from the file header without loading any tensor data.
 * Works on safetensors, gguf, and ckpt files.
 */
export function extractMetaData(path: string): Promise<ModelMetadata>;
export function preprocessCanny(image: SdImage, options?: CannyOptions): boolean;
export function setLogCallback(callback: ((data: LogCallbackData) => void) | null): void;
export function setProgressCallback(callback: ((data: ProgressCallbackData) => void) | null): void;
export function setPreviewCallback(
    callback: ((data: PreviewCallbackData) => void) | null,
    options?: PreviewOptions,
): void;
export function getSystemInfo(): string;
export function getNumPhysicalCores(): number;
export function version(): string;
export function commit(): string;

export interface DeviceInfo {
    /** Device name accepted by the backend / paramsBackend assignment specs (e.g. "MTL0", "CUDA0", "CPU"). */
    name: string;
    /** Human-readable backend description of the device. */
    description: string;
}

/** List available ggml backend devices for backend / paramsBackend assignments. */
export function listDevices(): DeviceInfo[];

/**
 * Read an ESRGAN model's native upscale factor from its metadata without
 * creating an upscaler context. Returns 0 if the file is not a recognized
 * RGB ESRGAN model.
 */
export function getUpscalerModelScale(path: string): number;

// --- Importance-matrix (imatrix) workflow for quantization quality ---

/**
 * Load a previously saved importance matrix so a following convert() weighs
 * tensors by importance. Returns false if the file could not be loaded.
 */
export function loadImatrix(path: string): boolean;
/** Save the importance matrix collected since enableImatrixCollection(). */
export function saveImatrix(path: string): void;
/** Start collecting importance data during generations. */
export function enableImatrixCollection(): void;
/** Stop collecting importance data. */
export function disableImatrixCollection(): void;
