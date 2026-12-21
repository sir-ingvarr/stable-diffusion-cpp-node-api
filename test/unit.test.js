// Unit tests — no model file required. API surface, option validation, and
// error paths that fail fast without loading weights. Supersedes the old
// test/basic.js.
//
// Run: npm test            (runs unit + functional; functional self-skips
//                           when SD_NODE_MODEL_PATH is not set)
'use strict';

const { describe, it } = require('node:test');
const assert = require('node:assert/strict');
const os = require('os');
const path = require('path');

const sd = require('../src/js/index');

describe('module surface', () => {
    it('exports the documented API', () => {
        assert.equal(typeof sd.StableDiffusionContext, 'function');
        assert.equal(typeof sd.StableDiffusionContext.create, 'function');
        assert.equal(typeof sd.UpscalerContext, 'function');
        assert.equal(typeof sd.UpscalerContext.create, 'function');
        assert.equal(typeof sd.AdetailerContext, 'function');
        assert.equal(typeof sd.AdetailerContext.create, 'function');
        for (const fn of ['convert', 'extractMetaData', 'preprocessCanny',
                          'setLogCallback', 'setProgressCallback', 'setPreviewCallback',
                          'getSystemInfo', 'getNumPhysicalCores', 'version', 'commit',
                          'listDevices', 'getUpscalerModelScale',
                          'loadImatrix', 'saveImatrix',
                          'enableImatrixCollection', 'disableImatrixCollection']) {
            assert.equal(typeof sd[fn], 'function', `missing export ${fn}`);
        }
    });

    it('version() / commit() return non-empty strings', () => {
        assert.ok(sd.version().length > 0);
        assert.equal(typeof sd.commit(), 'string');
    });

    it('getSystemInfo() / getNumPhysicalCores() report the host', () => {
        assert.ok(sd.getSystemInfo().length > 0);
        assert.ok(sd.getNumPhysicalCores() > 0);
    });

    it('listDevices() reports at least one backend device', () => {
        const devices = sd.listDevices();
        assert.ok(Array.isArray(devices) && devices.length > 0);
        for (const d of devices) {
            assert.equal(typeof d.name, 'string');
            assert.ok(d.name.length > 0);
            assert.equal(typeof d.description, 'string');
        }
        // The CPU backend always exists.
        assert.ok(devices.some((d) => d.name === 'CPU'));
    });

    it('callbacks can be set and cleared', () => {
        sd.setLogCallback(() => {});
        sd.setLogCallback(null);
        sd.setProgressCallback(() => {});
        sd.setProgressCallback(null);
        sd.setPreviewCallback(() => {}, { mode: 'proj', interval: 2 });
        sd.setPreviewCallback(null);
    });
});

describe('fast error paths', () => {
    it('getUpscalerModelScale returns 0 for a non-ESRGAN / missing file', () => {
        assert.equal(sd.getUpscalerModelScale('/nonexistent/upscaler.pth'), 0);
    });

    it('loadImatrix returns false for a missing file', () => {
        assert.equal(sd.loadImatrix('/nonexistent/imatrix.gguf'), false);
    });

    it('imatrix collection toggles without error', () => {
        sd.enableImatrixCollection();
        sd.disableImatrixCollection();
    });

    it('extractMetaData rejects a missing file', async () => {
        await assert.rejects(sd.extractMetaData('/nonexistent/model.safetensors'));
    });

    it('extractMetaData rejects a non-model file', async () => {
        await assert.rejects(sd.extractMetaData(path.join(__dirname, '..', 'package.json')));
    });

    it('convert (single-file) resolves false on a bad input', async () => {
        const ok = await sd.convert({
            inputPath: '/nonexistent/model.safetensors',
            outputPath: path.join(os.tmpdir(), `sd-node-test-conv-${process.pid}.gguf`),
            outputType: 'q8_0',
        });
        assert.equal(ok, false);
    });

    it('convert (components branch) resolves false on a bad input', async () => {
        const ok = await sd.convert({
            diffusionModelPath: '/nonexistent/unet.safetensors',
            outputPath: path.join(os.tmpdir(), `sd-node-test-convc-${process.pid}.gguf`),
            outputType: 'q8_0',
        });
        assert.equal(ok, false);
    });

    it('AdetailerContext.create rejects as unsupported (removed upstream)', async () => {
        await assert.rejects(
            sd.AdetailerContext.create({ detectorPath: '/nonexistent/detector.pt' }),
            (err) => /ADetailer/.test(err.message) && err.code === 'SD_STATUS_UNSUPPORTED');
    });

    it('StableDiffusionContext.create rejects a missing model with LOAD_FAILED', async () => {
        await assert.rejects(
            sd.StableDiffusionContext.create({ modelPath: '/nonexistent/model.safetensors' }),
            (err) => err.code === 'SD_STATUS_LOAD_FAILED' && /model loading failed/.test(err.message));
    });

    it('StableDiffusionContext.create rejects a wrongly typed option', async () => {
        await assert.rejects(
            sd.StableDiffusionContext.create({ modelPath: '/nonexistent/m.safetensors', nThreads: 'four' }),
            (err) => err.code === 'SD_STATUS_TYPE_MISMATCH' && /nThreads/.test(err.message));
    });

    it('nThreads of 0 or below means automatic instead of being rejected', async () => {
        for (const nThreads of [-1, 0]) {
            await assert.rejects(
                sd.StableDiffusionContext.create({ modelPath: '/nonexistent/m.safetensors', nThreads }),
                (err) => err.code === 'SD_STATUS_LOAD_FAILED');
            await assert.rejects(
                sd.UpscalerContext.create({ esrganPath: '/nonexistent/esrgan.pth', nThreads }),
                (err) => err.code !== 'SD_STATUS_OUT_OF_RANGE');
        }
    });

    it('StableDiffusionContext.create forwards the newer upstream options', async () => {
        // Accepted by the engine: the only failure left is the missing model.
        await assert.rejects(
            sd.StableDiffusionContext.create({
                modelPath: '/nonexistent/m.safetensors',
                attnType: 'auto', attnScale: 1, linearType: 'auto', linearScale: 1,
                flashAttnMode: 'auto', batchedCfg: true, disableSegmentedCompute: false,
                maxRam: '8', vaeFormat: 'auto',
                uncondDiffusionModelPath: '/nonexistent/u.safetensors',
            }),
            (err) => err.code === 'SD_STATUS_LOAD_FAILED');
        // Reaches upstream's validation, which names the option.
        await assert.rejects(
            sd.StableDiffusionContext.create({ modelPath: '/nonexistent/m.safetensors', attnType: 'bogus' }),
            (err) => err.code !== 'SD_STATUS_LOAD_FAILED' && /attnType/.test(err.message));
        await assert.rejects(
            sd.StableDiffusionContext.create({ modelPath: '/nonexistent/m.safetensors', vaeFormat: 'bogus' }),
            (err) => err.code !== 'SD_STATUS_LOAD_FAILED' && /vaeFormat/.test(err.message));
    });

    it('registered callbacks do not keep the process alive', () => {
        const { spawnSync } = require('child_process');
        const entry = JSON.stringify(require.resolve('..'));
        const res = spawnSync(process.execPath, ['-e',
            `const sd = require(${entry});` +
            'sd.setLogCallback(() => {}); sd.setProgressCallback(() => {});' +
            "sd.setPreviewCallback(() => {}, { mode: 'proj' });"], { timeout: 20000 });
        assert.equal(res.error, undefined, 'child process did not exit on its own');
        assert.equal(res.status, 0);
    });

    it('StableDiffusionContext.create rejects options removed upstream', async () => {
        await assert.rejects(
            sd.StableDiffusionContext.create({ modelPath: '/x.safetensors', photoMakerPath: '/pm.bin' }),
            (err) => err.code === 'SD_STATUS_UNSUPPORTED' && /photoMakerPath/.test(err.message));
        await assert.rejects(
            sd.StableDiffusionContext.create({ modelPath: '/x.safetensors', prediction: 'flux2_flow' }),
            (err) => err.code === 'SD_STATUS_UNSUPPORTED' && /flux2_flow/.test(err.message));
    });

    it('StableDiffusionContext.create reports an invalid enum value from upstream', async () => {
        await assert.rejects(
            sd.StableDiffusionContext.create({ modelPath: '/x.safetensors', rngType: 'not-an-rng' }),
            (err) => typeof err.code === 'string' && /rng_type/.test(err.message));
    });

    it('UpscalerContext.create rejects a bad model path', async () => {
        await assert.rejects(
            sd.UpscalerContext.create({ esrganPath: '/nonexistent/esrgan.pth' }),
            (err) => typeof err.code === 'string');
    });

    it('UpscalerContext.create requires esrganPath', async () => {
        await assert.rejects(sd.UpscalerContext.create({}), /esrganPath/);
    });

    it('setPreviewCallback rejects an unknown preview mode', () => {
        assert.throws(() => sd.setPreviewCallback(() => {}, { mode: 'bogus' }), /Preview mode/);
    });
});

describe('preprocessCanny', () => {
    it('runs in-place on a synthetic RGB image', () => {
        const w = 16, h = 16, c = 3;
        const data = Buffer.alloc(w * h * c);
        // A vertical edge: left half black, right half white.
        for (let y = 0; y < h; y++) {
            for (let x = w / 2; x < w; x++) {
                const o = (y * w + x) * c;
                data[o] = data[o + 1] = data[o + 2] = 255;
            }
        }
        const before = Buffer.from(data);
        const ok = sd.preprocessCanny({ width: w, height: h, channel: c, data });
        assert.equal(ok, true);
        assert.ok(!data.equals(before), 'canny did not modify the buffer in place');
        // The edge sits at the half-width column; flat regions away from it
        // must come out black.
        let edgeHits = 0;
        for (let y = 2; y < h - 2; y++) {
            assert.equal(data[(y * w + 3) * c], 0, 'flat left region should be black');
            for (let x = w / 2 - 2; x <= w / 2 + 1; x++) if (data[(y * w + x) * c] > 0) edgeHits++;
        }
        assert.ok(edgeHits > 0, 'no edge pixels detected');
    });

    it('returns false for out-of-range thresholds and leaves pixels untouched', () => {
        const data = Buffer.alloc(8 * 8 * 3, 7);
        const ok = sd.preprocessCanny({ width: 8, height: 8, channel: 3, data },
            { lowThreshold: 0.9, highThreshold: 0.2 });
        assert.equal(ok, false);
        assert.ok(data.every((v) => v === 7));
    });

    it('throws on a buffer shorter than width*height*channel', () => {
        assert.throws(
            () => sd.preprocessCanny({ width: 64, height: 64, channel: 3, data: Buffer.alloc(10) }),
            /expected 12288/);
    });
});
