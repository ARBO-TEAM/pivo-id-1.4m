import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))


def test_selective_refinement_preserves_transitions_and_removes_pitch_spike():
    from render_student import refine_pivo_features

    feats = np.zeros((12, 20), dtype=np.float32)
    feats[:, 19] = 0.9
    feats[4, 14] = 1.0
    feats[4, 18] = 2.0
    feats[7:, 1] = 20.0
    feats[7, 8] = 5.0
    original = feats.copy()
    refined = refine_pivo_features(feats)
    np.testing.assert_array_equal(feats, original)
    np.testing.assert_array_equal(refined[:, :6], feats[:, :6])
    np.testing.assert_array_equal(refined[:, 19], feats[:, 19])
    assert refined[4, 14] < feats[4, 14]
    assert refined[4, 18] == 0.0
    assert refined[7, 8] == feats[7, 8]
    unvoiced = feats.copy()
    unvoiced[3:6, 19] = -0.3
    assert refine_pivo_features(unvoiced)[4, 18] == unvoiced[4, 18]
    np.testing.assert_array_equal(refine_pivo_features(feats[:2]), feats[:2])


def test_smoothing_reduces_jitter_without_changing_pitch_or_length():
    from render_student import smooth_acoustic_features, clean_audio_16k

    features = np.zeros((20, 20), dtype=np.float32)
    features[:, 0] = np.tile([1.0, -1.0], 10)
    features[:, 18:] = np.arange(40, dtype=np.float32).reshape(20, 2)
    result = smooth_acoustic_features(features)
    assert np.std(result[2:-2, 0]) < np.std(features[2:-2, 0])
    np.testing.assert_array_equal(result[:, 18:], features[:, 18:])
    np.testing.assert_array_equal(features[:, 0], np.tile([1.0, -1.0], 10))
    for length in (0, 1, 128, 16000):
        wav = np.zeros(length, dtype=np.float32)
        cleaned = clean_audio_16k(wav)
        assert cleaned.shape == wav.shape
        assert np.isfinite(cleaned).all()
        assert not np.any(cleaned)
    t = np.arange(16000) / 16000
    wav = (0.2 * np.sin(2 * np.pi * 1000 * t) + 0.1 * np.sin(2 * np.pi * 7500 * t)).astype(np.float32)
    cleaned = clean_audio_16k(wav)
    spectrum = np.abs(np.fft.rfft(cleaned))
    assert spectrum[7500] < spectrum[1000] * 0.2


def test_features_to_audio_warmup_validation_and_length():
    from render_student import features_to_audio

    model_dir = ROOT / "PiVo-1.4M"
    feats = np.zeros((6, 20), dtype=np.float32)
    with pytest.raises(ValueError):
        features_to_audio(model_dir, feats, warmup_frames=-1)

    if not (model_dir / "onnx" / "conditioning.onnx").exists():
        pytest.skip("PiVo-1.4M ONNX vocoder not present")

    pcm0 = features_to_audio(model_dir, feats, warmup_frames=0)
    pcm4 = features_to_audio(model_dir, feats, warmup_frames=4)
    pcm_empty = features_to_audio(model_dir, np.zeros((0, 20), dtype=np.float32), warmup_frames=4)
    assert len(pcm0) == len(feats) * 160
    assert len(pcm4) == len(feats) * 160
    assert len(pcm_empty) == 0
    assert np.isfinite(pcm0).all()
    assert np.isfinite(pcm4).all()


def test_js_refine_pivo_features_matches_python():
    from render_student import refine_pivo_features

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")

    rng = np.random.default_rng(42)
    structured = np.zeros((16, 20), dtype=np.float32)
    structured[:, 19] = 0.8
    structured[4, 14] = 1.5
    structured[4, 18] = 2.5
    structured[7:, 1] = 18.0
    structured[7, 8] = 4.0
    structured[10:13, 19] = -0.4
    structured[11, 18] = -1.7

    noisy = rng.normal(0.0, 1.0, size=(40, 20)).astype(np.float32)
    noisy[15:18, 1:13] += 8.0
    noisy[25, 18] = 6.0
    noisy[:, 19] = np.where(np.arange(40) % 7 < 5, 0.5, -0.5).astype(np.float32)

    cases = [
        structured[:3],
        structured,
        noisy,
    ]
    pivo_js = (ROOT / "docs" / "pivo.js").as_uri()
    script = f"""
import {{ registerHooks }} from 'node:module';
registerHooks({{
  resolve(specifier, context, nextResolve) {{
    if (specifier.startsWith('https://')) {{
      return {{ shortCircuit: true, url: 'data:text/javascript,export default {{}};' }};
    }}
    return nextResolve(specifier, context);
  }},
}});
const {{ refinePivoFeatures }} = await import({json.dumps(pivo_js)});
let raw = '';
for await (const chunk of process.stdin) raw += chunk;
const inputs = JSON.parse(raw);
const outputs = inputs.map(([flat, frames]) => Array.from(refinePivoFeatures(new Float32Array(flat), frames)));
process.stdout.write(JSON.stringify(outputs));
"""
    payload = [[c.reshape(-1).tolist(), int(c.shape[0])] for c in cases]
    proc = subprocess.run(
        [node, "--input-type=module", "-e", script],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=True,
    )
    js_outputs = json.loads(proc.stdout)
    for case, js_flat in zip(cases, js_outputs):
        py_out = refine_pivo_features(case)
        js_out = np.asarray(js_flat, dtype=np.float32).reshape(case.shape)
        max_diff = float(np.max(np.abs(js_out - py_out)))
        assert max_diff <= 1e-5, f"JS/Python parity mismatch: max_diff={max_diff}"


def test_sharpen_cepstra_preserves_non_cepstral_and_scales_std():
    from render_student import sharpen_cepstra

    rng = np.random.default_rng(7)
    feats = rng.normal(0.5, 1.2, size=(24, 20)).astype(np.float32)
    original = feats.copy()
    scale = 1.25
    out = sharpen_cepstra(feats, scale=scale)
    np.testing.assert_array_equal(feats, original)
    np.testing.assert_array_equal(out[:, 0], feats[:, 0])
    np.testing.assert_array_equal(out[:, 18:], feats[:, 18:])
    np.testing.assert_allclose(out[:, 1:18].mean(axis=0), feats[:, 1:18].mean(axis=0), atol=1e-5)
    np.testing.assert_allclose(out[:, 1:18].std(axis=0), feats[:, 1:18].std(axis=0) * scale, rtol=1e-5)
    np.testing.assert_array_equal(sharpen_cepstra(feats, scale=1.0), feats)
    np.testing.assert_array_equal(sharpen_cepstra(feats[:1], scale=1.25), feats[:1])
    for bad in (0.0, -0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            sharpen_cepstra(feats, scale=bad)
    with pytest.raises(ValueError):
        sharpen_cepstra(np.zeros((4, 19), dtype=np.float32))


def test_js_sharpen_cepstra_matches_python():
    from render_student import sharpen_cepstra

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")

    rng = np.random.default_rng(123)
    short = rng.normal(0.0, 1.0, size=(1, 20)).astype(np.float32)
    medium = rng.normal(-0.3, 1.5, size=(32, 20)).astype(np.float32)
    cases = [
        (short, 1.15),
        (medium, 1.0),
        (medium, 1.15),
        (medium, 1.35),
    ]
    pivo_js = (ROOT / "docs" / "pivo.js").as_uri()
    script = f"""
import {{ registerHooks }} from 'node:module';
registerHooks({{
  resolve(specifier, context, nextResolve) {{
    if (specifier.startsWith('https://')) {{
      return {{ shortCircuit: true, url: 'data:text/javascript,export default {{}};' }};
    }}
    return nextResolve(specifier, context);
  }},
}});
const {{ sharpenCepstra }} = await import({json.dumps(pivo_js)});
let raw = '';
for await (const chunk of process.stdin) raw += chunk;
const inputs = JSON.parse(raw);
const outputs = inputs.map(([flat, frames, scale]) => Array.from(sharpenCepstra(new Float32Array(flat), frames, scale)));
process.stdout.write(JSON.stringify(outputs));
"""
    payload = [[c.reshape(-1).tolist(), int(c.shape[0]), float(scale)] for c, scale in cases]
    proc = subprocess.run(
        [node, "--input-type=module", "-e", script],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=True,
    )
    js_outputs = json.loads(proc.stdout)
    for (case, scale), js_flat in zip(cases, js_outputs):
        py_out = sharpen_cepstra(case, scale=scale)
        js_out = np.asarray(js_flat, dtype=np.float32).reshape(case.shape)
        max_diff = float(np.max(np.abs(js_out - py_out)))
        assert max_diff <= 1e-5, f"JS/Python sharpenCepstra parity mismatch: max_diff={max_diff}"
