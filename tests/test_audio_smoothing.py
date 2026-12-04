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


def test_split_sentences_edge_cases():
    from render_student import split_sentences

    assert split_sentences("") == []
    assert split_sentences("   \n\t  ") == []
    assert split_sentences("... ? ! ;") == []
    assert split_sentences("Selamat pagi, apa kabar?") == ["Selamat pagi, apa kabar?"]
    assert split_sentences("Harga Rp 25.000, nilainya 3,14.") == ["Harga Rp 25.000, nilainya 3,14."]
    assert split_sentences("Kalimat satu. Kalimat dua? Kalimat tiga! Kalimat empat; selesai.") == [
        "Kalimat satu.",
        "Kalimat dua?",
        "Kalimat tiga!",
        "Kalimat empat;",
        "selesai.",
    ]
    long_clause = (
        "Sistem dashboard ini menampilkan metrik utama, "
        "mengelola kredensial tenant secara aman, "
        "dan mempercepat workflow deploy ke cloud setiap hari."
    )
    chunks = split_sentences(long_clause, max_words=10)
    assert len(chunks) == 3
    assert chunks[0].endswith(",")
    assert chunks[1].endswith(",")
    assert chunks[2].endswith(".")
    assert all(len(c.split()) <= 10 for c in chunks)
    no_comma = " ".join(f"kata{i}" for i in range(20)) + "."
    assert split_sentences(no_comma, max_words=16) == [no_comma]
    with pytest.raises(ValueError):
        split_sentences("Halo.", max_words=0)


def test_stitch_audio_chunks_fades_pause_and_normalization():
    from render_student import stitch_audio_chunks

    assert len(stitch_audio_chunks([])) == 0
    a = np.ones(400, dtype=np.float32) * 0.5
    b = np.ones(400, dtype=np.float32) * -0.5
    stitched = stitch_audio_chunks([a, b], sample_rate=16000, pause_ms=280, fade_ms=5.0, normalize_peak=0.85)
    assert len(stitched) == 400 + 4480 + 400
    assert stitched[0] == 0.0
    assert abs(stitched[399]) < 1e-6
    assert np.all(stitched[400:4880] == 0.0)
    assert stitched[4880] == 0.0
    assert abs(stitched[-1]) < 1e-6
    assert np.isclose(np.max(np.abs(stitched)), 0.85, atol=1e-5)
    assert np.max(np.abs(stitched)) < 1.0


def test_js_split_sentences_and_stitch_matches_python():
    from render_student import split_sentences, stitch_audio_chunks

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")

    text_cases = [
        ("", 16),
        ("... ! ?", 16),
        ("Selamat pagi.", 16),
        ("Halo! Apa kabar? Baik; terima kasih.", 16),
        (
            "Desain dashboard monokrom ini menampilkan metrik utama, "
            "mengelola kredensial tenant dengan hierarki jelas, "
            "serta mempercepat workflow deploy ke cloud.",
            10,
        ),
        ("Harga Rp 25.000 dan 3,14 selesai.", 16),
    ]
    rng = np.random.default_rng(99)
    c1 = rng.normal(0.0, 0.4, size=320).astype(np.float32)
    c2 = rng.normal(0.0, 0.8, size=480).astype(np.float32)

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
const {{ splitSentences, stitchAudioChunks }} = await import({json.dumps(pivo_js)});
let raw = '';
for await (const chunk of process.stdin) raw += chunk;
const data = JSON.parse(raw);
const splits = data.textCases.map(([t, mw]) => splitSentences(t, mw));
const stitched = Array.from(stitchAudioChunks(
  data.chunks.map((arr) => new Float32Array(arr)),
  {{ sampleRate: 16000, pauseMs: 280, fadeMs: 5, normalizePeak: 0.85 }},
));
process.stdout.write(JSON.stringify({{ splits, stitched }}));
"""
    payload = {"textCases": text_cases, "chunks": [c1.tolist(), c2.tolist()]}
    proc = subprocess.run(
        [node, "--input-type=module", "-e", script],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=True,
    )
    js_res = json.loads(proc.stdout)
    for (text, max_words), js_split in zip(text_cases, js_res["splits"]):
        assert js_split == split_sentences(text, max_words=max_words), (text, max_words)

    py_stitched = stitch_audio_chunks([c1, c2], sample_rate=16000, pause_ms=280, fade_ms=5.0, normalize_peak=0.85)
    js_stitched = np.asarray(js_res["stitched"], dtype=np.float32)
    assert js_stitched.shape == py_stitched.shape
    assert float(np.max(np.abs(js_stitched - py_stitched))) <= 1e-5


def test_master_voiceover_16k_dsp():
    from render_student import master_voiceover_16k

    assert len(master_voiceover_16k(np.zeros(0, dtype=np.float32))) == 0
    silent = master_voiceover_16k(np.zeros(1600, dtype=np.float32))
    assert np.isfinite(silent).all()
    assert not np.any(silent)

    sr = 16000
    t = np.arange(sr, dtype=np.float64) / sr
    # Mix DC + 35 Hz rumble + 1000 Hz reference + 3000 Hz presence + hot transient.
    sig = (
        0.5
        + 0.4 * np.sin(2 * np.pi * 35 * t)
        + 0.3 * np.sin(2 * np.pi * 1000 * t)
        + 0.3 * np.sin(2 * np.pi * 3000 * t)
    ).astype(np.float32)
    out = master_voiceover_16k(sig, sample_rate=sr, target_peak=0.85)
    assert out.shape == sig.shape
    assert out.dtype == np.float32
    assert np.isfinite(out).all()
    peak = float(np.max(np.abs(out)))
    assert 0.84 <= peak <= 0.855
    assert int(np.sum(np.abs(out) >= 1.0)) == 0

    # Measure steady-state second half to avoid initial filter transient.
    steady = out[sr // 2:]
    freqs = np.fft.rfftfreq(len(steady), 1.0 / sr)
    spec = np.abs(np.fft.rfft(steady))
    dc_mag = spec[0]
    mag_35 = spec[np.argmin(np.abs(freqs - 35))]
    mag_1000 = spec[np.argmin(np.abs(freqs - 1000))]
    mag_3000 = spec[np.argmin(np.abs(freqs - 3000))]
    assert dc_mag < mag_1000 * 0.02
    assert mag_35 < mag_1000 * 0.35
    assert mag_3000 > mag_1000 * 1.15
