"""Unit tests for Path B wide PiVo acoustic model (width=192, decoder_layers=4)
and backward compatibility with the 1.4M (width=96, decoder_layers=2) model.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src_id"))
sys.path.insert(0, str(ROOT / "experiments"))

import acoustic  # noqa: E402
import export_onnx  # noqa: E402
import train as T  # noqa: E402
import verify_onnx_release  # noqa: E402

SAMPLE_TOKENS = {
    "id": [1, 25, 40, 19, 34, 20, 34, 27, 3, 23, 34, 15, 64, 4, 2],
    "en": [1, 16, 40, 19, 68, 5, 3, 29, 68, 4, 2],
}
VOCODER_PARAMS = 816_597


def _make_model(width: int, decoder_layers: int, seed: int = 7) -> acoustic.PiVoAcoustic:
    torch.manual_seed(seed)
    model = acoustic.PiVoAcoustic(
        config={
            "width": width,
            "ff_width": 2 * width,
            "decoder_layers": decoder_layers,
            "vocab_size": 128,
            "num_voices": 2,
            "num_langs": 0,
            "dropout": 0.0,
        },
        num_voices=2,
    ).eval()
    return model


class TestWideAcousticModel(unittest.TestCase):
    def test_wide_model_builds_and_param_count_in_range(self):
        model = _make_model(width=192, decoder_layers=4)
        self.assertEqual(model.config["width"], 192)
        self.assertEqual(model.config["ff_width"], 384)
        self.assertEqual(model.config["decoder_layers"], 4)
        self.assertEqual(len(model.decoder), 4)

        acoustic_params = sum(p.numel() for p in model.parameters())
        total_params = acoustic_params + VOCODER_PARAMS
        self.assertGreaterEqual(total_params, 3_000_000)
        self.assertLessEqual(total_params, 4_500_000)

        tokens = torch.tensor([SAMPLE_TOKENS["id"]], dtype=torch.long)
        voices = torch.tensor([0], dtype=torch.long)
        lengths = torch.tensor([tokens.shape[1]], dtype=torch.long)
        durations = torch.full_like(tokens, 3)
        frame_lengths = durations.sum(dim=1)
        with torch.no_grad():
            pred, logd = model(tokens, voices, lengths, durations, frame_lengths)
        self.assertEqual(tuple(pred.shape), (1, int(frame_lengths.item()), 20))
        self.assertEqual(tuple(logd.shape), (1, tokens.shape[1]))
        self.assertTrue(torch.isfinite(pred).all())
        self.assertTrue(torch.isfinite(logd).all())

    def test_wide_onnx_export_parity_and_verify_reader(self):
        import onnxruntime as ort

        model = _make_model(width=192, decoder_layers=4)
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "wide_model"
            onnx_dir = model_dir / "onnx"
            onnx_dir.mkdir(parents=True)

            export_onnx.export(model, onnx_dir)
            enc_path = onnx_dir / "encoder.onnx"
            dec_path = onnx_dir / "decoder.onnx"
            self.assertTrue(enc_path.exists())
            self.assertTrue(dec_path.exists())

            dec_sess = ort.InferenceSession(str(dec_path), providers=["CPUExecutionProvider"])
            expected_caches = [
                "key0", "value0", "key1", "value1", "key2", "value2", "key3", "value3"
            ]
            self.assertEqual(
                [inp.name for inp in dec_sess.get_inputs()],
                ["expanded", "position", *expected_caches],
            )
            self.assertEqual(
                [out.name for out in dec_sess.get_outputs()],
                ["features", *(f"{n}_out" for n in expected_caches)],
            )

            worst = export_onnx.check(model, onnx_dir, SAMPLE_TOKENS, [0, 1], tol=2e-4)
            self.assertLessEqual(max(worst.values()), 2e-4)

            meta = {
                "config": dict(model.config),
                "cache_names": expected_caches,
            }
            (onnx_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
            feats = verify_onnx_release.onnx_features(model_dir, SAMPLE_TOKENS["id"], voice=0, speed=1.0)
            self.assertEqual(feats.ndim, 2)
            self.assertEqual(feats.shape[1], 20)
            self.assertTrue(np.isfinite(feats).all())

            # Also verify fallback when metadata.json omits cache_names and only provides decoder_layers
            (onnx_dir / "metadata.json").write_text(
                json.dumps({"config": dict(model.config)}), encoding="utf-8"
            )
            feats_fallback = verify_onnx_release.onnx_features(
                model_dir, SAMPLE_TOKENS["id"], voice=0, speed=1.0
            )
            np.testing.assert_allclose(feats_fallback, feats, rtol=0, atol=0)

    def test_baseline_96_2layer_onnx_contract_and_parity(self):
        import onnxruntime as ort

        model = _make_model(width=96, decoder_layers=2)
        with tempfile.TemporaryDirectory() as tmp:
            onnx_dir = Path(tmp) / "onnx"
            onnx_dir.mkdir(parents=True)

            export_onnx.export(model, onnx_dir)
            dec_sess = ort.InferenceSession(
                str(onnx_dir / "decoder.onnx"), providers=["CPUExecutionProvider"]
            )
            expected_caches = ["key0", "value0", "key1", "value1"]
            self.assertEqual(
                [inp.name for inp in dec_sess.get_inputs()],
                ["expanded", "position", *expected_caches],
            )
            self.assertEqual(
                [out.name for out in dec_sess.get_outputs()],
                ["features", *(f"{n}_out" for n in expected_caches)],
            )

            worst = export_onnx.check(model, onnx_dir, SAMPLE_TOKENS, [0, 1], tol=2e-4)
            self.assertLessEqual(max(worst.values()), 2e-4)

    def test_train_cli_and_checkpoint_roundtrip_decoder_layers(self):
        with tempfile.TemporaryDirectory() as tmp:
            feat_path = os.path.join(tmp, "u0.npy")
            np.save(feat_path, np.ones((6, T.FEATURE_DIM), dtype=np.float32))
            val_path = os.path.join(tmp, "v0.npy")
            np.save(val_path, np.ones((6, T.FEATURE_DIM), dtype=np.float32))
            train_rows = [{
                "id": "u0", "tokens": [1, 12, 2], "durations": [2, 2, 2],
                "features_path": "u0.npy", "voice_id": 0, "split": "train",
            }]
            val_rows = [{
                "id": "v0", "tokens": [1, 12, 2], "durations": [2, 2, 2],
                "features_path": "v0.npy", "voice_id": 1, "split": "val",
            }]
            data_path = os.path.join(tmp, "data.jsonl")
            with open(data_path, "w", encoding="utf-8") as fh:
                for row in train_rows + val_rows:
                    fh.write(json.dumps(row) + "\n")

            args = T.parse_args([
                "--data", data_path, "--out", os.path.join(tmp, "run"),
                "--from-scratch", "--width", "192", "--decoder-layers", "4",
            ])
            self.assertEqual(args.width, 192)
            self.assertEqual(args.decoder_layers, 4)

            model = T.build_model(args, train_rows, val_rows)
            self.assertEqual(model.config["width"], 192)
            self.assertEqual(model.config["decoder_layers"], 4)
            self.assertEqual(len(model.decoder), 4)

            ckpt_path = os.path.join(tmp, "wide.pt")
            opt = T.create_optimizer(model, args)
            T.save_checkpoint(ckpt_path, model, opt, step=1, epoch=0, best=1.0, args=args)

            init_args = T.parse_args([
                "--data", data_path, "--out", os.path.join(tmp, "run_init"),
                "--init-ckpt", ckpt_path,
            ])
            init_model = T.build_model(init_args, train_rows, val_rows)
            self.assertEqual(init_model.config["width"], 192)
            self.assertEqual(init_model.config["decoder_layers"], 4)

            resume_args = T.parse_args([
                "--data", data_path, "--out", os.path.join(tmp, "run_resume"),
                "--resume", ckpt_path,
            ])
            resume_model = T.build_model(resume_args, train_rows, val_rows)
            self.assertEqual(resume_model.config["width"], 192)
            self.assertEqual(resume_model.config["decoder_layers"], 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
