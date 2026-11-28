# tests/test_beam_sweep.py
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from configs import NMTConfig
from dataset import build_dataloaders
from engine import NMTTrainer
from train import build_model, main as train_main


class TestBeamSweep(unittest.TestCase):
    def _stage_tiny_corpus(self, raw_dir: Path) -> None:
        raw_dir.mkdir(parents=True, exist_ok=True)
        train_en = [
            "when i was little i thought my country was the best",
            "we can learn machine translation step by step today",
            "natural language processing helps people communicate clearly",
            "deep learning models translate english sentences into vietnamese",
            "when i was little i loved reading books every morning",
            "we can build neural networks with attention mechanisms",
        ]
        train_vi = [
            "khi tôi còn nhỏ tôi nghĩ đất nước mình tuyệt nhất",
            "chúng ta có thể học dịch máy từng bước hôm nay",
            "xử lý ngôn ngữ tự nhiên giúp mọi người giao tiếp rõ ràng",
            "mô hình học sâu dịch câu tiếng anh sang tiếng việt",
            "khi tôi còn nhỏ tôi thích đọc sách mỗi sáng",
            "chúng ta có thể xây mạng nơ ron với cơ chế chú ý",
        ]
        val_en = [
            "when i was little",
            "we can learn today",
        ]
        val_vi = [
            "khi tôi còn nhỏ",
            "chúng ta có thể học hôm nay",
        ]
        test_en = [
            "when i was little i loved books",
            "deep learning models translate sentences",
            "we can communicate clearly today",
        ]
        test_vi = [
            "khi tôi còn nhỏ tôi thích sách",
            "mô hình học sâu dịch câu",
            "chúng ta có thể giao tiếp rõ ràng hôm nay",
        ]
        for name, lines in [
            ("train.en", train_en),
            ("train.vi", train_vi),
            ("tst2012.en", val_en),
            ("tst2012.vi", val_vi),
            ("tst2013.en", test_en),
            ("tst2013.vi", test_vi),
        ]:
            (raw_dir / name).write_text("\n".join(lines) + "\n", encoding="utf-8")

    def test_missing_checkpoint_exits_early_before_eval(self):
        """
        Spec A3.1 & Plan 3:
        - Missing checkpoint causes --eval_only (and --eval_only --beam_sweep) to exit with error BEFORE evaluating
        """
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            self._stage_tiny_corpus(tmp_root / "data" / "raw")

            with patch.object(NMTTrainer, "evaluate_bleu") as mock_eval:
                with self.assertRaises(SystemExit) as ctx:
                    train_main([
                        "--root_dir", str(tmp_root),
                        "--model_type", "transformer",
                        "--tokenizer_type", "bpe",
                        "--d_model", "32",
                        "--n_heads", "4",
                        "--num_layers", "1",
                        "--d_ff", "64",
                        "--batch_size", "2",
                        "--eval_only",
                        "--beam_sweep",
                        "--exp_tag", "nonexistent_exp",
                        "--no_tensorboard",
                    ])
                self.assertNotEqual(ctx.exception.code, 0)
                mock_eval.assert_not_called()

            # Plain --eval_only without --beam_sweep also refuses to evaluate random weights
            with patch.object(NMTTrainer, "evaluate_bleu") as mock_eval2:
                with self.assertRaises(SystemExit) as ctx2:
                    train_main([
                        "--root_dir", str(tmp_root),
                        "--model_type", "transformer",
                        "--tokenizer_type", "bpe",
                        "--eval_only",
                        "--exp_tag", "nonexistent_exp",
                        "--no_tensorboard",
                    ])
                self.assertNotEqual(ctx2.exception.code, 0)
                mock_eval2.assert_not_called()

    def test_beam_sweep_runs_1_2_4_8_loads_ckpt_once_and_preserves_baseline_files(self):
        """
        Spec A3.1-A3.3 & Plan 3:
        - Tiny CPU Transformer checkpoint saved at epoch 7
        - --eval_only --beam_sweep loads checkpoint once and runs beam search for K=1, 2, 4, 8 in order
        - Writes outputs/beam_sweep_<exp_tag>.json with checkpoint_epoch, device, num_sentences, K, bleu, beam_time_sec
        - Existing outputs/metrics_<exp_tag>.json and outputs/preds_<exp_tag>.json remain completely untouched
        """
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            self._stage_tiny_corpus(tmp_root / "data" / "raw")
            exp_tag = "tiny_bpe_test"

            cfg = NMTConfig(
                root_dir=tmp_root,
                model_type="transformer",
                tokenizer_type="bpe",
                src_vocab_size=120,
                trg_vocab_size=120,
                min_freq=1,
                max_seq_len=16,
                d_model=32,
                n_heads=4,
                num_layers=1,
                d_ff=64,
                batch_size=2,
                use_tensorboard=False,
                use_wandb=False,
            )
            torch.manual_seed(cfg.seed)
            _, _, _, src_tok, trg_tok = build_dataloaders(cfg)
            model = build_model(cfg, src_tok.vocab_size, trg_tok.vocab_size)
            trainer = NMTTrainer(model, cfg, src_tok, trg_tok, exp_tag=exp_tag)
            ckpt_path = trainer.save_checkpoint(f"{exp_tag}_best.pt", epoch=7, val_bleu=12.34)
            self.assertTrue(ckpt_path.exists())

            # Create pre-existing baseline metrics & preds files to verify they are NOT overwritten
            out_dir = tmp_root / "outputs"
            out_dir.mkdir(parents=True, exist_ok=True)
            metrics_file = out_dir / f"metrics_{exp_tag}.json"
            preds_file = out_dir / f"preds_{exp_tag}.json"
            sentinel_metrics = '{"sentinel": "keep_metrics_intact"}'
            sentinel_preds = '{"sentinel": "keep_preds_intact"}'
            metrics_file.write_text(sentinel_metrics, encoding="utf-8")
            preds_file.write_text(sentinel_preds, encoding="utf-8")

            recorded_calls = []
            orig_eval_bleu = NMTTrainer.evaluate_bleu
            orig_load_ckpt = NMTTrainer.load_checkpoint
            load_calls = []

            def spy_eval_bleu(self_trainer, data_loader, decode_method="greedy", beam_size=4, max_len=None):
                recorded_calls.append((decode_method, beam_size))
                return orig_eval_bleu(
                    self_trainer,
                    data_loader,
                    decode_method=decode_method,
                    beam_size=beam_size,
                    max_len=12,
                )

            def spy_load_ckpt(self_trainer, path):
                load_calls.append(Path(path).name)
                return orig_load_ckpt(self_trainer, path)

            with patch.object(NMTTrainer, "evaluate_bleu", spy_eval_bleu), \
                 patch.object(NMTTrainer, "load_checkpoint", spy_load_ckpt):
                train_main([
                    "--root_dir", str(tmp_root),
                    "--model_type", "transformer",
                    "--tokenizer_type", "bpe",
                    "--d_model", "32",
                    "--n_heads", "4",
                    "--num_layers", "1",
                    "--d_ff", "64",
                    "--batch_size", "2",
                    "--eval_only",
                    "--beam_sweep",
                    "--exp_tag", exp_tag,
                    "--no_tensorboard",
                ])

            # Checkpoint loaded exactly once
            self.assertEqual(load_calls, [f"{exp_tag}_best.pt"])

            # All 4 beam widths ran through decode_method="beam" in exact order 1, 2, 4, 8
            self.assertEqual(
                recorded_calls,
                [("beam", 1), ("beam", 2), ("beam", 4), ("beam", 8)],
            )

            # Baseline files untouched
            self.assertEqual(metrics_file.read_text(encoding="utf-8"), sentinel_metrics)
            self.assertEqual(preds_file.read_text(encoding="utf-8"), sentinel_preds)

            # Sweep JSON created and schema verified
            sweep_path = out_dir / f"beam_sweep_{exp_tag}.json"
            self.assertTrue(sweep_path.exists())
            sweep_data = json.loads(sweep_path.read_text(encoding="utf-8"))
            self.assertEqual(sweep_data["experiment"], exp_tag)
            self.assertEqual(sweep_data["checkpoint_epoch"], 7)
            self.assertEqual(sweep_data["num_sentences"], 3)
            self.assertIn("device", sweep_data)
            self.assertIn("timing_scope", sweep_data)
            self.assertEqual([r["beam_size"] for r in sweep_data["results"]], [1, 2, 4, 8])
            for row in sweep_data["results"]:
                self.assertEqual(row["decode_method"], "beam")
                self.assertEqual(row["num_sentences"], 3)
                self.assertIsInstance(row["bleu"], float)
                self.assertGreaterEqual(row["beam_time_sec"], 0.0)


if __name__ == "__main__":
    unittest.main()

