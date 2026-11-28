# tests/test_eda_iwslt15.py
import json
import tempfile
import unicodedata
import unittest
from pathlib import Path

from configs import NMTConfig
from dataset import clean_text, prepare_parallel_corpus


class TestEdaIwslt15(unittest.TestCase):
    def _make_cfg(self, tmp_root: Path, min_freq: int = 1) -> NMTConfig:
        return NMTConfig(
            root_dir=tmp_root,
            raw_data_dir=tmp_root / "data" / "raw",
            processed_data_dir=tmp_root / "data" / "processed",
            checkpoint_dir=tmp_root / "checkpoints",
            log_dir=tmp_root / "runs",
            src_vocab_size=200,
            trg_vocab_size=200,
            min_freq=min_freq,
            use_tensorboard=False,
            use_wandb=False,
        )

    def _write_lines(self, path: Path, lines: list[str]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        content = ("\n".join(lines) + "\n") if lines else ""
        path.write_text(content, encoding="utf-8")

    def test_clean_rules_train_filter_eval_preservation_and_mismatch_split_error(self):
        """
        Spec A1.2 & Plan 1:
        - Composed/decomposed Unicode -> NFC
        - HTML entities unescaped
        - Train filters empty lines and sentences > 100 words
        - Validation/Test preserve order and line count (including empty lines & >100 words)
        - Mismatched raw EN-VI line counts raise ValueError naming the split
        """
        from eda_iwslt15 import collect_eda, format_eda_table

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            cfg = self._make_cfg(tmp_root, min_freq=1)

            # Decomposed Vietnamese string ("Tiếng Việt") + HTML entity
            decomposed_vi = unicodedata.normalize("NFD", "Tiếng Việt")
            self.assertFalse(unicodedata.is_normalized("NFC", decomposed_vi))
            cleaned_sample = clean_text(f"  {decomposed_vi} &amp; &apos;AI&apos;  ")
            self.assertTrue(unicodedata.is_normalized("NFC", cleaned_sample))
            self.assertEqual(cleaned_sample, "Tiếng Việt & 'AI'")

            long_101_en = " ".join(["word"] * 101)
            long_101_vi = " ".join(["từ"] * 101)

            # Train: 4 raw pairs -> 2 valid kept, 1 empty filtered, 1 >100 words filtered
            train_en = [
                "hello &amp; world",
                "",
                long_101_en,
                "good morning vietnam",
            ]
            train_vi = [
                f"xin cha\u0300o {decomposed_vi}",
                "dòng này bị lọc vì câu nguồn trống",
                long_101_vi,
                "chào buổi sáng việt nam",
            ]

            # Validation (tst2012): 3 pairs including an empty pair and >100 words -> ALL 3 kept in order
            val_en = [
                "first &quot;val&quot; sentence",
                "",
                long_101_en,
            ]
            val_vi = [
                f"câu một {decomposed_vi}",
                "",
                long_101_vi,
            ]

            # Test (tst2013): 2 pairs -> ALL 2 kept in order
            test_en = [
                "hello unknownword",
                "good morning",
            ]
            test_vi = [
                "xin chào từlạ",
                "chào buổi sáng",
            ]

            self._write_lines(cfg.raw_data_dir / "train.en", train_en)
            self._write_lines(cfg.raw_data_dir / "train.vi", train_vi)
            self._write_lines(cfg.raw_data_dir / "tst2012.en", val_en)
            self._write_lines(cfg.raw_data_dir / "tst2012.vi", val_vi)
            self._write_lines(cfg.raw_data_dir / "tst2013.en", test_en)
            self._write_lines(cfg.raw_data_dir / "tst2013.vi", test_vi)

            report = collect_eda(cfg, allow_download=False)

            # Train counts: 4 -> 2 (filtered = 2)
            self.assertEqual(report["splits"]["train"]["num_pairs_before"], 4)
            self.assertEqual(report["splits"]["train"]["num_pairs_after"], 2)
            self.assertEqual(report["splits"]["train"]["num_pairs_filtered"], 2)

            # Eval counts preserved: tst2012 stays 3, tst2013 stays 2
            self.assertEqual(report["splits"]["tst2012"]["num_pairs_before"], 3)
            self.assertEqual(report["splits"]["tst2012"]["num_pairs_after"], 3)
            self.assertEqual(report["splits"]["tst2012"]["num_pairs_filtered"], 0)
            self.assertEqual(report["splits"]["tst2013"]["num_pairs_before"], 2)
            self.assertEqual(report["splits"]["tst2013"]["num_pairs_after"], 2)
            self.assertEqual(report["splits"]["tst2013"]["num_pairs_filtered"], 0)

            # Verify cleaned tst2012 order & NFC normalization on disk
            clean_val_en = (cfg.processed_data_dir / "tst2012.clean.en").read_text(encoding="utf-8").splitlines()
            clean_val_vi = (cfg.processed_data_dir / "tst2012.clean.vi").read_text(encoding="utf-8").splitlines()
            self.assertEqual(clean_val_en, ['first "val" sentence', "", long_101_en])
            self.assertEqual(clean_val_vi, ["câu một Tiếng Việt", "", long_101_vi])
            for line in clean_val_vi:
                self.assertTrue(unicodedata.is_normalized("NFC", line))

            # Verify console table matches JSON metrics
            table_str = format_eda_table(report)
            self.assertIn("train", table_str)
            self.assertIn("tst2012", table_str)
            self.assertIn("tst2013", table_str)

            # Now introduce line-count mismatch in tst2012 and verify split name is reported
            with tempfile.TemporaryDirectory() as bad_tmp:
                bad_cfg = self._make_cfg(Path(bad_tmp), min_freq=1)
                self._write_lines(bad_cfg.raw_data_dir / "train.en", ["a b"])
                self._write_lines(bad_cfg.raw_data_dir / "train.vi", ["c d"])
                self._write_lines(bad_cfg.raw_data_dir / "tst2012.en", ["x", "y", "z"])
                self._write_lines(bad_cfg.raw_data_dir / "tst2012.vi", ["m", "n"])
                self._write_lines(bad_cfg.raw_data_dir / "tst2013.en", ["p"])
                self._write_lines(bad_cfg.raw_data_dir / "tst2013.vi", ["q"])

                with self.assertRaises(ValueError) as ctx:
                    collect_eda(bad_cfg, allow_download=False)
                self.assertIn("tst2012", str(ctx.exception))

                # Direct prepare_parallel_corpus also catches mismatch and names the split
                with self.assertRaises(ValueError) as ctx2:
                    prepare_parallel_corpus(
                        bad_cfg.raw_data_dir / "tst2012.en",
                        bad_cfg.raw_data_dir / "tst2012.vi",
                        bad_cfg.processed_data_dir / "tst2012.clean.en",
                        bad_cfg.processed_data_dir / "tst2012.clean.vi",
                        is_train=False,
                    )
                self.assertIn("tst2012", str(ctx2.exception))

    def test_word_oov_half_rate_no_test_leakage_all_six_measurements_and_zero_denom(self):
        """
        Spec A1.4 & Plan 1:
        - Word-level fixture with 1 OOV token out of 2 test tokens -> rate = 0.5 (50.0%)
        - Test tokens never leak into tokenizer vocabulary
        - All 3 tokenizers (word, bpe, sentencepiece) x 2 languages (en, vi) = 6 OOV measurements
        - Zero-denominator case outputs None (JSON null)
        """
        from dataset import UnifiedTokenizer
        from eda_iwslt15 import collect_eda, compute_oov_stats, main as eda_main

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            cfg = self._make_cfg(tmp_root, min_freq=2)

            # Repeat known tokens >= min_freq=2 in train so WordLevel keeps them
            train_en = [
                "alpha beta gamma delta",
                "alpha beta gamma delta",
                "epsilon zeta eta theta",
                "epsilon zeta eta theta",
            ]
            train_vi = [
                "một hai ba bốn",
                "một hai ba bốn",
                "năm sáu bảy tám",
                "năm sáu bảy tám",
            ]
            val_en = ["alpha beta"]
            val_vi = ["một hai"]
            # Test has exactly 2 tokens on EN ("alpha" known, "neverseen" OOV -> 1/2)
            # and 2 tokens on VI ("một" known, "chưagặp" OOV -> 1/2)
            test_en = ["alpha neverseen"]
            test_vi = ["một chưagặp"]

            self._write_lines(cfg.raw_data_dir / "train.en", train_en)
            self._write_lines(cfg.raw_data_dir / "train.vi", train_vi)
            self._write_lines(cfg.raw_data_dir / "tst2012.en", val_en)
            self._write_lines(cfg.raw_data_dir / "tst2012.vi", val_vi)
            self._write_lines(cfg.raw_data_dir / "tst2013.en", test_en)
            self._write_lines(cfg.raw_data_dir / "tst2013.vi", test_vi)

            out_json = tmp_root / "outputs" / "eda_iwslt15.json"
            eda_main(["--root_dir", str(tmp_root), "--out", str(out_json), "--no_download"])

            self.assertTrue(out_json.exists())
            saved = json.loads(out_json.read_text(encoding="utf-8"))

            oov = saved["oov_tst2013"]
            self.assertEqual(set(oov.keys()), {"word", "bpe", "sentencepiece"})
            for tok_name in ("word", "bpe", "sentencepiece"):
                self.assertEqual(set(oov[tok_name].keys()), {"en", "vi"})

            # Word-level exact 1/2 OOV check (encoded with add_special_tokens=False -> 2 tokens, not 4)
            word_en = oov["word"]["en"]
            self.assertEqual(word_en["unk_count"], 1)
            self.assertEqual(word_en["total_tokens"], 2)
            self.assertAlmostEqual(word_en["oov_rate"], 0.5)
            self.assertAlmostEqual(word_en["oov_pct"], 50.0)

            word_vi = oov["word"]["vi"]
            self.assertEqual(word_vi["unk_count"], 1)
            self.assertEqual(word_vi["total_tokens"], 2)
            self.assertAlmostEqual(word_vi["oov_rate"], 0.5)
            self.assertAlmostEqual(word_vi["oov_pct"], 50.0)

            # Confirm test vocabulary did NOT leak into trained word tokenizer
            word_tok = UnifiedTokenizer(
                NMTConfig(
                    root_dir=tmp_root,
                    tokenizer_type="word",
                    use_tensorboard=False,
                ),
                lang="en",
            )
            word_tok.train_or_load(cfg.processed_data_dir / "train.clean.en", vocab_size=200)
            self.assertIsNone(word_tok.tokenizer.token_to_id("neverseen"))

            # Zero-denominator check -> None (serializes to null in JSON)
            empty_oov = compute_oov_stats(word_tok, ["", "   "])
            self.assertEqual(empty_oov["unk_count"], 0)
            self.assertEqual(empty_oov["total_tokens"], 0)
            self.assertIsNone(empty_oov["oov_rate"])
            self.assertIsNone(empty_oov["oov_pct"])
            self.assertIn('"oov_rate": null', json.dumps(empty_oov))


if __name__ == "__main__":
    unittest.main()

