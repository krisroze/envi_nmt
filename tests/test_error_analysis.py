# tests/test_error_analysis.py
import json
import tempfile
import unittest
from pathlib import Path


class TestErrorAnalysis(unittest.TestCase):
    def _write_preds(
        self,
        path: Path,
        experiment: str,
        src: list[str],
        ref: list[str],
        beam_pred: list[str],
        beam_size: int = 4,
    ) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "experiment": experiment,
            "beam_size": beam_size,
            "src": src,
            "ref": ref,
            "beam_pred": beam_pred,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def _make_en_sentence(self, num_words: int, idx: int) -> str:
        return " ".join([f"w{idx}_{i}" for i in range(num_words)])

    def test_length_bucket_boundaries_empty_bucket_and_input_validation(self):
        """
        Spec A2.1-A2.2 & Plan 2:
        - Source lengths 14, 15, 24, 25, 40, 41 -> bucket counts [1, 2, 2, 1]
        - Empty bucket gets count=0 and score=None (JSON null), figure still renders cleanly
        - Validation rejects reordered pairs, missing sentences, and non-K=4 beam_size
        """
        from error_analysis import analyze_predictions

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            lengths = [14, 15, 24, 25, 40, 41]
            src = [self._make_en_sentence(n, idx) for idx, n in enumerate(lengths)]
            ref = [f"đây là câu tham chiếu chuẩn số {idx} rất rõ ràng" for idx in range(len(lengths))]
            bilstm_pred = [f"đây là câu dự đoán số {idx} khá tốt" for idx in range(len(lengths))]
            trans_pred = [f"đây là câu tham chiếu chuẩn số {idx} rất tốt" for idx in range(len(lengths))]
            envit5_pred = list(ref)

            paths = {
                "bilstm": self._write_preds(tmp_dir / "preds_bilstm.json", "seq2seq_lstm_bahdanau_bpe", src, ref, bilstm_pred, 4),
                "transformer": self._write_preds(tmp_dir / "preds_trans.json", "transformer_bpe_20ep", src, ref, trans_pred, 4),
                "envit5": self._write_preds(tmp_dir / "preds_envit5.json", "pretrained_envit5", src, ref, envit5_pred, 4),
            }

            out_dir = tmp_dir / "outputs"
            analyze_predictions(paths, out_dir)

            json_path = out_dir / "error_analysis.json"
            fig_path = out_dir / "fig_error_by_length.png"
            self.assertTrue(json_path.exists())
            self.assertTrue(fig_path.exists())
            self.assertGreater(fig_path.stat().st_size, 1000)

            data = json.loads(json_path.read_text(encoding="utf-8"))
            buckets = data["by_length"]
            self.assertEqual(list(buckets.keys()), ["<15", "15–24", "25–40", ">40"])
            counts = [buckets[k]["num_pairs"] for k in ["<15", "15–24", "25–40", ">40"]]
            self.assertEqual(counts, [1, 2, 2, 1])

            for b_key in ["<15", "15–24", "25–40", ">40"]:
                for sys_key in ("bilstm", "transformer", "envit5"):
                    self.assertIsNotNone(buckets[b_key]["systems"][sys_key]["bleu"])
                    self.assertIsNotNone(buckets[b_key]["systems"][sys_key]["chrfpp"])

            # Empty bucket test: omit >40 (only lengths 14, 15, 25)
            src_no_40 = src[:2] + [src[3]]
            ref_no_40 = ref[:2] + [ref[3]]
            pred_no_40 = trans_pred[:2] + [trans_pred[3]]
            empty_bucket_dir = tmp_dir / "empty_bucket"
            paths_empty_b = {
                "bilstm": self._write_preds(empty_bucket_dir / "b.json", "bilstm", src_no_40, ref_no_40, pred_no_40, 4),
                "transformer": self._write_preds(empty_bucket_dir / "t.json", "trans", src_no_40, ref_no_40, pred_no_40, 4),
                "envit5": self._write_preds(empty_bucket_dir / "e.json", "envit5", src_no_40, ref_no_40, pred_no_40, 4),
            }
            out_empty_b = empty_bucket_dir / "outputs"
            analyze_predictions(paths_empty_b, out_empty_b)
            data_empty_b = json.loads((out_empty_b / "error_analysis.json").read_text(encoding="utf-8"))
            self.assertEqual(data_empty_b["by_length"][">40"]["num_pairs"], 0)
            for sys_key in ("bilstm", "transformer", "envit5"):
                self.assertIsNone(data_empty_b["by_length"][">40"]["systems"][sys_key]["bleu"])
                self.assertIsNone(data_empty_b["by_length"][">40"]["systems"][sys_key]["chrfpp"])
            self.assertTrue((out_empty_b / "fig_error_by_length.png").exists())

            # Validation 1: Reordered pairs (same line count, swapped index 0 and 1)
            reordered_path = self._write_preds(
                tmp_dir / "preds_reordered.json",
                "transformer_reordered",
                [src[1], src[0]] + src[2:],
                [ref[1], ref[0]] + ref[2:],
                [trans_pred[1], trans_pred[0]] + trans_pred[2:],
                4,
            )
            with self.assertRaises(ValueError):
                analyze_predictions({**paths, "transformer": reordered_path}, tmp_dir / "out_err1")

            # Validation 2: Missing sentence
            short_path = self._write_preds(
                tmp_dir / "preds_short.json",
                "envit5_short",
                src[:-1],
                ref[:-1],
                envit5_pred[:-1],
                4,
            )
            with self.assertRaises(ValueError):
                analyze_predictions({**paths, "envit5": short_path}, tmp_dir / "out_err2")

            # Validation 3: Wrong beam size (K=2 instead of K=4)
            bad_beam_path = self._write_preds(
                tmp_dir / "preds_k2.json",
                "bilstm_k2",
                src,
                ref,
                bilstm_pred,
                2,
            )
            with self.assertRaises(ValueError):
                analyze_predictions({**paths, "bilstm": bad_beam_path}, tmp_dir / "out_err3")

    def test_top10_high_and_low_examples_tie_breaking_and_annotation_fields(self):
        """
        Spec A2.3 & Plan 2:
        - 20 sentences cleanly split into two score groups for BiLSTM and Transformer
        - Exact 10 highest and 10 lowest extracted per model
        - Original line_id order breaks ties deterministically
        - Each example carries line_id, src, ref, both predictions, both sentence-BLEUs, and 4 error label fields
        """
        from error_analysis import main as error_main

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src = [f"source sentence number {i} for qualitative check" for i in range(20)]
            ref = [f"khi tôi còn nhỏ tôi yêu quê hương thứ {i} trên hành tinh này" for i in range(20)]

            # BiLSTM: even indices (0, 2, ..., 18) are exact matches (100 BLEU), odd indices are completely wrong (0 BLEU)
            bilstm_pred = [
                ref[i] if (i % 2 == 0) else "hoàn toàn sai lệch chẳng trúng chữ nào"
                for i in range(20)
            ]
            # Transformer: indices 10..19 are exact matches (100 BLEU), indices 0..9 are completely wrong (0 BLEU)
            trans_pred = [
                ref[i] if (i >= 10) else "dịch nhầm hết toàn bộ ngữ nghĩa câu"
                for i in range(20)
            ]
            envit5_pred = list(ref)

            b_path = self._write_preds(tmp_dir / "b.json", "seq2seq_lstm_bahdanau_bpe", src, ref, bilstm_pred, 4)
            t_path = self._write_preds(tmp_dir / "t.json", "transformer_bpe_20ep", src, ref, trans_pred, 4)
            e_path = self._write_preds(tmp_dir / "e.json", "pretrained_envit5", src, ref, envit5_pred, 4)
            out_dir = tmp_dir / "outputs"

            error_main([
                "--bilstm", str(b_path),
                "--transformer", str(t_path),
                "--envit5", str(e_path),
                "--out_dir", str(out_dir),
            ])

            data = json.loads((out_dir / "error_analysis.json").read_text(encoding="utf-8"))
            examples = data["examples"]

            b_high = examples["bilstm"]["highest_10"]
            b_low = examples["bilstm"]["lowest_10"]
            t_high = examples["transformer"]["highest_10"]
            t_low = examples["transformer"]["lowest_10"]

            self.assertEqual(len(b_high), 10)
            self.assertEqual(len(b_low), 10)
            self.assertEqual(len(t_high), 10)
            self.assertEqual(len(t_low), 10)

            # Tie-breaking by original line_id ascending within equal-score groups
            self.assertEqual([row["line_id"] for row in b_high], [0, 2, 4, 6, 8, 10, 12, 14, 16, 18])
            self.assertEqual([row["line_id"] for row in b_low], [1, 3, 5, 7, 9, 11, 13, 15, 17, 19])
            self.assertEqual([row["line_id"] for row in t_high], list(range(10, 20)))
            self.assertEqual([row["line_id"] for row in t_low], list(range(0, 10)))

            # Verify required fields and 4 error label slots on every example
            required_label_keys = {
                "clause_omission",
                "word_repetition",
                "wrong_context",
                "rare_or_proper_noun",
            }
            for row in b_high + b_low + t_high + t_low:
                self.assertIn("line_id", row)
                self.assertIn("src", row)
                self.assertIn("ref", row)
                self.assertIn("bilstm_pred", row)
                self.assertIn("transformer_pred", row)
                self.assertIn("bilstm_sentence_bleu", row)
                self.assertIn("transformer_sentence_bleu", row)
                self.assertEqual(set(row["error_labels"].keys()), required_label_keys)


if __name__ == "__main__":
    unittest.main()

