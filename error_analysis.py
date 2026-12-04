# error_analysis.py
import argparse
import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sacrebleu
from sacrebleu.metrics import BLEU, CHRF

from configs import NMTConfig

SYSTEM_KEYS: Tuple[str, ...] = ("bilstm", "transformer", "envit5")
SYSTEM_LABELS: Dict[str, str] = {
    "bilstm": "BiLSTM + Attention",
    "transformer": "Transformer",
    "envit5": "Pretrained EnViT5",
}
SYSTEM_STYLES: Dict[str, Dict[str, Any]] = {
    "bilstm": {"color": "#d95f02", "marker": "o"},
    "transformer": {"color": "#1b9e77", "marker": "s"},
    "envit5": {"color": "#7570b3", "marker": "^"},
}
LENGTH_BUCKETS: Tuple[Tuple[str, int, Optional[int]], ...] = (
    ("<15", 0, 14),
    ("15–24", 15, 24),
    ("25–40", 25, 40),
    (">40", 41, None),
)
ERROR_TAXONOMY: Dict[str, str] = {
    "clause_omission": "Bỏ sót vế câu",
    "word_repetition": "Lặp từ",
    "wrong_context": "Dịch sai ngữ cảnh",
    "rare_or_proper_noun": "Từ hiếm / tên riêng",
}


def assign_length_bucket(src_text: str) -> str:
    """Assigns source sentence to whitespace word-count bucket (<15, 15–24, 25–40, >40)."""
    word_count = len(src_text.split())
    if word_count < 15:
        return "<15"
    if word_count <= 24:
        return "15–24"
    if word_count <= 40:
        return "25–40"
    return ">40"


def _default_error_labels() -> Dict[str, bool]:
    return {key: False for key in ERROR_TAXONOMY}


def load_and_validate_predictions(
    paths: Dict[str, Path],
    expected_beam_size: int = 4,
) -> Dict[str, Dict[str, Any]]:
    """
    Loads prediction JSONs for bilstm, transformer, and envit5, validating:
      1. Presence of required schema keys (experiment, src, ref, beam_pred, beam_size)
      2. Equal non-empty list lengths within each file
      3. Standardized beam width (default K=4)
      4. Exact sentence-by-sentence alignment of (src, ref) across all three systems
    """
    missing_systems = [k for k in SYSTEM_KEYS if k not in paths]
    if missing_systems:
        raise ValueError(f"Missing required system paths: {missing_systems}")

    loaded: Dict[str, Dict[str, Any]] = {}
    required_fields = {"experiment", "src", "ref", "beam_pred", "beam_size"}

    for sys_key in SYSTEM_KEYS:
        p = Path(paths[sys_key])
        if not p.exists():
            raise FileNotFoundError(f"Prediction file for '{sys_key}' not found: {p}")

        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)

        missing_keys = required_fields - set(data.keys())
        if missing_keys:
            raise ValueError(
                f"System '{sys_key}' ({p.name}) missing required fields: {sorted(missing_keys)}"
            )

        src = data["src"]
        ref = data["ref"]
        beam_pred = data["beam_pred"]
        if not (isinstance(src, list) and isinstance(ref, list) and isinstance(beam_pred, list)):
            raise ValueError(f"System '{sys_key}' ({p.name}) src/ref/beam_pred must be lists.")

        if len(src) == 0:
            raise ValueError(f"System '{sys_key}' ({p.name}) contains 0 sentences.")

        if not (len(src) == len(ref) == len(beam_pred)):
            raise ValueError(
                f"Internal length mismatch in '{sys_key}' ({p.name}): "
                f"len(src)={len(src)}, len(ref)={len(ref)}, len(beam_pred)={len(beam_pred)}"
            )

        if data["beam_size"] != expected_beam_size:
            raise ValueError(
                f"Beam width mismatch in '{sys_key}' ({p.name}): "
                f"beam_size={data['beam_size']}, expected K={expected_beam_size}"
            )

        loaded[sys_key] = data

    base_key = SYSTEM_KEYS[0]
    base_src = loaded[base_key]["src"]
    base_ref = loaded[base_key]["ref"]

    for sys_key in SYSTEM_KEYS[1:]:
        cur_src = loaded[sys_key]["src"]
        cur_ref = loaded[sys_key]["ref"]
        if len(cur_src) != len(base_src):
            raise ValueError(
                f"Sentence count mismatch between '{base_key}' ({len(base_src)}) "
                f"and '{sys_key}' ({len(cur_src)})."
            )

        for idx, ((s0, r0), (s1, r1)) in enumerate(
            zip(zip(base_src, base_ref), zip(cur_src, cur_ref))
        ):
            if s0 != s1 or r0 != r1:
                raise ValueError(
                    f"Source/reference alignment mismatch at line_id={idx} "
                    f"between '{base_key}' and '{sys_key}'."
                )

    return loaded


def plot_error_by_length(report: Dict[str, Any], save_path: Path) -> None:
    """
    Plots two side-by-side line charts (Corpus BLEU and chrF++) across length buckets.
    Empty buckets (score=None) are rendered with NaN gaps on the curves.
    """
    bucket_keys = [b[0] for b in LENGTH_BUCKETS]
    x = np.arange(len(bucket_keys))
    tick_labels = [
        f"{b_key}\n(n={report['by_length'][b_key]['num_pairs']})"
        for b_key in bucket_keys
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.0), dpi=200)
    metric_specs = [
        ("bleu", "Corpus BLEU", "Corpus BLEU by Source Sentence Length"),
        ("chrfpp", "Corpus chrF++ (word_order=2)", "Corpus chrF++ by Source Sentence Length"),
    ]

    for ax, (metric_field, ylabel, title) in zip(axes, metric_specs):
        for sys_key in SYSTEM_KEYS:
            exp_name = report["systems"][sys_key]["experiment"]
            display_label = f"{SYSTEM_LABELS[sys_key]} [{exp_name}]"
            ys = [
                np.nan
                if report["by_length"][b_key]["systems"][sys_key][metric_field] is None
                else float(report["by_length"][b_key]["systems"][sys_key][metric_field])
                for b_key in bucket_keys
            ]
            style = SYSTEM_STYLES[sys_key]
            ax.plot(
                x,
                ys,
                marker=style["marker"],
                color=style["color"],
                linewidth=2.2,
                markersize=6.5,
                label=display_label,
            )

        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Source Length in Words (tst2013)", fontsize=10.5, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=10.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(tick_labels, fontsize=9.5)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(fontsize=8.5)

    fig.suptitle(
        f"Translation Quality by Source Length (Beam K={report['beam_size']}, N={report['num_sentences']})",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def analyze_predictions(
    paths: Dict[str, Path],
    out_dir: Path,
    expected_beam_size: int = 4,
) -> Dict[str, Any]:
    """
    Evaluates length-bucketed BLEU and chrF++ across BiLSTM, Transformer, and EnViT5,
    extracts top-10 highest and lowest sentence-BLEU examples for BiLSTM and Transformer,
    and writes outputs/error_analysis.json + outputs/fig_error_by_length.png.
    """
    loaded = load_and_validate_predictions(paths, expected_beam_size=expected_beam_size)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    src_lines: List[str] = loaded["bilstm"]["src"]
    ref_lines: List[str] = loaded["bilstm"]["ref"]
    num_sentences = len(src_lines)

    corpus_bleu_metric = BLEU()
    corpus_chrf_metric = CHRF(word_order=2)
    sent_bleu_metric = BLEU(effective_order=True)

    systems_summary: Dict[str, Any] = {}
    for sys_key in SYSTEM_KEYS:
        hyps = loaded[sys_key]["beam_pred"]
        overall_bleu = corpus_bleu_metric.corpus_score(hyps, [ref_lines]).score
        overall_chrf = corpus_chrf_metric.corpus_score(hyps, [ref_lines]).score
        systems_summary[sys_key] = {
            "label": SYSTEM_LABELS[sys_key],
            "experiment": loaded[sys_key]["experiment"],
            "source_path": str(paths[sys_key]),
            "beam_size": loaded[sys_key]["beam_size"],
            "overall_bleu": overall_bleu,
            "overall_chrfpp": overall_chrf,
        }

    bucket_indices: Dict[str, List[int]] = {b[0]: [] for b in LENGTH_BUCKETS}
    sentence_buckets: List[str] = []
    for idx, src_text in enumerate(src_lines):
        b_label = assign_length_bucket(src_text)
        bucket_indices[b_label].append(idx)
        sentence_buckets.append(b_label)

    by_length: Dict[str, Any] = {}
    for b_label, min_w, max_w in LENGTH_BUCKETS:
        idxs = bucket_indices[b_label]
        sys_scores: Dict[str, Dict[str, Optional[float]]] = {}
        if not idxs:
            for sys_key in SYSTEM_KEYS:
                sys_scores[sys_key] = {"bleu": None, "chrfpp": None}
        else:
            b_refs = [ref_lines[i] for i in idxs]
            for sys_key in SYSTEM_KEYS:
                b_hyps = [loaded[sys_key]["beam_pred"][i] for i in idxs]
                sys_scores[sys_key] = {
                    "bleu": corpus_bleu_metric.corpus_score(b_hyps, [b_refs]).score,
                    "chrfpp": corpus_chrf_metric.corpus_score(b_hyps, [b_refs]).score,
                }

        by_length[b_label] = {
            "min_words": min_w,
            "max_words": max_w,
            "num_pairs": len(idxs),
            "systems": sys_scores,
        }

    bilstm_preds = loaded["bilstm"]["beam_pred"]
    transformer_preds = loaded["transformer"]["beam_pred"]
    envit5_preds = loaded["envit5"]["beam_pred"]

    scored_rows: List[Dict[str, Any]] = []
    for idx in range(num_sentences):
        b_sbleu = sent_bleu_metric.sentence_score(bilstm_preds[idx], [ref_lines[idx]]).score
        t_sbleu = sent_bleu_metric.sentence_score(transformer_preds[idx], [ref_lines[idx]]).score
        scored_rows.append(
            {
                "line_id": idx,
                "src": src_lines[idx],
                "src_word_len": len(src_lines[idx].split()),
                "length_bucket": sentence_buckets[idx],
                "ref": ref_lines[idx],
                "bilstm_pred": bilstm_preds[idx],
                "transformer_pred": transformer_preds[idx],
                "envit5_pred": envit5_preds[idx],
                "bilstm_sentence_bleu": b_sbleu,
                "transformer_sentence_bleu": t_sbleu,
                "error_labels": _default_error_labels(),
                "annotator_notes": "",
            }
        )

    k_select = min(10, num_sentences)
    examples: Dict[str, Any] = {
        "selection_rule": (
            "Top-10 highest and Top-10 lowest per model by sentence-BLEU "
            "(effective_order=True); ties broken by ascending original line_id."
        ),
        "sample_limit": k_select,
    }

    for model_key in ("bilstm", "transformer"):
        score_field = f"{model_key}_sentence_bleu"
        highest = sorted(
            scored_rows,
            key=lambda row: (-row[score_field], row["line_id"]),
        )[:k_select]
        lowest = sorted(
            scored_rows,
            key=lambda row: (row[score_field], row["line_id"]),
        )[:k_select]
        examples[model_key] = {
            "highest_10": copy.deepcopy(highest),
            "lowest_10": copy.deepcopy(lowest),
        }

    report: Dict[str, Any] = {
        "beam_size": expected_beam_size,
        "num_sentences": num_sentences,
        "metric_config": {
            "sacrebleu_version": sacrebleu.__version__,
            "corpus_bleu": {
                "effective_order": False,
                "signature": str(corpus_bleu_metric.get_signature()),
            },
            "corpus_chrfpp": {
                "word_order": 2,
                "signature": str(corpus_chrf_metric.get_signature()),
            },
            "sentence_bleu": {
                "effective_order": True,
                "signature": str(sent_bleu_metric.get_signature()),
            },
        },
        "systems": systems_summary,
        "length_buckets": [b[0] for b in LENGTH_BUCKETS],
        "by_length": by_length,
        "error_taxonomy": ERROR_TAXONOMY,
        "examples": examples,
    }

    json_path = out_dir / "error_analysis.json"
    fig_path = out_dir / "fig_error_by_length.png"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    plot_error_by_length(report, fig_path)
    print(f"[ErrorAnalysis] Saved JSON report to {json_path}")
    print(f"[ErrorAnalysis] Saved length-bucket figure to {fig_path}")
    return report


def main(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="Quantitative Length-Bucket BLEU/chrF++ & Qualitative Error Example Extractor"
    )
    parser.add_argument("--bilstm", type=Path, required=True, help="Path to BiLSTM preds_*.json")
    parser.add_argument("--transformer", type=Path, required=True, help="Path to Transformer preds_*.json")
    parser.add_argument("--envit5", type=Path, required=True, help="Path to EnViT5 preds_*.json")
    parser.add_argument("--out_dir", type=Path, default=None, help="Output directory (default: outputs/)")
    parser.add_argument("--beam_size", type=int, default=4, help="Required beam size K across systems")
    args = parser.parse_args(argv)

    out_dir = args.out_dir or (NMTConfig().root_dir / "outputs")
    paths = {
        "bilstm": args.bilstm,
        "transformer": args.transformer,
        "envit5": args.envit5,
    }
    return analyze_predictions(paths, out_dir=out_dir, expected_beam_size=args.beam_size)


if __name__ == "__main__":
    main()

