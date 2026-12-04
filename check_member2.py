"""check_member2.py - Tự kiểm tra phần việc của Thành viên 2 đã đạt yêu cầu chưa.

Chỉ dùng thư viện chuẩn (không cần torch). Chạy:  python check_member2.py
Mã thoát 0 = không có mục FAIL (WARN vẫn có thể có).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent
OUT = ROOT / "outputs"
CKPT = ROOT / "checkpoints"

results = []  # (status, message)


def ok(msg): results.append(("PASS", msg))
def warn(msg): results.append(("WARN", msg))
def fail(msg): results.append(("FAIL", msg))


def load(tag):
    p = OUT / f"metrics_{tag}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def check_preds(tag):
    p = OUT / f"preds_{tag}.json"
    if not p.exists():
        fail(f"[{tag}] thiếu outputs/preds_{tag}.json")
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    n = len(d.get("src", []))
    lens = {k: len(d.get(k, [])) for k in ("ref", "greedy_pred", "beam_pred")}
    if n == 0 or any(v != n for v in lens.values()):
        fail(f"[{tag}] preds lệch độ dài: src={n}, {lens}")
        return
    empty = sum(1 for h in d["beam_pred"] if not h.strip())
    if empty > 0.05 * n:
        warn(f"[{tag}] {empty}/{n} câu dịch beam rỗng (>5%)")
    else:
        ok(f"[{tag}] preds đủ {n} câu, {empty} câu rỗng")


def check_common(tag, d, trained, expect_epochs=None):
    """Kiểm tra chung cho metrics của một thí nghiệm."""
    if d.get("num_params", 0) > 0:
        ok(f"[{tag}] num_params = {d['num_params']:,}")
    else:
        fail(f"[{tag}] thiếu num_params (metrics bản cũ -> chạy lại)")
    if d.get("hardware"):
        ok(f"[{tag}] hardware = {d['hardware']}")
    else:
        fail(f"[{tag}] thiếu hardware")
    t = d.get("total_train_time_sec", 0)
    if trained and t <= 0:
        fail(f"[{tag}] total_train_time_sec = {t} (phải > 0 vì có train)")
    elif trained:
        ok(f"[{tag}] thời gian train = {t / 60:.1f} phút")
    if d.get("test_ppl", 0) <= 0:
        fail(f"[{tag}] test_ppl = {d.get('test_ppl')} (lỗi cũ: phải > 0)")
    else:
        ok(f"[{tag}] test_loss = {d['test_loss']:.4f}, test_ppl = {d['test_ppl']:.2f}")
    g, b = d.get("test_bleu_greedy", 0), d.get("test_bleu_beam", 0)
    if b < 1:
        fail(f"[{tag}] BLEU quá thấp (greedy={g:.2f}, beam={b:.2f})")
    else:
        ok(f"[{tag}] BLEU greedy={g:.2f}, beam={b:.2f}")
        if b < g - 0.5:
            warn(f"[{tag}] beam thấp hơn greedy >0.5 BLEU, nên xem lại decode")
    check_preds(tag)


def check_lstm_or_transformer(tag, model, attn, tf, ls):
    d = load(tag)
    if d is None:
        fail(f"[{tag}] chưa có outputs/metrics_{tag}.json (chưa chạy)")
        return None
    hp = d.get("hyperparams", {})
    if d.get("model_type") != model:
        fail(f"[{tag}] model_type = {d.get('model_type')}, cần {model}")
    if attn and d.get("attn_type") != attn:
        fail(f"[{tag}] attn_type = {d.get('attn_type')}, cần {attn}")
    if d.get("tokenizer_type") != "bpe":
        fail(f"[{tag}] tokenizer = {d.get('tokenizer_type')}, cần bpe")
    if hp.get("epochs") != 20:
        fail(f"[{tag}] epochs = {hp.get('epochs')}, cần 20")
    else:
        ok(f"[{tag}] epochs = 20")
    h = d.get("history", {})
    n_hist = len(h.get("train_loss", []))
    if n_hist != 20:
        warn(f"[{tag}] history có {n_hist} epoch (khác 20; do --resume hoặc chạy dở?)")
    if tf is not None:
        if hp.get("teacher_forcing_ratio") == tf:
            ok(f"[{tag}] teacher_forcing_ratio = {tf}")
        else:
            fail(f"[{tag}] teacher_forcing_ratio = {hp.get('teacher_forcing_ratio')}, cần {tf}")
    if ls is not None:
        if hp.get("label_smoothing") == ls:
            ok(f"[{tag}] label_smoothing = {ls}")
        else:
            fail(f"[{tag}] label_smoothing = {hp.get('label_smoothing')}, cần {ls}")
    check_common(tag, d, trained=True)
    ck = CKPT / f"{tag}_best.pt"
    if ck.exists():
        ok(f"[{tag}] có checkpoint {ck.name} ({ck.stat().st_size / 1e6:.0f} MB)")
    else:
        warn(f"[{tag}] chưa có checkpoints/{tag}_best.pt (cần để upload)")
    return d


def main():
    print("=== 1. BiLSTM: Bahdanau, Luong, ablation TF và LS ===")
    bah = check_lstm_or_transformer("seq2seq_lstm_bahdanau_bpe", "seq2seq_lstm", "bahdanau", 1.0, 0.1)
    lu = check_lstm_or_transformer("seq2seq_lstm_luong_bpe", "seq2seq_lstm", "luong", 1.0, 0.1)
    tf = check_lstm_or_transformer("seq2seq_lstm_bahdanau_bpe_tf05", "seq2seq_lstm", "bahdanau", 0.5, 0.1)
    ls0 = check_lstm_or_transformer("transformer_bpe_ls0", "transformer", None, None, 0.0)
    ls1 = check_lstm_or_transformer("transformer_bpe", "transformer", None, None, 0.1)
    if ls0 and ls1 is None:
        warn("Thiếu transformer_bpe (LS=0.1) làm mốc so sánh cho ablation LS; nhờ Thành viên 1 hoặc tự chạy")

    print("=== 2. EnViT5: zero-shot vs fine-tuned ===")
    zs = load("pretrained_envit5_zeroshot")
    ft = load("pretrained_envit5")
    if zs is None:
        fail("[pretrained_envit5_zeroshot] chưa có metrics (python finetune_pretrained.py --epochs 0)")
    else:
        if zs.get("epochs") != 0:
            fail(f"[zeroshot] epochs = {zs.get('epochs')}, cần 0")
        else:
            ok("[zeroshot] epochs = 0")
        check_common("pretrained_envit5_zeroshot", zs, trained=False)
    if ft is None:
        fail("[pretrained_envit5] chưa có metrics (python finetune_pretrained.py --epochs 1 ...)")
    else:
        if ft.get("epochs", 0) < 1:
            fail(f"[finetuned] epochs = {ft.get('epochs')}, cần >= 1")
        else:
            ok(f"[finetuned] epochs = {ft['epochs']}")
        check_common("pretrained_envit5", ft, trained=True)
    if zs and ft:
        delta = ft["test_bleu_beam"] - zs["test_bleu_beam"]
        if delta > 0:
            ok(f"Fine-tuning cải thiện BLEU beam {delta:+.2f} so với zero-shot")
        else:
            warn(f"Fine-tuning không cải thiện BLEU ({delta:+.2f}); vẫn nộp được nhưng cần giải thích trong báo cáo")

    print("=== 3. Reproducibility: README ===")
    readme_p = ROOT / "README.md"
    if not readme_p.exists():
        fail("Không có README.md")
    else:
        txt = readme_p.read_text(encoding="utf-8")
        if "<!-- RESULTS_TABLE_START -->" in txt and "<!-- RESULTS_TABLE_END -->" in txt:
            ok("README có marker bảng kết quả")
            block = txt.split("<!-- RESULTS_TABLE_START -->")[1].split("<!-- RESULTS_TABLE_END -->")[0]
            if "Params" in block and "Train time" in block:
                ok("Bảng có cột Params và Train time")
            else:
                fail("Bảng thiếu cột Params/Train time (chạy update_readme_table.py)")
            n_rows = sum(1 for ln in block.splitlines() if ln.startswith("| ") and "---" not in ln and "Model" not in ln and "Ablation" not in ln and "Cấu hình" not in ln)
            n_metrics = len(list(OUT.glob("metrics_*.json")))
            if n_rows < n_metrics:
                warn(f"Bảng có ít hơn số file metrics ({n_metrics}); chạy lại update_readme_table.py")
            if "smoke_" in block:
                fail("Bảng còn dòng smoke_* (xóa file smoke rồi chạy lại update_readme_table.py)")
        else:
            fail("README thiếu marker RESULTS_TABLE_START/END")
        if "TODO_USERNAME" in txt:
            fail("README còn TODO_USERNAME (điền username HuggingFace, hoặc xóa mục HuggingFace nếu dùng Google Drive)")
        elif "huggingface.co/" in txt or "drive.google.com" in txt:
            ok("README có link tải checkpoint (HuggingFace/Google Drive)")
        else:
            fail("README chưa có link checkpoint")
        if "Reproducibility" in txt and "pip install -r requirements.txt" in txt:
            ok("README có hướng dẫn chạy lại trên môi trường sạch")
        else:
            fail("README thiếu hướng dẫn chạy lại")

    print()
    for status, msg in results:
        print(f"[{status}] {msg}")
    n = {s: sum(1 for r in results if r[0] == s) for s in ("PASS", "WARN", "FAIL")}
    print(f"\nTỔNG KẾT: {n['PASS']} PASS, {n['WARN']} WARN, {n['FAIL']} FAIL")
    sys.exit(1 if n["FAIL"] else 0)


if __name__ == "__main__":
    main()