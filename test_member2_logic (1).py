"""test_member2_logic.py - Kiểm tra logic BiLSTM-Attention trên CPU (vài giây, không cần dữ liệu).

Chạy:  python test_member2_logic.py
Kiểm tra:
  1. Attention (Bahdanau & Luong): trọng số tại vị trí <pad> = 0 và mỗi hàng tổng = 1
  2. Teacher forcing: ratio=1.0 dùng nhánh nhanh (không gọi decode_step),
     ratio=0.5 khi train dùng vòng lặp từng bước (gọi decode_step đúng T lần),
     ratio=0.5 khi eval vẫn dùng nhánh nhanh
  3. Nhánh nhanh và nhánh từng bước cho logits khớp nhau (eval mode)
"""
import torch

from configs import NMTConfig
from models.seq2seq_lstm import AttentionLayer, Seq2SeqLSTM

torch.manual_seed(0)
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")


def make_batch(B=3, S=6, T=5, V=50):
    src = torch.randint(4, V, (B, S))
    lengths = [6, 4, 2][:B]
    src_mask = torch.zeros(B, 1, 1, S, dtype=torch.bool)
    for i, L in enumerate(lengths):
        src_mask[i, 0, 0, :L] = True
        src[i, L:] = 0  # <pad>
    trg_in = torch.randint(4, V, (B, T))
    return src, trg_in, src_mask


# ---- 1. Attention mask ----
for kind in ("bahdanau", "luong"):
    att = AttentionLayer(8, kind)
    q, k = torch.randn(2, 3, 8), torch.randn(2, 5, 8)
    m = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool).view(2, 1, 1, 5)
    _, w = att(q, k, m)
    pad_w = w[0, :, 3:].abs().max().item()
    check(f"{kind}: trọng số tại <pad> = 0", pad_w < 1e-6, f"(max={pad_w:.2e})")
    row_sum = w.sum(-1)
    check(f"{kind}: mỗi hàng tổng = 1", torch.allclose(row_sum, torch.ones_like(row_sum), atol=1e-5))

# ---- 2 & 3. Teacher forcing ----
def build(tf, attn="bahdanau"):
    cfg = NMTConfig(model_type="seq2seq_lstm", attn_type=attn, d_model=16, num_layers=2,
                    dropout=0.0, teacher_forcing_ratio=tf)
    return Seq2SeqLSTM(50, 50, cfg)


def count_decode_calls(model, src, trg_in, src_mask):
    calls = [0]
    orig = model.decode_step

    def wrapped(*a, **k):
        calls[0] += 1
        return orig(*a, **k)

    model.decode_step = wrapped
    try:
        model(src, trg_in, src_mask, None)
    finally:
        model.decode_step = orig
    return calls[0]


src, trg_in, src_mask = make_batch()
T = trg_in.size(1)

m1 = build(1.0); m1.train()
check("TF=1.0, train: nhánh nhanh (0 lần decode_step)", count_decode_calls(m1, src, trg_in, src_mask) == 0)

m05 = build(0.5); m05.train()
n = count_decode_calls(m05, src, trg_in, src_mask)
check(f"TF=0.5, train: vòng lặp từng bước ({T} lần decode_step)", n == T, f"(thực tế {n})")

m05.eval()
check("TF=0.5, eval: nhánh nhanh (0 lần decode_step)", count_decode_calls(m05, src, trg_in, src_mask) == 0)

# ---- 3. Fused vs step-by-step ----
for kind in ("bahdanau", "luong"):
    m = build(1.0, kind); m.eval()
    with torch.no_grad():
        fused, _ = m(src, trg_in, src_mask, None)
        enc = m.encode(src, src_mask)
        outs = []
        for t in range(T):
            lg, _, enc = m.decode_step(trg_in[:, : t + 1], enc, src_mask)
            outs.append(lg.unsqueeze(1))
        step = torch.cat(outs, dim=1)
    diff = (fused - step).abs().max().item()
    check(f"{kind}: nhánh nhanh khớp nhánh từng bước", diff < 1e-4, f"(max diff={diff:.2e})")

print(f"\nTỔNG KẾT: {sum(RESULTS)}/{len(RESULTS)} PASS")
raise SystemExit(0 if all(RESULTS) else 1)
