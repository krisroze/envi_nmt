# Kịch bản Slide Thuyết trình (10–12 phút) — Đề tài 8: Dịch máy Anh–Việt

> **Thời lượng mục tiêu:** 11 phút (12 slide + 1.5 phút Demo trực tiếp)  
> **Phân chia trình bày:** TV3 (Slide 1–2, 6, 9, 11–12 + Demo) | TV2 (Slide 3–4, 7) | TV1 (Slide 5, 8, 10)

---

## Slide 1 — Trang bìa (0:30 | TV3)
- **Tiêu đề:** Dịch máy Anh–Việt: So sánh Seq2Seq Attention và Transformer tự cài đặt trên tập dữ liệu IWSLT'15
- **Nhóm XX — Đề tài 8** | 3 Thành viên + MSSV
- **Repo & Logging:** `github.com/krisroze/envi_nmt` | W&B Dashboard

---

## Slide 2 — Bài toán & Thách thức Anh–Việt (0:45 | TV3)
- **Đầu vào:** Câu tiếng Anh $X = (x_1, \dots, x_S)$
- **Đầu ra:** Câu dịch tiếng Việt $\hat{Y} = (\hat{y}_1, \dots, \hat{y}_T)$ + bản đồ chú ý 2D ($T \times S$)
- **3 thách thức đặc thù:**
  1. Đảo trật tự cú pháp (Adj–Noun / Possessive: *my country* → *đất nước tôi*, *interesting book* → *cuốn sách thú vị*).
  2. Thanh điệu tiếng Việt (bắt buộc chuẩn hóa Unicode NFC).
  3. Từ hiếm & đa hình thái (OOV khi tách mức từ → cần BPE / SentencePiece).

---

## Slide 3 — Dữ liệu IWSLT'15 & Tiền xử lý (0:45 | TV1)
- **Dataset:** IWSLT'15 En–Vi (TED Talks): `train` (~133k cặp), `tst2012` (val, ~1.5k), `tst2013` (test chính thức, 1,268 cặp).
- **Pipeline (`dataset.py`):** Giải mã HTML entities → chuẩn hóa Unicode **NFC** → lọc câu quá dài (>100 từ) chỉ trên `train` (giữ nguyên 100% `tst2012`/`tst2013`).
- **3 Tokenizer thống nhất (`UnifiedTokenizer`, vocab 16k):** Word-level, BPE (Metaspace), SentencePiece Unigram.

---

## Slide 4 — Kiến trúc Baseline: Seq2Seq BiLSTM-Attention (1:00 | TV2)
- **Hình minh họa:** `outputs/fig_architecture_overview.png` (Panel a)
- **Tự cài từ đầu (`models/seq2seq_lstm.py`):**
  - Packed Bidirectional LSTM Encoder (3 tầng, `pack_padded_sequence` bỏ qua `<pad>`).
  - Cầu nối tuyến tính (`2d → d`) khởi tạo trạng thái `(h, c)` cho Decoder.
  - Hỗ trợ cả **Bahdanau (Additive)** và **Luong (Multiplicative)** Attention; nhánh Fused Teacher Forcing & Scheduled Sampling.

---

## Slide 5 — Phương pháp chính: Pre-LN Transformer tự cài đặt (1:15 | TV3)
- **Hình minh họa:** `outputs/fig_architecture_overview.png` (Panel b)
- **Tự cài hoàn toàn từ đầu (`models/transformer.py`, không dùng `nn.Transformer`):**
  - `PositionalEncoding` (Sinusoidal), `ScaledDotProductAttention` ($\text{mask} = -10^4$ an toàn FP16 AMP), `MultiHeadAttention` (8 heads, $d_k=32$), Pre-LayerNorm Encoder/Decoder.
  - Tường minh hóa tensor chú ý chéo 4 chiều $[B, H, T, S]$ để trực quan hóa 8-Head Grid.
  - **Tối ưu hóa:** AdamW + Noam LR Scheduler (`warmup=4000`) + Label Smoothing ($\epsilon=0.1$) + chung khung `BaseNMTModel` với BiLSTM.

---

## Slide 6 — Thiết lập Thực nghiệm & So sánh Chính (1:00 | TV2)
- **Phần cứng & Tracking:** GPU Tesla T4, FP16 AMP, log toàn bộ run trên **Weights & Biases** & **TensorBoard**.
- **Hình minh họa:** `outputs/fig_bleu_comparison.png` & `outputs/fig_learning_curves.png`
- **Điểm nhấn kết quả (`tst2013`, Beam K=4):**
  - BiLSTM + Bahdanau (BPE): **26.71 BLEU** (PPL 12.89)
  - Transformer tự cài (BPE, L=3): **28.63 BLEU** (+1.92 so với BiLSTM, PPL 9.29)
  - Pretrained EnViT5 (Fine-tuned): **39.70 BLEU** (mốc tham chiếu trần)

---

## Slide 7 — Ablation 1: Tokenizer & Giải mã Greedy vs. Beam Search (1:00 | TV1)
- **Tokenizer trên Transformer:** BPE (`28.63`) > Word (`28.43`) > SentencePiece (`28.30`, PPL thấp nhất `6.77`).
- **Decoding (`decoding.py`):** Vectorized Beam Search ($K=4$, Wu et al. 2016 length penalty $\alpha=0.6$) cải thiện đều **+0.8 đến +1.1 BLEU** so với Greedy Search, đánh đổi thời gian suy luận (~14–28s Greedy vs. ~166–272s Beam trên 1,268 câu).

---

## Slide 8 — Ablation 2: Vai trò Positional Encoding & Độ sâu tầng (1:15 | TV3)
- **Hình minh họa:** `outputs/fig_ablation_length_bleu.png`
- **Tắt `PositionalEncoding` (`No PosEnc`):**
  - Beam BLEU sụt **-13.63 điểm** (`28.63 → 15.00`), `chrF++` giảm `47.47 → 36.22`.
  - Suy giảm nặng theo độ dài câu: `<15` từ (`21.88`) → `>40` từ (**`10.87`**), trong khi `L=4` giữ vững `29.20 → 27.30`.
  - Ví dụ #931: *"my big dream ... aircraft engineer and pilot when I grow up"* → `NoPos` đảo loạn thành *"một phi công lớn khi tôi phát triển máy bay"*.
- **Độ sâu tầng ($L=2, 3, 4$):** $L=2$ (`27.95`, 54.8p) → $L=3$ (**`28.63`**, tối ưu) → $L=4$ (`28.55`, 81.3p, bắt đầu quá khớp nhẹ sau epoch 12).

---

## Slide 9 — Trực quan hóa Bản đồ Chú ý (1:00 | TV3)
- **Hình minh họa đặt cạnh nhau:** `outputs/attn_transformer_bpe_L4.png` vs. `outputs/attn_transformer_bpe_nopos.png`
- **Phân tích:**
  - `L=4` tạo đường chéo gióng hàng sắc nét và xử lý đúng phép đảo sở hữu (*my country* → *đất nước tôi*).
  - `No PosEnc` làm vỡ hoàn toàn đường chéo (`_country` phân tán ở 5 hàng) và xuất hiện hiện tượng *attention sink* vào `<sos>` ở âm tiết thứ 2 của từ ghép tiếng Việt (*đất nước*, *hành tinh*).

---

## Slide 10 — Phân tích Lỗi (Error Analysis) (0:45 | TV1)
- **Phân loại lỗi chính trên `tst2013`:**
  1. Thiên lệch ngữ cảnh (Contextual bias): *"my country was the best"* → *"người giỏi nhất"* do tần suất từ trong TED Talks.
  2. Lỗi từ hiếm / tên riêng (OOV ở Word-level, ví dụ *"retouchers"*).
  3. Lỗi bỏ sót vế câu & lặp cụm từ ở câu >40 từ (đặc biệt ở BiLSTM và `No PosEnc`).

---

## Slide 11 — Demo Trực tiếp (`app.py` Gradio) (1:30 | TV3)
- **Thao tác live:** Mở ứng dụng `python app.py --share`
  1. Chọn câu mẫu đảo ngữ: *"The young Vietnamese scientist published an important research paper."*
  2. Chuyển đổi giữa **Transformer (L=4)** vs. **Transformer (No PosEnc)** / **BiLSTM** để giảng viên thấy trực tiếp sự khác biệt câu dịch & bản đồ chú ý 2D + lưới 8-Head.
  3. Thử thay đổi Greedy vs. Beam Search (`K=4`).

---

## Slide 12 — Kết luận, Hạn chế & Hướng phát triển (0:30 | TV3)
- **Tổng kết:** Hoàn thành 100% yêu cầu tối thiểu + cả 3 phần mở rộng; thí nghiệm có kiểm soát, log W&B minh bạch.
- **Hạn chế:** Dữ liệu đơn miền (TED Talks), kích thước mô hình nhỏ (16–20M params), đánh giá chính bằng BLEU/chrF++.
- **Hướng phát triển:** Dịch song hướng En↔Vi, Back-translation, đánh giá bằng COMET/Human eval.
- **Cảm ơn & Q&A.**
