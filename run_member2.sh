#!/usr/bin/env bash
# run_member2.sh - Chạy toàn bộ thí nghiệm của Thành viên 2 (BiLSTM, ablation, EnViT5)
#
# Cách dùng:
#   bash run_member2.sh                 # chạy tất cả, bỏ qua thí nghiệm đã có metrics
#   WANDB=1 bash run_member2.sh         # bật Weights & Biases
#   FORCE=1 bash run_member2.sh         # chạy lại kể cả khi đã có metrics
#   ONLY="luong tf05" bash run_member2.sh   # chỉ chạy các bước được chọn
#
# Các bước: bahdanau luong tf05 ls0 zeroshot finetune
# Mỗi bước ghi log ra logs/<bước>.log nên có thể ngắt rồi chạy lại an toàn.

set -u
cd "$(dirname "$0")"
mkdir -p logs outputs

WANDB_FLAG=""
[ "${WANDB:-0}" = "1" ] && WANDB_FLAG="--use_wandb"
FORCE="${FORCE:-0}"
ONLY="${ONLY:-bahdanau luong tf05 ls0 zeroshot finetune}"

COMMON="--tokenizer_type bpe --epochs 20 --batch_size 128"

want() { [[ " $ONLY " == *" $1 "* ]]; }

# run_step <tên bước> <exp_tag (để kiểm tra đã xong chưa)> <lệnh...>
run_step() {
  local name="$1" tag="$2"; shift 2
  want "$name" || return 0
  if [ "$FORCE" != "1" ] && [ -f "outputs/metrics_${tag}.json" ]; then
    echo "[SKIP] $name (đã có outputs/metrics_${tag}.json, dùng FORCE=1 để chạy lại)"
    return 0
  fi
  echo "[RUN ] $name -> logs/${name}.log"
  local t0=$SECONDS
  if "$@" 2>&1 | tee "logs/${name}.log"; then
    echo "[DONE] $name ($((SECONDS - t0))s)"
  else
    echo "[FAIL] $name - xem logs/${name}.log"
    FAILED+=("$name")
  fi
}

FAILED=()

# 1. BiLSTM + Bahdanau (TF=1.0, LS=0.1). Dùng --lr 5e-4 vì ở 1e-3 huấn luyện bị kẹt (BLEU 0.00)
run_step bahdanau seq2seq_lstm_bahdanau_bpe \
  python train.py --model_type seq2seq_lstm --attn_type bahdanau $COMMON --lr 5e-4 $WANDB_FLAG

# 2. BiLSTM + Luong
run_step luong seq2seq_lstm_luong_bpe \
  python train.py --model_type seq2seq_lstm --attn_type luong $COMMON $WANDB_FLAG

# 3. Ablation Teacher Forcing 0.5 (so với 1.0 ở bước 1)
run_step tf05 seq2seq_lstm_bahdanau_bpe_tf05 \
  python train.py --model_type seq2seq_lstm --attn_type bahdanau $COMMON \
    --teacher_forcing_ratio 0.5 --exp_tag seq2seq_lstm_bahdanau_bpe_tf05 $WANDB_FLAG

# 4. Ablation Label Smoothing 0.0 (so với 0.1 ở transformer_bpe của Thành viên 1)
run_step ls0 transformer_bpe_ls0 \
  python train.py --model_type transformer $COMMON \
    --label_smoothing 0.0 --exp_tag transformer_bpe_ls0 $WANDB_FLAG

# 5. EnViT5 Zero-shot
run_step zeroshot pretrained_envit5_zeroshot \
  python finetune_pretrained.py --epochs 0 $WANDB_FLAG

# 6. EnViT5 Fine-tuned
run_step finetune pretrained_envit5 \
  python finetune_pretrained.py --epochs 1 --max_train_samples 30000 $WANDB_FLAG

echo
echo "================ TỔNG KẾT ================"
ls -1 outputs/metrics_*.json 2>/dev/null
if [ "${#FAILED[@]}" -gt 0 ]; then
  echo "Các bước lỗi: ${FAILED[*]}"
  exit 1
fi

echo "Cập nhật bảng kết quả README + biểu đồ..."
python update_readme_table.py && python analyze_results.py
echo "Xong. Bước tiếp theo: upload các file checkpoints/*_best.pt lên Google Drive và cập nhật link trong README."