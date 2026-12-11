#!/usr/bin/env bash
# 复现 AQT 四个模型：下载 BTC/ETH 1 分钟 K 线，训练 10/30 分钟模型并评估。
# 用法: bash scripts/train_aqt_all.sh [数据结束日期 YYYY-MM-DD，默认昨天]
set -euo pipefail
cd "$(dirname "$0")/.."

END="${1:-}"
START=2023-06-01
VAL_START=2025-07-01
TEST_START=2026-04-01
OUT=data/models
mkdir -p "$OUT"
: > "$OUT/report.md"

for SYM in BTCUSDT ETHUSDT; do
  python -m ecquant download-vision --symbol "$SYM" --start "$START" ${END:+--end "$END"} \
    --out "data/$SYM-1m.csv"
done

for H in 10 30; do
  python -m ecquant train-aqt --data data/BTCUSDT-1m.csv --symbol BTCUSDT --horizon "$H" \
    --val-start "$VAL_START" --test-start "$TEST_START" \
    --out "$OUT/btcusdt_${H}m.json.gz" --report "$OUT/report.md"
  # ETH 合并 BTC 数据训练（论文做法）
  python -m ecquant train-aqt --data data/ETHUSDT-1m.csv --symbol ETHUSDT --horizon "$H" \
    --pool BTCUSDT=data/BTCUSDT-1m.csv \
    --val-start "$VAL_START" --test-start "$TEST_START" \
    --out "$OUT/ethusdt_${H}m.json.gz" --report "$OUT/report.md"
done

echo "完成。模型在 $OUT/，报告在 $OUT/report.md"
echo "要替换自带模型: cp $OUT/*.json.gz ecquant/model_data/aqt/"
