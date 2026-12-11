# AQT 事件合约模型包（纯 Python 标准库推理）

BTCUSDT / ETHUSDT × 10 分钟 / 30 分钟，共 4 个子模型。线上只需要 Python 3.8+ 标准库，
不需要 numpy / pandas / lightgbm / sklearn。

依据：Zehui Hao, Hang Chen, Rui Qi. *Coverage-Constrained Selective Prediction for Short-Horizon
Cryptocurrency Event Contracts via Adaptive Quantile Thresholds.* Algorithms 2026, 19(8), 704.
doi:10.3390/a19080704。本包是按论文公开内容做的独立复现，不是作者官方代码。

## 目录

| 文件 | 说明 |
|---|---|
| `aqt_infer.py` | 全部推理代码：数据源说明、49 个特征的公式与计算、缺失处理、LightGBM 文本模型解析、滚动分位数阈值、开单与并发规则、`Runner` 实盘封装、校验与补数命令 |
| `summary.json` | 每个子模型的训练/验证/测试切分、样本外胜率与单数、逐月胜率、滚动重训结果、赔率假设、并发上限、开单规则 |
| `{SYM}_{H}m/model-{seed}.txt` | `booster.save_model()` 导出的 LightGBM 文本模型，5 个种子（7、108、209、310、411） |
| `{SYM}_{H}m/model_meta.json` | 特征顺序、缺失填补用的中位数、种子、阈值规则（`lookback_days`、`alpha_each_tail`、`q_upper`） |
| `{SYM}_{H}m/score_seed.csv` | 最近 30 天每个就绪分钟的评分（`timestamp_ms, score`），上线第一分钟就能算阈值 |
| `verify_sample.json` | 一致性校验样本：每个子模型 5 个时间点的特征向量、各种子原始分与概率、当天阈值，加上每日阈值样本 |
| `verify_raw/{SYM}_1m.csv` | 校验用的原始 1 分钟 K 线切片（13000 根，到数据最后一分钟） |

## 第一步：校验

```bash
python aqt_infer.py verify .
```

它会用 `verify_raw/` 的原始 K 线，以纯 Python 重算特征和概率，与训练端（pandas 全量特征 + lightgbm
加载同一批 `model-*.txt`）比较，误差要求 ≤ 1e-6；再用 `score_seed.csv` 重算每日阈值，与训练端 numpy 比较。

## 第二步：补齐评分种子

`score_seed.csv` 截至数据最后一天。上线前补到当前分钟（会拉币安 `/fapi/v1/klines`，并把新评分写回 CSV）：

```bash
python aqt_infer.py backfill BTCUSDT_10m
```

看一眼当前信号：

```bash
python aqt_infer.py signal BTCUSDT_10m
```

所在地区访问不了 fapi 时，可以用 `--endpoint` 换成你能访问的同格式接口。

## 第三步：接入实盘循环

```python
from aqt_infer import Runner, Bar

run = Runner("BTCUSDT_10m")            # 自动加载 model-*.txt、model_meta.json、score_seed.csv
# 每根 1 分钟 K 线收盘后（开盘时间 + 60 秒之后）：
bars = [Bar.from_binance(r) for r in klines]   # 最近 >= 12000 根已收盘 K 线，/fapi/v1/klines 原始数组
sig = run.on_bars(bars)
if sig and sig["side"]:
    # sig = {"ts", "score", "lo", "hi", "side": "LONG"/"SHORT", "entry_ts", "settle_ts", ...}
    place_event_contract(symbol="BTCUSDT", side=sig["side"], minutes=10)
# 每天保存一次评分簿，重启时接着用：run.book.prune(); run.book.save_csv("BTCUSDT_10m/score_seed.csv")
```

`on_bars` 会给评分簿里还没有的每根新 K 线打分入库（阈值窗口要用到所有就绪分钟的评分，不只是开单的那些），
再对最后一根按当天阈值判断。并发上限 5、每根最多 1 单、满仓丢弃都在 `Runner` 里实现。
也可以只用底层函数：`fill_gaps` → `features_last` → `AqtModel.score` → `ScoreBook.thresholds` → `decide`。

## 规则要点

- **特征**：49 个，只用 1 分钟 K 线的开高低收、成交量、成交笔数、主动买入量和时间。顺序见 `aqt_infer.FEATURES`，
  公式见 `aqt_infer.FORMULAS`。±inf 当缺失，转 float32，缺失用 `model_meta.json` 的 `medians` 填补。
- **就绪**：序列下标 ≥ 1440 且当根成交量 > 0。不就绪的 K 线不打分、不入评分簿。
- **评分**：5 个 booster 的 sigmoid 概率取平均。
- **阈值**：每个 UTC 日 D，用 D−ℓ … D−1 这 ℓ 天全部就绪分钟的评分算线性插值分位数：
  下阈值 = Quantile(`alpha_each_tail`)，上阈值 = Quantile(`q_upper`)。窗口里有评分的日子少于 10 天、
  评分少于 1000 个或下阈值 ≥ 上阈值时，当天不开单。
- **开单**：评分 ≥ 上阈值做多，≤ 下阈值做空；最近 60 根内有补齐的缺口 K 线不开单。
- **结算假设**：入场 = 下一根开盘价，结算 = 入场后第 H 分钟开盘价；平价算输；赔率 0.8，盈亏平衡胜率 55.56%。
- **过滤器**：`model_meta.json` 里有状态过滤规则，推荐关闭（滚动重训回测里没有稳定收益）。

## 注意

1. 模型训练数据截至 2026-03-31。滚动重训回测显示每季度用最新数据重训能保住优势，建议按季度重训后重新导出。
2. 回测按合约 K 线开盘价结算，交易所按自己的指数价结算，实际胜率会略低；建议先模拟盘对比一个月。
3. 实际赔率低于 `summary.json` 里的 `breakeven_payout` 时没有优势。
4. 信号会成簇出现，测试期最长连亏 13~25 单；请用固定小额下单并保留回撤熔断。
