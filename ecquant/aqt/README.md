# AQT：覆盖率约束的选择性预测事件合约策略

针对币安 BTC / ETH 的 10 分钟、30 分钟涨跌事件合约，用「打分模型 + 每日自适应分位数阈值」只在
模型最有把握的极少数分钟出手（日均约 10~12 单），再叠加信号过滤与账户级风控。

## 原论文

> Zehui Hao, Hang Chen, Rui Qi. **Coverage-Constrained Selective Prediction for Short-Horizon
> Cryptocurrency Event Contracts via Adaptive Quantile Thresholds.** *Algorithms*, 2026, 19(8), 704.
> DOI: [10.3390/a19080704](https://doi.org/10.3390/a19080704) ·
> 原文: <https://www.mdpi.com/1999-4893/19/8/704>

```bibtex
@article{hao2026coverage,
  title   = {Coverage-Constrained Selective Prediction for Short-Horizon Cryptocurrency Event Contracts via Adaptive Quantile Thresholds},
  author  = {Hao, Zehui and Chen, Hang and Qi, Rui},
  journal = {Algorithms},
  volume  = {19},
  number  = {8},
  pages   = {704},
  year    = {2026},
  doi     = {10.3390/a19080704}
}
```

本实现是按论文公开描述的独立复现，不是作者的官方代码。论文研究 5 / 10 分钟，这里改为 10 / 30 分钟，
差异见文末。

## 方法与代码对应

| 论文 | 内容 | 代码 |
|---|---|---|
| 打分模型 | 5 个种子的 LightGBM 平均（600 棵树、学习率 0.02、深度 ≤ 4、≤ 15 叶、每叶 ≥ 8000 样本、列采样 0.5、行采样 0.7、L2 = 60），输出 P(上涨) | `model.py` |
| 特征 | 49 个，只用 1 分钟 K 线：价格行为（多窗口收益 z 值、RSI 14/30/60/120、区间位置、EMA 偏离、波动比、K 线形态、布林、效率比、成交量）、K 线订单流（主动买卖不平衡、笔数、笔均量、价量背离）、时间编码 | `features.py` |
| 标签 | 信号根收盘后下一根开盘入场，入场后 h 分钟那根开盘结算；严格上涨为 1，平局对多空都算输 | `features.labels` |
| Algorithm 1 | 每个 UTC 日用前 ℓ 天全部评分算 q / 1-q 分位数阈值；历史不足 10 天或不足 1000 个评分、阈值退化时当天不出信号 | `policy.daily_thresholds` / `emit` |
| Algorithm 2 | 网格 ℓ ∈ {14, 28} × 30 档 1-q（对数等距 0.0005~0.02），只保留日均成交落在 [10, 12] 内的组合，取胜率最高者；无可行组合则不部署 | `policy.select` |
| Algorithm 3 | 最多 C = 5 单同时持有、每根 K 线最多开 1 单，满仓信号丢弃 | `policy.simulate`；实盘用 `[risk] max_open_orders` |
| 训练流程 | 训练 → 验证选参与标定过滤器 → 训练+验证重训 → 测试集评估一次；切点做标签清洗 | `train.py` |
| 实盘 / 回测 | 缓存逐根评分、每天算一次阈值；批量回测与逐根实盘共用同一套代码（有一致性测试） | `strategy.py` |

## 过滤与风控（论文之外的补充）

| 层 | 规则 | 代码 / 配置 |
|---|---|---|
| 信号过滤 | 最近 60 分钟内有数据缺口不出信号 | `policy.filter_mask` |
| 信号过滤 | 波动状态（60 分钟 / 7 天波动比）与冲击度（5 / 60 分钟波动比）各按验证期三分位分三档，验证集胜率低于盈亏平衡的档位禁用。对应论文发现的「BTC 在中等波动档跌破盈亏平衡」 | `train.calibrate_filters`；`filters = true/false` |
| 并发 / 速率 | 同时持仓 ≤ 5；日内 ≤ 24 单，防止评分分布突变时狂开单（论文建议的 rate limiter） | `max_open_orders`、`daily_max_orders` |
| 亏损控制 | 单笔上限、日亏损上限、连亏冷却、交易时段、急停文件 | `ecquant/risk.py` 原有规则 |
| 回撤熔断 | 累计已实现盈亏从峰值回撤达到上限后停止开新单，需人工处理；重启后从台账恢复 | `max_drawdown` |
| 优势检验 | SPRT 序贯检验 H1「胜率 = edge_p1」对 H0「胜率 = 盈亏平衡」，证据倾向 H0 时暂停 `edge_pause_min` 分钟 | `edge_p1`、`edge_alpha`、`edge_beta` |

## 如何启动

需要 Python 3.11+。AQT 运行需要 numpy、pandas；重新训练另需 lightgbm。

```bash
pip install -r requirements-aqt.txt
```

### 1. 直接用自带模型跑模拟盘

仓库在 `ecquant/model_data/aqt/` 自带四个已训练模型：`btcusdt_10m`、`btcusdt_30m`、`ethusdt_10m`、`ethusdt_30m`。

```bash
cp config.aqt.example.toml config.toml
```

```bash
python -m ecquant web --config config.toml
```

打开 <http://127.0.0.1:8080/>，在控制台开启自动策略。换品种或时长只改 `config.toml` 的 `[contract]`：
`symbol = "ETHUSDT"`、`duration_min = 30`。也可以不开网页，直接运行引擎：

```bash
python -m ecquant run --config config.toml
```

启动时会拉取约 4.4 万根 1 分钟 K 线（ℓ = 28 天的评分历史），首次需要几十秒。
`fapi.binance.com` 在部分地区不可用，可在 `[market]` 改用 `data-api.binance.vision` 现货镜像（见 `config.example.toml`）。

### 2. 下载历史数据

从 data.binance.vision 公开归档批量下载 U 本位合约 1 分钟 K 线（含主动买入量与笔数），无需凭证：

```bash
python -m ecquant download-vision --symbol BTCUSDT --start 2023-06-01 --out data/BTCUSDT-1m.csv
```

```bash
python -m ecquant download-vision --symbol ETHUSDT --start 2023-06-01 --out data/ETHUSDT-1m.csv
```

### 3. 训练与评估

一次复现四个模型（下载 + 训练，报告写到 `data/models/report.md`）：

```bash
bash scripts/train_aqt_all.sh
```

单个模型：

```bash
python -m ecquant train-aqt --data data/ETHUSDT-1m.csv --symbol ETHUSDT --horizon 30 --pool BTCUSDT=data/BTCUSDT-1m.csv --val-start 2025-07-01 --test-start 2026-04-01 --out data/models/ethusdt_30m.json.gz --report data/models/report.md
```

常用参数：`--payout` 赔率（默认 0.8）、`--capacity` 并发上限（5）、`--min-per-day / --max-per-day` 目标日均单数（10 / 12）、
`--model logreg` 不装 lightgbm 时用逻辑回归、`--no-refit` 测试前不重训、`--pool` 合并其他品种训练。
在 `[strategy.params]` 写 `model = "data/models/ethusdt_30m.json.gz"` 即可让策略使用新模型。

单个模型训练约 5~10 分钟（4 核）。内存峰值实测约 5.6 GB（ETH 模型合并了 BTC 数据；`walkforward-aqt`、`export-aqt --refit` 同量级），建议 8 GB 以上。

### 4. 查看实时状态

不下单，只看四个模型当前评分、当天阈值、评分在回看窗口里的分位和过滤档位：

```bash
python -m ecquant aqt-status
```

`fapi.binance.com` 不可用时加 `--base-url https://data-api.binance.vision --klines-path /api/v3/klines`。

### 5. 回测

AQT 需要 ℓ 天的评分历史做阈值，`--start` 之前至少保留 ℓ + 1 天数据：

```bash
python -m ecquant backtest --config config.toml --data data/ETHUSDT-1m.csv --start 2026-04-01
```

## 样本外结果（测试期 2026-04-01 ~ 2026-12-09）

数据：币安 U 本位合约 1 分钟 K 线 2023-06-01 ~ 2026-12-09。训练到 2025-06-30，验证 2025-07-01 ~ 2026-03-31，
测试集只评估一次。赔率 0.8，盈亏平衡胜率 55.56%。

| 模型 | 单数 | 单/天 | 胜率 | Wilson 95% | 单侧 p | 每单位 EV | 盈亏平衡赔率 | 最大回撤(单位) |
|---|---|---|---|---|---|---|---|---|
| BTC 10m | 2577 | 10.19 | 57.39% | [55.5%, 59.3%] | 0.032 | +0.033 | 0.742 | 52.8 |
| ETH 10m | 2942 | 11.63 | 60.27% | [58.5%, 62.0%] | 1.3e-07 | +0.085 | 0.659 | 47.6 |
| BTC 30m | 2657 | 10.50 | 59.35% | [57.5%, 61.2%] | 4.2e-05 | +0.068 | 0.685 | 48.8 |
| ETH 30m | 2847 | 11.25 | 59.50% | [57.7%, 61.3%] | 1.2e-05 | +0.071 | 0.681 | 56.4 |

**注意**：2026-09-07 之后四个模型的胜率都降到 55~56%，接近盈亏平衡，累计曲线基本走平（见报告里的分段表）。
模型需要定期用最新数据重训，部署前先跑模拟盘确认。

![测试期累计盈亏](../../docs/aqt-equity.png)

**滚动重训（每季度重训 + 重新选参，2025Q1 ~ 2026Q4 共 8 个季度）**：无过滤时 BTC 10m、ETH 10m、ETH 30m
8 个季度都高于盈亏平衡，BTC 30m 7 个季度高于、最后一段（2026-10 ~ 12）425/765 = 55.56% 正好持平。
合计胜率 BTC 10m 60.0%、ETH 10m 61.4%、BTC 30m 59.1%、ETH 30m 60.1%，2026 年 4 ~ 12 月都不低于只训练一次。
9 月以后，BTC 10m、ETH 10m、ETH 30m 重训后回升到 61% ~ 64%，BTC 30m 没有回升（只训练一次是 56.2%）。
结论是**按季度用最新数据重训**、单独观察 BTC 30m，且状态过滤器默认关闭。详见 [docs/aqt-walkforward.md](../../docs/aqt-walkforward.md)，
复现命令 `python -m ecquant walkforward-aqt ...`。

逐月结果、过滤器档位统计、风控回测对比见 [docs/aqt-report.md](../../docs/aqt-report.md)。

## 与论文的差异和局限

1. **时长**：论文 5 / 10 分钟，这里 10 / 30 分钟。
2. **特征**：只用 K 线可算的特征；论文另有盘口深度、持仓量、多空比、逐笔成交、跨品种特征（共 90 个）。
3. **选参数据**：论文在训练集上用样本内评分选 ℓ/q；这里用验证集的样本外评分，阈值窗口也只用样本外评分。
4. **结算**：回测用合约最新成交价的分钟开盘价；交易所事件合约按自身指数价和下单时刻结算，实际胜率应低于回测。
5. **赔率**：实际净回报率低于上表「盈亏平衡赔率」时没有优势。
6. **相关性**：信号成簇出现，同时持有的单高度相关，最长连亏 18~25 单属于正常波动。
7. 回测结果不代表未来收益。上线前先跑至少一个月模拟盘，对比实时胜率与回测。

## 文件

```
ecquant/aqt/
  features.py   特征、缺口补齐、标签
  model.py      LightGBM 集成训练、树导出 JSON、numpy 推理；逻辑回归后备
  policy.py     Algorithm 1–3、过滤器、统计检验
  train.py      训练 / 选参 / 标定 / 测试流水线与报告
  strategy.py   注册为策略 "aqt"，回测与实盘共用
ecquant/model_data/aqt/   四个已训练模型（gzip JSON）
ecquant/vision.py         data.binance.vision 批量下载
ecquant/risk.py           回撤熔断、SPRT 优势检验（新增）
config.aqt.example.toml   推荐配置
scripts/train_aqt_all.sh  复现四个模型
docs/aqt-report.md        完整评估报告
tests/test_aqt.py         单元测试
```
