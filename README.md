# ClaudeQuant

从 `ClaudeQuant.zip` 整理出的事件合约研究和模拟盘。保留 MFPI、RSI、动量、连续同色策略、历史回测、仓位与风控、SQLite 台账、手动模拟做多做空和自动策略。网页默认关闭自动策略。

新增 **AQT 选择性预测策略**（BTC / ETH，10 / 30 分钟），复现论文 Hao, Chen, Qi (2026)，
*Algorithms* 19(8):704，[doi:10.3390/a19080704](https://doi.org/10.3390/a19080704)，
带信号过滤、回撤熔断和 SPRT 优势检验。用法和训练见 [ecquant/aqt/README.md](ecquant/aqt/README.md)，
样本外结果见 [docs/aqt-report.md](docs/aqt-report.md)。

模拟盘读取币安公开 1 分钟 K 线，按金额、方向和 10 或 30 分钟到期规则在本地结算。开仓与结算参考对应分钟的开盘价，净回报率使用配置文件中的模拟参数。交易所扫码登录、会话凭证和真实下单接口未收录。

## 本地启动和测试

需要 Python 3.11 或更新版本，核心与网页均使用 Python 标准库。

```powershell
Copy-Item config.example.toml config.toml
python -m unittest discover -s tests -v
python -m ecquant web --config config.toml
```

打开 [本机模拟控制台](http://127.0.0.1:8080/)。行情显示后，在「手动模拟下单」里选择 10 分钟和 5 USDT，点一次「做多」或「做空」。在「模拟订单」中查看开仓价、倒计时和结算结果。默认最多同时持有一笔模拟单。

## 历史回测

```powershell
python -m ecquant download --symbol BTCUSDT --days 3 --out data/btc-1m.csv
python -m ecquant backtest --config config.toml --data data/btc-1m.csv
```

策略和资金参数见 `config.example.toml`。独立引擎命令 `python -m ecquant run --config config.toml` 可在控制台停止后使用，运行期间会按策略开模拟单。

## AQT 选择性预测策略（10 / 30 分钟，BTC / ETH）

依据 Zehui Hao, Hang Chen, Rui Qi. *Coverage-Constrained Selective Prediction for Short-Horizon
Cryptocurrency Event Contracts via Adaptive Quantile Thresholds.* Algorithms 2026, 19(8), 704.
DOI [10.3390/a19080704](https://doi.org/10.3390/a19080704)，原文 <https://www.mdpi.com/1999-4893/19/8/704>。
本实现为按论文公开描述的独立复现，非作者官方代码。
论文只做了 5 / 10 分钟，这里按同一框架训练了 10 / 30 分钟。思路是不预测每一分钟，
只在模型最有把握的极少数分钟出手：

1. **打分**：5 个种子的 LightGBM 平均，输出下一段时间上涨的概率 p。特征 49 个，
   只用 1 分钟 K 线（价格行为、主动买卖不平衡、笔数、时间），见 `ecquant/aqt/features.py`。
2. **自适应分位数阈值**（论文 Algorithm 1）：每个 UTC 日用前 ℓ 天全部评分的 q / 1-q
   分位数作当天阈值，p 高于上阈值做多、低于下阈值做空。阈值跟着评分分布走，
   固定阈值（如 0.55）在评分漂移后成交量会差几十倍。
3. **覆盖率约束选参**（Algorithm 2）：在 ℓ ∈ {14, 28} 天 × 30 档 q 上模拟，
   只保留日均 10~12 单的组合，取胜率最高者；没有可行组合就不部署。
4. **并发上限**（Algorithm 3）：最多 5 单同时持有、每分钟最多开 1 单，满仓信号丢弃。

### 过滤与风控

| 层 | 规则 | 位置 |
|---|---|---|
| 信号过滤 | 最近 60 分钟有数据缺口不出信号 | `aqt/policy.py` |
| 信号过滤 | 波动状态（60 分钟 / 7 天波动比）、冲击度（5 / 60 分钟）各分三档，验证集胜率低于盈亏平衡的档禁用 | `aqt/policy.py` |
| 下单风控 | 同时持仓 ≤ 5、日内 ≤ 24 单（评分突变时的速率上限）、单笔上限、日亏损上限、连亏冷却、交易时段、急停文件 | `risk.py` |
| 熔断 | 累计已实现回撤达到 `max_drawdown` 停止开新单 | `risk.py` |
| 熔断 | SPRT 序贯检验：实时胜率的证据倾向「没有优势」时暂停 `edge_pause_min` 分钟 | `risk.py` |

推荐参数见 `config.aqt.example.toml`。训练报告与样本外结果见 [docs/aqt-report.md](docs/aqt-report.md)。

```powershell
pip install -r requirements-aqt.txt
Copy-Item config.aqt.example.toml config.toml
python -m ecquant web --config config.toml
```

自动策略启动时会拉取约 4.4 万根 1 分钟 K 线（ℓ=28 天的评分历史），首次需要几十秒。

测试期（2026-04-01 ~ 2026-12-09）样本外胜率：BTC 10m 57.4%、ETH 10m 60.3%、BTC 30m 59.4%、ETH 30m 59.5%
（赔率 0.8 时盈亏平衡 55.6%）。BTC 10m 的置信下界没有越过盈亏平衡，其余三个显著。

滚动重训回测（每季度重训，2025Q1 ~ 2026Q4）：合计胜率 59.1% ~ 61.4%，都不低于只训练一次。BTC 10m、ETH 10m、
ETH 30m 无过滤时 8 个季度都高于盈亏平衡；BTC 30m 最后一段（2026-10 ~ 12）正好持平，9 月后重训也没有回升。
实盘应按季度重训，并单独观察 BTC 30m，见 [docs/aqt-walkforward.md](docs/aqt-walkforward.md)。

### 重新训练

一条命令下载数据并复现四个模型（报告写到 `data/models/report.md`）：

```bash
pip install -r requirements-aqt.txt
bash scripts/train_aqt_all.sh
```

单模型训练、回测和参数说明见 [ecquant/aqt/README.md](ecquant/aqt/README.md)。没有 lightgbm 时 `train-aqt` 加 `--model logreg`。
用 `backtest` 回测 AQT 时，`--start` 之前至少保留 ℓ+1 天数据做阈值预热。

## Linux

`deploy/claudequant.service` 使用独立的 systemd 服务，程序目录为 `/opt/claudequant/current`。服务配置置于 `/etc/claudequant/config.toml`，数据库与急停文件置于服务状态目录 `/var/lib/claudequant`。运行控制台的用户需能读取配置，程序只监听本机。

服务器配置为 `18765` 端口时，在访问者的电脑上打开 SSH 转发：

```bash
ssh -N -L 18765:127.0.0.1:18765 用户名@服务器地址
```

保持 SSH 窗口打开，再访问 [转发后的控制台](http://127.0.0.1:18765/)。
