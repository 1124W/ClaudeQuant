# ClaudeQuant

从 `ClaudeQuant.zip` 整理出的事件合约研究和模拟盘。保留 MFPI、RSI、动量、连续同色策略、历史回测、仓位与风控、SQLite 台账、手动模拟做多做空和自动策略。网页默认关闭自动策略。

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

## Linux

`deploy/claudequant.service` 使用独立的 systemd 服务，程序目录为 `/opt/claudequant/current`。服务配置置于 `/etc/claudequant/config.toml`，数据库与急停文件置于服务状态目录 `/var/lib/claudequant`。运行控制台的用户需能读取配置，程序只监听本机。

服务器配置为 `18765` 端口时，在访问者的电脑上打开 SSH 转发：

```bash
ssh -N -L 18765:127.0.0.1:18765 用户名@服务器地址
```

保持 SSH 窗口打开，再访问 [转发后的控制台](http://127.0.0.1:18765/)。
