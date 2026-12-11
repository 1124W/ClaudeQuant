"""AQT：覆盖率约束的选择性预测（自适应分位数阈值）事件合约策略。

依据 Hao, Chen, Qi (2026) "Coverage-Constrained Selective Prediction for Short-Horizon
Cryptocurrency Event Contracts via Adaptive Quantile Thresholds", Algorithms 19(8):704,
doi:10.3390/a19080704。需要 numpy、pandas；训练 LightGBM 模型另需 lightgbm。
"""
