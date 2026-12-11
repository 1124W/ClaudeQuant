"""打分模型：LightGBM 多种子集成（论文做法）或 L2 逻辑回归（无 lightgbm 时的后备）。

训练需要 lightgbm；推理不需要——树结构导出成 JSON，用 numpy 向量化遍历，结果与
lightgbm 自身 predict 一致（测试里有对拍）。缺失值在进模型前用训练集中位数填补。
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

# 论文报告的 LightGBM 设置：600 棵树、学习率 0.02、深度 <= 4、<= 15 叶、每叶 >= 8000 样本、
# 列采样 0.5、行采样 0.7、L2 = 60，五个种子取平均。
LGBM_PARAMS = {
    "objective": "binary", "learning_rate": 0.02, "num_leaves": 15, "max_depth": 4,
    "min_data_in_leaf": 8000, "feature_fraction": 0.5, "bagging_fraction": 0.7,
    "bagging_freq": 1, "lambda_l2": 60.0, "verbosity": -1, "use_missing": False,
}
SEEDS = (7, 108, 209, 310, 411)


def _flatten_tree(node: dict, feats: List[int], thr: List[float], left: List[int],
                  right: List[int], leaf: List[float]) -> int:
    """把 lightgbm dump 的嵌套树压成数组。返回节点编号：内部节点 >= 0，叶子为 ~叶编号。"""
    if "leaf_value" in node:
        leaf.append(float(node["leaf_value"]))
        return ~(len(leaf) - 1)
    if node.get("decision_type", "<=") != "<=":
        raise ValueError("只支持数值切分（<=）")
    i = len(feats)
    feats.append(int(node["split_feature"]))
    thr.append(float(node["threshold"]))
    left.append(0)
    right.append(0)
    left[i] = _flatten_tree(node["left_child"], feats, thr, left, right, leaf)
    right[i] = _flatten_tree(node["right_child"], feats, thr, left, right, leaf)
    return i


def export_booster(booster) -> List[dict]:
    trees = []
    for t in booster.dump_model()["tree_info"]:
        feats, thr, left, right, leaf = [], [], [], [], []
        root = _flatten_tree(t["tree_structure"], feats, thr, left, right, leaf)
        trees.append({"root": root, "f": feats, "t": thr, "l": left, "r": right, "v": leaf})
    return trees


class ScoreModel:
    """score(X) -> P(上涨) 的打分器，可序列化为纯 JSON。"""

    def __init__(self, spec: dict):
        self.spec = spec
        self.kind = spec["kind"]
        self.features: List[str] = spec["features"]
        self.medians = np.asarray(spec["medians"], np.float64)
        if self.kind == "lgbm":
            self.ensembles = [[self._arrays(t) for t in trees] for trees in spec["ensembles"]]
        elif self.kind == "logreg":
            self.mean = np.asarray(spec["mean"])
            self.scale = np.asarray(spec["scale"])
            self.coef = np.asarray(spec["coef"])
            self.intercept = float(spec["intercept"])
        else:
            raise ValueError(f"未知模型类型 {self.kind!r}")

    @staticmethod
    def _arrays(t: dict):
        return (int(t["root"]), np.asarray(t["f"], np.int64), np.asarray(t["t"], np.float64),
                np.asarray(t["l"], np.int64), np.asarray(t["r"], np.int64),
                np.asarray(t["v"], np.float64))

    def prepare(self, X: np.ndarray) -> np.ndarray:
        X = np.array(X, dtype=np.float64, copy=True)
        bad = np.isnan(X)
        if bad.any():
            X[bad] = np.take(self.medians, np.nonzero(bad)[1])
        return X

    def raw(self, X: np.ndarray) -> np.ndarray:
        """每个集成成员的原始分（logit），形状 (成员数, 行数)。"""
        X = self.prepare(X)
        if self.kind == "logreg":
            return (((X - self.mean) / self.scale) @ self.coef + self.intercept)[None, :]
        rows = np.arange(len(X))
        out = np.zeros((len(self.ensembles), len(X)))
        for e, trees in enumerate(self.ensembles):
            acc = out[e]
            for root, f, t, l, r, v in trees:
                if root < 0:
                    acc += v[~root]
                    continue
                node = np.full(len(X), root, np.int64)
                active = np.ones(len(X), bool)
                while active.any():
                    idx = node[active]
                    go_left = X[rows[active], f[idx]] <= t[idx]
                    node[active] = np.where(go_left, l[idx], r[idx])
                    active = node >= 0
                acc += v[~node]
        return out

    def score(self, X: np.ndarray) -> np.ndarray:
        """集成成员概率的平均。训练进程里还留着 lightgbm 对象时用它算（快，结果相同）。"""
        boosters = getattr(self, "boosters", None)
        if boosters:
            X = self.prepare(X)
            return np.mean([b.predict(X) for b in boosters], axis=0)
        return (1 / (1 + np.exp(-self.raw(X)))).mean(axis=0)


def train_lgbm(X: np.ndarray, y: np.ndarray, features: Sequence[str], seeds=SEEDS,
               params: Dict = None, num_trees: int = 600, threads: int = 0) -> ScoreModel:
    try:
        import lightgbm as lgb
    except ImportError as e:   # pragma: no cover - 取决于环境
        raise RuntimeError("训练 LightGBM 模型需要先 pip install lightgbm；"
                           "或改用 --model logreg") from e
    p = dict(LGBM_PARAMS, **(params or {}))
    if threads:
        p["num_threads"] = threads
    medians = np.nanmedian(X, axis=0)
    medians = np.where(np.isnan(medians), 0.0, medians)
    Xf = X.astype(np.float64, copy=True)
    bad = np.isnan(Xf)
    Xf[bad] = np.take(medians, np.nonzero(bad)[1])
    ds = lgb.Dataset(Xf, label=y, feature_name=list(features), free_raw_data=False)
    ensembles, boosters = [], []
    for seed in seeds:
        booster = lgb.train(dict(p, seed=seed), ds, num_boost_round=num_trees)
        ensembles.append(export_booster(booster))
        boosters.append(booster)
    model = ScoreModel({"kind": "lgbm", "features": list(features), "medians": medians.tolist(),
                       "ensembles": ensembles, "params": p, "num_trees": num_trees,
                       "seeds": list(seeds)})
    model.boosters = boosters
    return model


def train_logreg(X: np.ndarray, y: np.ndarray, features: Sequence[str], l2: float = 1.0,
                 iters: int = 50) -> ScoreModel:
    """标准化后的 L2 逻辑回归（牛顿法），只依赖 numpy。"""
    medians = np.nanmedian(X, axis=0)
    medians = np.where(np.isnan(medians), 0.0, medians)
    Xf = X.astype(np.float64, copy=True)
    bad = np.isnan(Xf)
    Xf[bad] = np.take(medians, np.nonzero(bad)[1])
    mean, scale = Xf.mean(axis=0), Xf.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    Z = np.hstack([(Xf - mean) / scale, np.ones((len(Xf), 1))])
    w = np.zeros(Z.shape[1])
    reg = np.full(Z.shape[1], l2)
    reg[-1] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(Z @ w)))
        grad = Z.T @ (p - y) + reg * w
        hess = (Z * (p * (1 - p))[:, None]).T @ Z + np.diag(reg)
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return ScoreModel({"kind": "logreg", "features": list(features), "medians": medians.tolist(),
                       "mean": mean.tolist(), "scale": scale.tolist(), "coef": w[:-1].tolist(),
                       "intercept": float(w[-1])})
