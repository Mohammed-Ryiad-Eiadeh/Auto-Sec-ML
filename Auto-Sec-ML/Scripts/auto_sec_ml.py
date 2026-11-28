#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Auto-Sec-ML: Multi-Label Meta-Learning for Defense-Strategy Recommendation
==========================================================================
Extension of Auto-Sec-HF.  Instead of ONE Top-1 label per attack graph, every
graph is labelled with a SET of near-optimal allocation strategies:

    strategy j is relevant for graph i  <=>  CR[i,j] >= tau * max_j CR[i,j]   (near-optimal)
                                             OR  j is among the Top-k strategies of graph i

Pipeline
  1. Load the 100-graph Meta-Learning (features) CSV + Performance-Matrix CSV
  2. Build the multi-label "Meta2Label-ML" dataset  <GraphID, Features, Strategy Set>
  3. Train multi-label learners  (BR, LP, CC | ML-XGBoost, ML-NN, ML-kNN)
     + single-label Auto-Sec-HF-style references (SL-XGBoost, SL-CART, Global Best, Prior)
  4. Evaluate: Accuracy (subset / Hit@1), Hamming loss, Precision@K, Recall@K,
     Coverage error, Ranking loss, Avg cost reduction (CR), Regret
  5. Save datasets / predictions / result tables as CSV

Usage
  python auto_sec_ml.py                       # 100 graphs, default folders
  python auto_sec_ml.py --size 1000           # optional: the 1000-graph files
  python auto_sec_ml.py --data_dir DIR --out_dir DIR
"""
import argparse
import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import coverage_error, label_ranking_loss
from sklearn.model_selection import train_test_split
from sklearn.multioutput import ClassifierChain
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------
# 0. Configuration
# --------------------------------------------------------------------------
MAIN_SEED = 12345                      # same split seed as Auto-Sec-HF (60/40)
REPEAT_SEEDS = list(range(10))         # 10 extra random splits for robust mean +/- std
TEST_SIZE = 0.40
TAU, TOPK_RULE = 0.95, 3               # label rule: CR >= 0.95*best  OR  Top-3
KS = (1, 3, 5)                         # K for Precision@K / Recall@K
THRESH = 0.5                           # probability threshold for predicted sets


def short_name(col):
    """Readable strategy names, e.g. degreeCentralityWithInDegreeNodes -> Degree+InDeg."""
    fixed = {"riskBasedDefence": "RiskBased", "defenceInDepth": "DefInDepth",
             "behavioralDefender": "Behavioral", "minCut": "MinCut"}
    if col in fixed:
        return fixed[col]
    rk = {"betweenness": "Betw", "harmonic": "Harm", "degree": "Deg",
          "katz": "Katz", "TR": "TR", "PR": "PR"}
    al = {"InDegreeNodes": "InDeg", "AdjacentNodes": "Adj",
          "MarkovBlanket": "MB", "MinCut": "MinCut"}
    r, a = col.split("CentralityWith")
    return f"{rk[r]}+{al[a]}"


# --------------------------------------------------------------------------
# 1. Data loading
# --------------------------------------------------------------------------
def load_data(data_dir, size):
    meta = pd.read_csv(os.path.join(data_dir, f"MetaLearning_{size}_Graphs.csv"))
    perf = pd.read_csv(os.path.join(data_dir, f"Performance_Matrix_{size}_Graphs.csv"))
    meta = meta.dropna(how="all").reset_index(drop=True)          # file has blank trailing rows
    meta = meta.rename(columns={meta.columns[0]: "GraphID"})
    meta["GraphID"] = meta["GraphID"].astype(str)
    perf["GraphID"] = perf["GraphID"].astype(str)
    assert set(meta.GraphID) == set(perf.GraphID), "GraphIDs differ between files"
    perf = perf.set_index("GraphID").loc[meta.GraphID]            # align row order
    feat_cols = [c for c in meta.columns if c not in ("GraphID", "Class")]
    return meta, perf, feat_cols


def preprocess_features(X):
    """Log-compress heavy-tailed counts; graphSeverity (~1e-80) -> log10."""
    X = X.copy()
    for c in X.columns:
        X[c] = (np.log10(np.clip(X[c], 1e-300, None)) if c == "graphSeverity"
                else np.log1p(X[c]))
    return X.values.astype(float)


# --------------------------------------------------------------------------
# 2. Multi-label (strategy-set) construction
# --------------------------------------------------------------------------
def build_label_matrix(P, rule="union", tau=TAU, k=TOPK_RULE):
    """P: (n_graphs, n_strategies) cost reduction (%).  Returns binary Y."""
    best = P.max(axis=1, keepdims=True)
    near = P >= tau * best                                        # near-optimal rule
    topk = np.zeros_like(near)
    idx = np.argsort(-P, axis=1, kind="stable")[:, :k]            # Top-k rule
    np.put_along_axis(topk, idx, True, axis=1)
    return {"threshold": near, "topk": topk, "union": near | topk}[rule].astype(int)


# --------------------------------------------------------------------------
# 3. Learners
# --------------------------------------------------------------------------
class MLkNN:
    """ML-kNN (Zhang & Zhou, 2007): kNN + Bayesian posterior per label."""

    def __init__(self, k=10, s=1.0):
        self.k, self.s = k, s

    def fit(self, X, Y):
        n, L = Y.shape
        self.k_ = min(self.k, n - 1)
        self.Y_ = Y
        self.nn_ = NearestNeighbors(n_neighbors=self.k_ + 1).fit(X)
        nb = self.nn_.kneighbors(X, return_distance=False)[:, 1:]      # drop self
        C = Y[nb].sum(axis=1)                                          # neighbour counts (n, L)
        self.prior1_ = (self.s + Y.sum(0)) / (2 * self.s + n)
        self.c1_ = np.zeros((L, self.k_ + 1))
        self.c0_ = np.zeros((L, self.k_ + 1))
        for j in range(L):
            for r, y in zip(C[:, j], Y[:, j]):
                (self.c1_ if y else self.c0_)[j, r] += 1
        return self

    def predict_proba(self, X):
        nb = self.nn_.kneighbors(X, n_neighbors=self.k_, return_distance=False)
        C = self.Y_[nb].sum(axis=1)
        n, L = C.shape
        out = np.zeros((n, L))
        for j in range(L):
            r = C[:, j]
            p1 = self.prior1_[j] * (self.s + self.c1_[j, r]) / (
                self.s * (self.k_ + 1) + self.c1_[j].sum())
            p0 = (1 - self.prior1_[j]) * (self.s + self.c0_[j, r]) / (
                self.s * (self.k_ + 1) + self.c0_[j].sum())
            out[:, j] = p1 / (p1 + p0)
        return out


def _rf(seed):
    return RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)


def multilabel_scores(name, Xtr, Ytr, Xte, seed):
    """Fit one multi-label learner and return (scores[n_test, L], optional hard predictions)."""
    n, L = len(Xte), Ytr.shape[1]
    # labels that are constant in training cannot be learned -> constant score (0 or 1)
    active = np.where((Ytr.sum(0) > 0) & (Ytr.sum(0) < len(Ytr)))[0]
    scores = np.tile(np.round(Ytr.mean(0)), (n, 1)).astype(float)
    hard = None
    Ya = Ytr[:, active]

    if name == "BR-RF":                                  # Binary Relevance: one RF per label
        for j, col in enumerate(active):
            scores[:, col] = _rf(seed).fit(Xtr, Ya[:, j]).predict_proba(Xte)[:, 1]

    elif name == "CC-RF":                                # Classifier Chain: labels fed forward
        rng = np.random.RandomState(seed)
        cc = ClassifierChain(_rf(seed), order=rng.permutation(len(active)),
                             random_state=seed).fit(Xtr, Ya)
        scores[:, active] = cc.predict_proba(Xte)

    elif name == "LP-RF":                                # Label Powerset: each label-set = 1 class
        keys = np.array(["".join(map(str, r)) for r in Ytr])
        clf = _rf(seed).fit(Xtr, keys)
        combos = np.array([[int(ch) for ch in k] for k in clf.classes_])
        proba = clf.predict_proba(Xte)
        scores = proba @ combos                          # marginal label probability
        hard = combos[proba.argmax(1)]                   # predicted whole set

    elif name == "ML-XGB":                               # native multi-label XGBoost
        m = XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.1, subsample=0.9,
                          tree_method="hist", random_state=seed, n_jobs=4, verbosity=0)
        scores[:, active] = m.fit(Xtr, Ya).predict_proba(Xte)

    elif name == "ML-NN":                                # multi-label MLP (sigmoid outputs)
        m = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=3000, alpha=1e-2,
                          random_state=seed)
        scores[:, active] = m.fit(Xtr, Ya).predict_proba(Xte)

    elif name == "ML-kNN":
        scores[:, active] = MLkNN(k=10).fit(Xtr, Ya).predict_proba(Xte)

    elif name == "Prior-Freq":                           # trivial: train label frequencies
        scores = np.tile(Ytr.mean(0), (n, 1))
    else:
        raise ValueError(name)
    return scores, hard


def singlelabel_scores(name, Xtr, ytr_top1, Xte, Ptr, seed, n_labels):
    """Auto-Sec-HF style references: ONE strategy per graph (Top-1 label)."""
    if name == "GlobalBest":                             # best average CR on training graphs
        return np.tile(Ptr.mean(0), (len(Xte), 1))
    le = LabelEncoder().fit(ytr_top1)
    y = le.transform(ytr_top1)
    if name == "SL-XGB":
        m = XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.1, tree_method="hist",
                          random_state=seed, n_jobs=4, verbosity=0, num_class=len(le.classes_)
                          if len(le.classes_) > 2 else None)
    else:                                                # SL-CART
        m = DecisionTreeClassifier(random_state=seed)
    pr = m.fit(Xtr, y).predict_proba(Xte)
    scores = np.zeros((len(Xte), n_labels))
    scores[:, le.classes_] = pr
    return scores


ML_MODELS = ["BR-RF", "LP-RF", "CC-RF", "ML-XGB", "ML-NN", "ML-kNN"]
REF_MODELS = ["SL-XGB", "SL-CART", "GlobalBest", "Prior-Freq"]


# --------------------------------------------------------------------------
# 4. Metrics
# --------------------------------------------------------------------------
def to_sets(scores, hard=None):
    """Predicted label set: prob >= 0.5 (never empty: falls back to the top-1 label)."""
    pred = hard.copy() if hard is not None else (scores >= THRESH).astype(int)
    empty = pred.sum(1) == 0
    pred[empty, scores[empty].argmax(1)] = 1
    return pred


def evaluate(scores, pred, Y, Pte, single=False):
    """All classification-, ranking- and security-metrics for one model on the test graphs."""
    n, L = Y.shape
    rank = np.argsort(-scores, axis=1, kind="stable")
    top1 = rank[:, 0]
    out = {}
    # ---- classification metrics ------------------------------------------------------
    out["SubsetAcc"] = np.mean((pred == Y).all(1))                       # exact set match
    out["Hit@1(Acc)"] = Y[np.arange(n), top1].mean()                     # Auto-Sec-HF accuracy analogue
    out["HammingLoss"] = np.mean(pred != Y)
    for K in KS:
        hits = np.take_along_axis(Y, rank[:, :K], 1).sum(1)
        out[f"P@{K}"] = np.mean(hits / K)
        out[f"R@{K}"] = np.mean(hits / Y.sum(1))
    # ---- ranking metrics ---------------------------------------------------------------
    out["CoverageErr"] = coverage_error(Y, scores)
    out["RankingLoss"] = label_ranking_loss(Y, scores)
    # ---- security metrics --------------------------------------------------------------
    best = Pte.max(1)
    cr_top = Pte[np.arange(n), top1]                                     # defender runs the Top-1 recommendation
    out["AvgCR_top1(%)"] = cr_top.mean()
    out["Regret(pp)"] = (best - cr_top).mean()                           # CR_best - CR_pred  (>=0)
    out["NearOptRate"] = np.mean(cr_top >= TAU * best)                   # picked strategy within 5% of best
    if not single:
        # defender evaluates only the predicted SET (|set| << 27) and keeps the best one
        masked = np.where(pred == 1, Pte, -np.inf)
        cr_set_best = masked.max(1)
        out["AvgCR_bestOfSet(%)"] = cr_set_best.mean()
        out["Regret_bestOfSet(pp)"] = (best - cr_set_best).mean()
        out["AvgCR_setMean(%)"] = np.array([Pte[i, pred[i] == 1].mean() for i in range(n)]).mean()
    else:
        out["AvgCR_bestOfSet(%)"] = out["AvgCR_top1(%)"]
        out["Regret_bestOfSet(pp)"] = out["Regret(pp)"]
        out["AvgCR_setMean(%)"] = out["AvgCR_top1(%)"]
    out["AvgSetSize"] = pred.sum(1).mean()
    out["TrueSetSize"] = Y.sum(1).mean()
    return out


# --------------------------------------------------------------------------
# 5. One experiment (one split)
# --------------------------------------------------------------------------
def run_split(X, Y, P, top1_names, strat_cols, seed, models, keep_preds=False, ids=None):
    idx = np.arange(len(X))
    tr, te = train_test_split(idx, test_size=TEST_SIZE, random_state=seed)
    sc = StandardScaler().fit(X[tr])
    Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
    Ytr, Yte, Ptr, Pte = Y[tr], Y[te], P[tr], P[te]
    prior = Ytr.mean(0)
    tiebreak = 1e-6 * prior                                     # deterministic tie-breaking by label prior
    col_idx = {c: i for i, c in enumerate(strat_cols)}
    res, preds = {}, []
    for m in models:
        single = m in ("SL-XGB", "SL-CART", "GlobalBest")
        if m in ML_MODELS or m == "Prior-Freq":
            s, hard = multilabel_scores(m, Xtr, Ytr, Xte, seed)
        else:
            ytr1 = np.array([col_idx[c] for c in top1_names[tr]])
            s, hard = singlelabel_scores(m, Xtr, ytr1, Xte, Ptr, seed, Y.shape[1]), None
        s = s + tiebreak
        if single:                                              # single-label models predict only their Top-1
            pred = np.zeros_like(Yte)
            pred[np.arange(len(te)), s.argmax(1)] = 1
        else:
            pred = to_sets(s, hard)
        res[m] = evaluate(s, pred, Yte, Pte, single=single)
        if keep_preds:
            for r, g in enumerate(te):
                rk = np.argsort(-s[r], kind="stable")[:3]
                preds.append({
                    "GraphID": ids[g], "Model": m,
                    "TrueSet": "|".join(short_name(strat_cols[j]) for j in np.where(Yte[r])[0]),
                    "PredictedSet": "|".join(short_name(strat_cols[j]) for j in np.where(pred[r])[0]),
                    "Top3Ranked": "|".join(short_name(strat_cols[j]) for j in rk),
                    "BestStrategy": short_name(strat_cols[Pte[r].argmax()]),
                    "CR_best(%)": round(Pte[r].max(), 3),
                    "CR_top1_pred(%)": round(Pte[r, rk[0]], 3),
                    "Regret(pp)": round(Pte[r].max() - Pte[r, rk[0]], 3),
                    "SetExactMatch": int((pred[r] == Yte[r]).all()),
                })
    # oracle row (upper bound of what a perfect multi-label model gets)
    res["Oracle"] = evaluate(Yte * 1.0 + 1e-6 * Pte / 100, Yte, Yte, Pte)
    return res, preds


def summarize(results):
    """list of {model: metrics} -> (mean DataFrame, std DataFrame)."""
    frames = [pd.DataFrame(r).T for r in results]
    arr = np.stack([f.values for f in frames])
    cols, idx = frames[0].columns, frames[0].index
    return (pd.DataFrame(arr.mean(0), index=idx, columns=cols),
            pd.DataFrame(arr.std(0), index=idx, columns=cols))


# --------------------------------------------------------------------------
# 6. Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="/mnt/project")
    ap.add_argument("--out_dir", default="/mnt/user-data/outputs")
    ap.add_argument("--size", default="100", choices=["100", "1000"])
    ap.add_argument("--no_sensitivity", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    sfx = f"_{a.size}"

    meta, perf, feat_cols = load_data(a.data_dir, a.size)
    strat_cols = list(perf.columns)
    P = perf.values.astype(float)
    ids = meta.GraphID.values
    X = preprocess_features(meta[feat_cols])
    top1_names = meta["Class"].values
    agree = np.mean(np.array(strat_cols)[P.argmax(1)] == top1_names)
    print(f"[data] {len(meta)} graphs, {len(feat_cols)} features, {len(strat_cols)} strategies; "
          f"CSV 'Class' == argmax(perf) for {agree:.0%} graphs (rest are exact ties)")

    # ---------- multi-label dataset (Meta2Label-ML) -------------------------------------
    Y = build_label_matrix(P, "union")
    short = [short_name(c) for c in strat_cols]
    ds = meta[["GraphID"] + feat_cols].copy()
    ds["Top1Strategy(AutoSecHF)"] = [short_name(c) for c in top1_names]
    ds["StrategySet"] = ["|".join(np.array(short)[Y[i] == 1]) for i in range(len(Y))]
    ds["SetSize"] = Y.sum(1)
    ds["BestCR(%)"] = P.max(1).round(4)
    ds["MinCRInSet(%)"] = [P[i, Y[i] == 1].min().round(4) for i in range(len(Y))]
    for j, s in enumerate(short):                                # binary indicator columns
        ds[f"Y_{s}"] = Y[:, j]
    ds.to_csv(os.path.join(a.out_dir, f"Auto_Sec_ML_MultiLabel_Dataset{sfx}.csv"), index=False)

    stats = pd.DataFrame({"Strategy": short, "TimesInSet": Y.sum(0),
                          "Freq(%)": (100 * Y.mean(0)).round(1),
                          "TimesTop1(AutoSecHF)": [int((top1_names == c).sum()) for c in strat_cols]}
                         ).sort_values("TimesInSet", ascending=False)
    stats.to_csv(os.path.join(a.out_dir, f"label_statistics{sfx}.csv"), index=False)
    print("\n[labels] set size: mean %.2f, median %d, min %d, max %d | labels ever used: %d / %d"
          % (Y.sum(1).mean(), np.median(Y.sum(1)), Y.sum(1).min(), Y.sum(1).max(),
             (Y.sum(0) > 0).sum(), Y.shape[1]))
    print("[labels] label cardinality %.2f, density %.3f" % (Y.sum(1).mean(), Y.mean()))
    print(stats.head(12).to_string(index=False))

    models = ML_MODELS + REF_MODELS

    # ---------- main experiment: 60/40 split with seed 12345 ----------------------------
    res, preds = run_split(X, Y, P, top1_names, strat_cols, MAIN_SEED, models, True, ids)
    main_df = pd.DataFrame(res).T.round(4)
    main_df.to_csv(os.path.join(a.out_dir, f"results_main_seed{MAIN_SEED}{sfx}.csv"))
    pd.DataFrame(preds).to_csv(os.path.join(a.out_dir, f"multilabel_predictions_seed{MAIN_SEED}{sfx}.csv"),
                               index=False)

    # ---------- repeated random splits (mean +/- std) ------------------------------------
    reps = [run_split(X, Y, P, top1_names, strat_cols, s, models)[0] for s in REPEAT_SEEDS]
    mean_df, std_df = summarize(reps)
    mean_df.round(4).to_csv(os.path.join(a.out_dir, f"results_10splits_mean{sfx}.csv"))
    std_df.round(4).to_csv(os.path.join(a.out_dir, f"results_10splits_std{sfx}.csv"))
    pretty = mean_df.round(3).astype(str) + " ± " + std_df.round(3).astype(str)
    pretty.to_csv(os.path.join(a.out_dir, f"results_10splits_mean_pm_std{sfx}.csv"))

    # ---------- Wilcoxon signed-rank tests across the 10 splits (paired by split) ---------
    # Compares every learner against the three references. Direction: negative mean diff on a
    # "lower is better" metric (regret, Hamming, ranking loss) means the learner is better.
    wrows = []
    tested = ["Regret_bestOfSet(pp)", "Regret(pp)", "HammingLoss", "RankingLoss", "P@3"]
    for mod in ML_MODELS:
        for ref in ["Prior-Freq", "GlobalBest", "SL-XGB"]:
            for met in tested:
                d = np.array([r[mod][met] - r[ref][met] for r in reps])
                try:
                    p = wilcoxon(d).pvalue
                except ValueError:                                   # all differences are zero
                    p = 1.0
                wrows.append({"Model": mod, "Reference": ref, "Metric": met,
                              "MeanDiff(model-ref)": d.mean(), "WinsOutOf10":
                              int((d > 0).sum() if met == "P@3" else (d < 0).sum()),
                              "p_value": p, "Significant(p<0.05)": p < 0.05})
    wil = pd.DataFrame(wrows).round(4)
    wil.to_csv(os.path.join(a.out_dir, f"wilcoxon_tests{sfx}.csv"), index=False)

    pd.set_option("display.width", 250, "display.max_columns", 40)
    show1 = ["SubsetAcc", "Hit@1(Acc)", "HammingLoss", "P@1", "P@3", "P@5", "R@1", "R@3", "R@5",
             "CoverageErr", "RankingLoss"]
    show2 = ["AvgCR_top1(%)", "Regret(pp)", "NearOptRate", "AvgCR_bestOfSet(%)",
             "Regret_bestOfSet(pp)", "AvgSetSize"]
    print(f"\n===== MAIN SPLIT (seed {MAIN_SEED}) — classification / ranking =====")
    print(main_df[show1].to_string())
    print(f"\n===== MAIN SPLIT (seed {MAIN_SEED}) — security =====")
    print(main_df[show2].to_string())
    print("\n===== 10 RANDOM SPLITS (mean) — classification / ranking =====")
    print(mean_df[show1].round(3).to_string())
    print("\n===== WILCOXON (10 splits): learner vs Prior-Freq, best-of-set regret & Hamming =====")
    print(wil[wil.Metric.isin(["Regret_bestOfSet(pp)", "HammingLoss"]) &
              (wil.Reference == "Prior-Freq")].to_string(index=False))
    print("\n===== 10 RANDOM SPLITS (mean ± std) — security =====")
    print(pretty[show2].to_string())

    # ---------- sensitivity of the label rule ---------------------------------------------
    if not a.no_sensitivity:
        rows = []
        configs = [("union", 0.95, 3), ("threshold", 0.95, 3), ("topk", 0.95, 3),
                   ("union", 0.90, 3), ("union", 0.98, 3), ("union", 0.95, 5)]
        sens_models = ["BR-RF", "CC-RF", "ML-XGB", "ML-NN", "ML-kNN", "SL-XGB"]
        for rule, tau, k in configs:
            Yc = build_label_matrix(P, rule, tau, k)
            rr = [run_split(X, Yc, P, top1_names, strat_cols, s, sens_models)[0] for s in REPEAT_SEEDS]
            m_, _ = summarize(rr)
            for mod in sens_models:
                rows.append({"Rule": rule, "tau": tau, "k": k, "AvgSetSize(true)": Yc.sum(1).mean(),
                             "Model": mod, **m_.loc[mod, ["HammingLoss", "P@3", "R@3", "RankingLoss",
                                                          "AvgCR_top1(%)", "Regret(pp)",
                                                          "AvgCR_bestOfSet(%)", "AvgSetSize"]].to_dict()})
        sens = pd.DataFrame(rows).round(4)
        sens.to_csv(os.path.join(a.out_dir, f"sensitivity_label_rule{sfx}.csv"), index=False)
        print("\n===== SENSITIVITY to label rule (10 splits, mean) =====")
        print(sens.pivot_table(index=["Rule", "tau", "k", "AvgSetSize(true)"], columns="Model",
                               values="Regret(pp)").round(3).to_string())

    print(f"\nAll files written to {a.out_dir}")


if __name__ == "__main__":
    main()
