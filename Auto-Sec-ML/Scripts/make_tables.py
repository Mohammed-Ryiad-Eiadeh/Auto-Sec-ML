#!/usr/bin/env python3
"""Generates every results table (tables/*.tex) and figure (figures/*.pdf) of the paper
directly from the CSV files in data/, so no number is typed by hand.
Run from the project root:  python3 scripts/make_tables.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D, T, F = "data", "tables", "figures"
os.makedirs(T, exist_ok=True)
os.makedirs(F, exist_ok=True)
matplotlib.rcParams.update({"pdf.fonttype": 42, "font.size": 8})

ORDER = ["BR-RF", "LP-RF", "CC-RF", "ML-XGB", "ML-NN", "ML-kNN",
         "SL-XGB", "SL-CART", "GlobalBest", "Prior-Freq", "Oracle"]
NAME = {"BR-RF": "BR (RF)", "LP-RF": "LP (RF)", "CC-RF": "CC (RF)", "ML-XGB": "ML-XGBoost",
        "ML-NN": "ML-NN", "ML-kNN": "ML-kNN", "SL-XGB": "SL-XGBoost", "SL-CART": "SL-CART",
        "GlobalBest": "Global Best", "Prior-Freq": "Prior Freq.", "Oracle": "Oracle"}
LOWER = {"HammingLoss", "CoverageErr", "RankingLoss", "Regret(pp)", "Regret_bestOfSet(pp)"}
NOBOLD = {"AvgSetSize"}
DEC = {"CoverageErr": 2, "AvgCR_top1(%)": 2, "Regret(pp)": 2, "AvgCR_bestOfSet(%)": 2,
       "Regret_bestOfSet(pp)": 2, "AvgCR_setMean(%)": 2, "AvgSetSize": 2}
HDR = {"SubsetAcc": r"Subset acc.$\uparrow$", "Hit@1(Acc)": r"Hit@1$\uparrow$",
       "HammingLoss": r"Hamming$\downarrow$", "P@3": r"P@3$\uparrow$", "P@5": r"P@5$\uparrow$",
       "R@1": r"R@1$\uparrow$", "R@3": r"R@3$\uparrow$", "R@5": r"R@5$\uparrow$",
       "CoverageErr": r"Cov. err.$\downarrow$", "RankingLoss": r"Rank. loss$\downarrow$",
       "AvgCR_top1(%)": r"CR top-ranked (\%)$\uparrow$", "Regret(pp)": r"Regret top-ranked$\downarrow$",
       "NearOptRate": r"Near-opt. rate$\uparrow$", "AvgCR_bestOfSet(%)": r"CR best-of-set (\%)$\uparrow$",
       "Regret_bestOfSet(pp)": r"\textbf{Regret best-of-set}$\downarrow$",
       "AvgCR_setMean(%)": r"CR set mean (\%)$\uparrow$", "AvgSetSize": "Set size"}
CLS = ["SubsetAcc", "Hit@1(Acc)", "HammingLoss", "P@3", "P@5", "R@1", "R@3", "R@5",
       "CoverageErr", "RankingLoss"]
SEC = ["AvgCR_top1(%)", "Regret(pp)", "NearOptRate", "AvgCR_bestOfSet(%)",
       "Regret_bestOfSet(pp)", "AvgCR_setMean(%)", "AvgSetSize"]
CLS_A = ["SubsetAcc", "Hit@1(Acc)", "HammingLoss", "CoverageErr", "RankingLoss"]
CLS_B = ["P@3", "P@5", "R@1", "R@3", "R@5"]


def fmt(v, col):
    return f"{v:.{DEC.get(col, 3)}f}"


def table(mean, std, cols, fname):
    """Write a booktabs tabular; best learner/reference value per column in bold."""
    rows = [m for m in ORDER if m in mean.index]
    best = {}
    for c in cols:
        if c in NOBOLD:
            continue
        v = mean.loc[[m for m in rows if m != "Oracle"], c].round(DEC.get(c, 3))
        best[c] = v.min() if c in LOWER else v.max()
    out = [r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\toprule",
           "Method & " + " & ".join(HDR[c] for c in cols) + r" \\", r"\midrule"]
    for m in rows:
        if m in ("SL-XGB", "Oracle"):
            out.append(r"\midrule")
        cells = []
        for c in cols:
            s = fmt(mean.loc[m, c], c)
            if std is not None:
                s += r"\,$\pm$\," + fmt(std.loc[m, c], c)
            if c in best and m != "Oracle" and round(mean.loc[m, c], DEC.get(c, 3)) == best[c]:
                s = r"\textbf{" + s + "}"
            cells.append(s)
        out.append(NAME[m] + " & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}}"]
    open(os.path.join(T, fname), "w").write("\n".join(out) + "\n")


for sz in ["100", "1000"]:
    mm = pd.read_csv(f"{D}/results_main_seed12345_{sz}.csv", index_col=0)
    sm = pd.read_csv(f"{D}/results_10splits_mean_{sz}.csv", index_col=0)
    ss = pd.read_csv(f"{D}/results_10splits_std_{sz}.csv", index_col=0)
    table(mm, None, CLS, f"main{sz}_cls.tex")
    table(mm, None, SEC, f"main{sz}_sec.tex")
    table(sm, ss, CLS_A, f"split{sz}_clsA.tex")
    table(sm, ss, CLS_B, f"split{sz}_clsB.tex")
    table(sm, ss, SEC, f"split{sz}_sec.tex")

# ------------------------------------------------------------ Wilcoxon tables
PRETTY_METRIC = {"Regret_bestOfSet(pp)": "Best-of-set regret", "Regret(pp)": "Top-ranked regret",
                 "HammingLoss": "Hamming loss", "RankingLoss": "Ranking loss", "P@3": "P@3"}
ML = ["BR-RF", "LP-RF", "CC-RF", "ML-XGB", "ML-NN", "ML-kNN"]


def pv(p):
    return r"\textbf{" + f"{p:.3f}" + "}" if p < 0.05 else f"{p:.3f}"


body = [r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
        r" & \multicolumn{4}{c}{Best-of-set regret (pp)} & \multicolumn{4}{c}{Hamming loss} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r" & \multicolumn{2}{c}{vs.\ Prior Freq.} & \multicolumn{2}{c}{vs.\ SL-XGBoost} & "
        r"\multicolumn{2}{c}{vs.\ Prior Freq.} & \multicolumn{2}{c}{vs.\ SL-XGBoost} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
        r"Learner & $\Delta$ & $p$ & $\Delta$ & $p$ & $\Delta$ & $p$ & $\Delta$ & $p$ \\"]
for sz, lab in [("100", "100-graph testbed"), ("1000", "1000-graph testbed")]:
    w = pd.read_csv(f"{D}/wilcoxon_tests_{sz}.csv")
    body += [r"\midrule", r"\multicolumn{9}{l}{\textit{" + lab + r"}} \\"]
    for m in ML:
        cells = []
        for met, dec in [("Regret_bestOfSet(pp)", 2), ("HammingLoss", 4)]:
            for ref in ["Prior-Freq", "SL-XGB"]:
                r = w[(w.Model == m) & (w.Reference == ref) & (w.Metric == met)].iloc[0]
                cells += [f"{r['MeanDiff(model-ref)']:+.{dec}f}", pv(r["p_value"])]
        body.append(NAME[m] + " & " + " & ".join(cells) + r" \\")
body += [r"\bottomrule", r"\end{tabular}}"]
open(f"{T}/wilcoxon_body.tex", "w").write("\n".join(body) + "\n")

for sz in ["100", "1000"]:
    w = pd.read_csv(f"{D}/wilcoxon_tests_{sz}.csv")
    head = [r"\toprule", r"Learner & Reference & Metric & $\Delta$ & Wins/10, $p$ \\", r"\midrule"]
    L = [r"{\footnotesize", r"\begin{longtable}{lllrr}",
         f"\\caption{{Complete Wilcoxon signed-rank tests on the {sz}-graph testbed.}}\\label{{tab:wil{sz}}}\\\\"]
    L += head + [r"\endfirsthead"] + head + [r"\endhead"]
    for _, r in w.iterrows():
        dec = 4 if r.Metric in ("HammingLoss", "RankingLoss") else 3
        L.append(f"{NAME[r.Model]} & {NAME[r.Reference]} & {PRETTY_METRIC[r.Metric]} & "
                 f"{r['MeanDiff(model-ref)']:+.{dec}f} & {int(r.WinsOutOf10)}, {pv(r.p_value)} \\\\")
    L += [r"\bottomrule", r"\end{longtable}", "}"]
    open(f"{T}/wilcoxon_full{sz}.tex", "w").write("\n".join(L) + "\n")

# ------------------------------------------------------------ sensitivity (100 graphs)
s = pd.read_csv(f"{D}/sensitivity_label_rule_100.csv")
s["bestCR"] = s["AvgCR_top1(%)"] + s["Regret(pp)"]            # mean best CR over test graphs
s["RegBOS"] = s["bestCR"] - s["AvgCR_bestOfSet(%)"]          # best-of-set regret
cfg = [("union", 0.95, 3), ("threshold", 0.95, 3), ("topk", 0.95, 3),
       ("union", 0.90, 3), ("union", 0.98, 3), ("union", 0.95, 5)]
mods = ["BR-RF", "CC-RF", "ML-XGB", "ML-NN", "ML-kNN", "SL-XGB"]
RULE = {"union": "Union", "threshold": "Threshold", "topk": "Top-$k$"}
L = [r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{lrrr" + "r" * len(mods) + "}", r"\toprule",
     r"Rule & $\tau$ & $k$ & True size & " + " & ".join(NAME[m] for m in mods) + r" \\"]
for title, col in [("Top-ranked regret (pp)", "Regret(pp)"), ("Best-of-set regret (pp)", "RegBOS"),
                   ("Predicted set size", "AvgSetSize")]:
    L += [r"\midrule", r"\multicolumn{" + str(4 + len(mods)) + r"}{l}{\textit{" + title + r"}} \\"]
    for rule, tau, k in cfg:
        sub = s[(s.Rule == rule) & (s.tau == tau) & (s.k == k)]
        vals = [sub[sub.Model == m][col].iloc[0] for m in mods]
        ts = sub["AvgSetSize(true)"].iloc[0]
        L.append(f"{RULE[rule]} & {tau:.2f} & {k} & {ts:.2f} & " + " & ".join(f"{v:.2f}" for v in vals) + r" \\")
L += [r"\bottomrule", r"\end{tabular}}"]
open(f"{T}/sensitivity100.tex", "w").write("\n".join(L) + "\n")

# ------------------------------------------------------------ dataset / label statistics
ds_info = {}
for sz in ["100", "1000"]:
    ds = pd.read_csv(f"{D}/Auto_Sec_ML_MultiLabel_Dataset_{sz}.csv")
    pf = pd.read_csv(f"{D}/Performance_Matrix_{sz}_Graphs.csv").set_index("GraphID")
    Ycols = [c for c in ds.columns if c.startswith("Y_")]
    Y = ds[Ycols].values
    P = pf.loc[ds.GraphID.astype(str)].values
    best = P.max(1, keepdims=True)
    near = (P >= 0.95 * best)
    indeg = [i for i, c in enumerate(Ycols) if c.endswith("+InDeg")]
    ds_info[sz] = dict(n=len(ds), card=Y.sum(1).mean(), dens=Y.mean(), smin=int(Y.sum(1).min()),
                       smed=float(np.median(Y.sum(1))), smax=int(Y.sum(1).max()),
                       used=int((Y.sum(0) > 0).sum()), top1=ds["Top1Strategy(AutoSecHF)"].nunique(),
                       tie=((np.abs(P - best) < 1e-9).sum(1) >= 2).mean(),
                       ge2=(near.sum(1) >= 2).mean(), thr=near.sum(1).mean(),
                       indeg=Y[:, indeg].sum() / Y.sum(), bestcr=P.max(1).mean(), sizes=Y.sum(1))
d1, d2 = ds_info["100"], ds_info["1000"]
rows = [("Attack graphs", f"{d1['n']}", f"{d2['n']}"),
        ("Hand-crafted features / candidate strategies", "23 / 27", "23 / 27"),
        ("Mean best cost reduction (\\%)", f"{d1['bestcr']:.2f}", f"{d2['bestcr']:.2f}"),
        ("Graphs with an exact tie for the best strategy (\\%)", f"{100*d1['tie']:.1f}", f"{100*d2['tie']:.1f}"),
        ("Graphs with $\\geq 2$ strategies within 5\\% of the best (\\%)", f"{100*d1['ge2']:.1f}", f"{100*d2['ge2']:.1f}"),
        ("Mean near-optimal set size (threshold rule only)", f"{d1['thr']:.2f}", f"{d2['thr']:.2f}"),
        ("Mean set size = label cardinality (union rule)", f"{d1['card']:.2f}", f"{d2['card']:.2f}"),
        ("Label density", f"{d1['dens']:.3f}", f"{d2['dens']:.3f}"),
        ("Set size: min / median / max", f"{d1['smin']} / {d1['smed']:.0f} / {d1['smax']}",
         f"{d2['smin']} / {d2['smed']:.0f} / {d2['smax']}"),
        ("Strategies appearing in at least one set", f"{d1['used']} of 27", f"{d2['used']} of 27"),
        ("Distinct single-best (Top-1) labels", f"{d1['top1']}", f"{d2['top1']}"),
        ("Share of label occurrences from In-Degree strategies (\\%)", f"{100*d1['indeg']:.1f}", f"{100*d2['indeg']:.1f}")]
L = [r"\begin{tabular}{lrr}", r"\toprule", r"Property & 100 graphs & 1000 graphs \\", r"\midrule"]
L += [f"{a} & {b} & {c} \\\\" for a, b, c in rows]
L += [r"\bottomrule", r"\end{tabular}"]
open(f"{T}/dataset_stats.tex", "w").write("\n".join(L) + "\n")
pd.DataFrame(ds_info).T.drop(columns="sizes").to_csv(f"{D}/dataset_stats_computed.csv")

l1 = pd.read_csv(f"{D}/label_statistics_100.csv").set_index("Strategy")
l2 = pd.read_csv(f"{D}/label_statistics_1000.csv").set_index("Strategy")
top = list(dict.fromkeys(list(l1.index[:10]) + list(l2.index[:10])))
L = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
     r" & \multicolumn{3}{c}{100 graphs} & \multicolumn{3}{c}{1000 graphs} \\",
     r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
     r"Strategy & In sets & Freq.\ (\%) & Top-1 & In sets & Freq.\ (\%) & Top-1 \\", r"\midrule"]


def lab_cells(r):
    if r is None:
        return ["0", "0.0", "0"]
    return [f"{int(r.TimesInSet)}", f"{r['Freq(%)']:.1f}", f"{int(r['TimesTop1(AutoSecHF)'])}"]


for st in top:
    a = l1.loc[st] if st in l1.index else None
    b = l2.loc[st] if st in l2.index else None
    L.append(st + " & " + " & ".join(lab_cells(a) + lab_cells(b)) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
open(f"{T}/label_freq.tex", "w").write("\n".join(L) + "\n")

# ------------------------------------------------------------ figures
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), sharex=True)
for a, (sz, lab, l) in zip(ax, [("100", "100 graphs", l1), ("1000", "1000 graphs", l2)]):
    n = ds_info[sz]["n"]
    t = l.head(10)[::-1]
    y = np.arange(len(t))
    a.barh(y + 0.2, 100 * t["TimesInSet"] / n, 0.4, label="In strategy set (multi-label)", color="#c0392b")
    a.barh(y - 0.2, 100 * t["TimesTop1(AutoSecHF)"] / n, 0.4, label="Single best (Top-1)", color="#7f8c8d")
    a.set_yticks(y)
    a.set_yticklabels(t.index)
    a.set_title(lab)
    a.set_xlabel("Share of graphs (%)")
ax[0].legend(loc="lower right", fontsize=6.5, frameon=False)
plt.tight_layout()
plt.savefig(f"{F}/fig_labelfreq.pdf")
plt.close()

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.3))
for a, (sz, lab) in zip(ax, [("100", "100 graphs"), ("1000", "1000 graphs")]):
    sizes = ds_info[sz]["sizes"]
    vc = pd.Series(sizes).value_counts().sort_index()
    a.bar(vc.index.astype(str), 100 * vc.values / len(sizes), color="#2c3e50")
    a.set_title(lab)
    a.set_xlabel("Strategy-set size")
    a.set_ylabel("Share of graphs (%)")
    if len(vc) > 12:
        a.set_xticks(range(0, len(vc), 2))
        a.set_xticklabels(vc.index.astype(str)[::2])
plt.tight_layout()
plt.savefig(f"{F}/fig_setsize.pdf")
plt.close()

fig, ax = plt.subplots(2, 2, figsize=(7.4, 4.6))
models = [m for m in ORDER if m != "Oracle"]
cols = ["#c0392b"] * 3 + ["#e67e22"] * 3 + ["#7f8c8d"] * 3 + ["#2980b9"]
for j, (sz, lab) in enumerate([("100", "100 graphs"), ("1000", "1000 graphs")]):
    sm = pd.read_csv(f"{D}/results_10splits_mean_{sz}.csv", index_col=0)
    ss = pd.read_csv(f"{D}/results_10splits_std_{sz}.csv", index_col=0)
    for i, (met, ttl) in enumerate([("Regret_bestOfSet(pp)", "Best-of-set regret (pp)"),
                                    ("Regret(pp)", "Top-ranked regret (pp)")]):
        a = ax[i, j]
        a.bar(range(len(models)), sm.loc[models, met], yerr=ss.loc[models, met], color=cols,
              capsize=2, error_kw={"lw": 0.7})
        a.axhline(sm.loc["Prior-Freq", met], color="#2980b9", ls="--", lw=0.8)
        a.set_xticks(range(len(models)))
        a.set_xticklabels([NAME[m] for m in models], rotation=55, ha="right")
        a.set_title(f"{ttl}, {lab}", fontsize=8)
        a.set_ylabel("pp (lower is better)")
plt.tight_layout()
plt.savefig(f"{F}/fig_regret.pdf")
plt.close()
print("tables and figures written")
print(pd.DataFrame(ds_info).T.drop(columns="sizes").round(3).to_string())
