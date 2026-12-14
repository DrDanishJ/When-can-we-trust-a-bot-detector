"""Step 13 - second-round review checks (paper Sections 4.1, 5.3, 5.4 and 5.6).

Run one part at a time with --part, or all parts with --part all.

  members     tables/r2_artifact_members.csv    which artifact-prone features (A) and which new IBD features can be
                                                computed on each dataset, and their intersection
  common      tables/r2_audit_common.csv        audit on the features usable on all three datasets: models retrained
                                                on that common set; attribution share of A restricted to it, joint
                                                permutation loss and loss after retraining without it
  disjoint    tables/r2_cross_disjoint.csv      cross-dataset and in-dataset F1 without the new IBD features that lie
                                                outside A (so that this removal and the removal of A share no feature)
  overlap     tables/r2_pair_overlap.csv        accounts shared by the train and test side of every transfer pair
  crawl       tables/r2_crawl_window.csv        Cresci-17 crawl dates per group, and the comparison between the
                                                genuine accounts and the bot groups crawled closest to them in time
  recal       tables/r2_recal_sweep.csv         recalibration under shift for a sweep of labeled target accounts per
                                                class, at alpha 0.05 and 0.10, with the degenerate sizes marked
  lsabre      tables/r2_lsabre_selection.csv    whether the 1,000 LSABRE source bots differ from the other TwiBot-20
                                                bots on the tweet features, and the rewriting results as absolute AUCs
                                                and drops relative to the original accounts
  variance    tables/r2_coverage_variance.csv   coverage variation due to re-partitioning (model fixed) versus refitting
                                                (between seeds), per dataset, alpha and class
  figure      figures/fig9_trust_gate_two_datasets  Fig. 9: accuracy-coverage curves on (a) TwiBot-20 (from
                                                results/tables/trust_gate_curve.csv) and (b) Cresci-17 (run steps 8 and
                                                12 on Cresci-17 first, see README section 7)
"""
import _bootstrap  # noqa: F401
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ibd.audit.shortcut import common_features, cross_eval, sdr
from ibd.config import cli
from ibd.explain.core import shap_values
from ibd.extended.audit_ext import COUNTS, joint_permutation
from ibd.extended.crawl_age import cresci17_crawl_age
from ibd.features.registry import artifact_set, new_in_ibd_set
from ibd.features.store import load_features, usable_features
from ibd.metrics import classification_metrics
from ibd.models.zoo import fit_model
from ibd.runs import get_run
from ibd.splits import make_splits
from ibd.uq.conformal import MondrianConformal, set_summary
from ibd.utils import LOG, mean_std, seed_everything, write_table

spec = importlib.util.spec_from_file_location("s11", Path(__file__).with_name("11_shift_ext.py"))
s11 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s11)

N_PERM = 20
TT = ["cresci15", "cresci17", "twibot20"]
N_PER_CLASS = [10, 19, 20, 25, 39, 40, 50, 100, 150, 250]


def _fit(cfg, df, feats, seed):
    seed_everything(seed)
    s = make_splits(df, seed, cfg)
    X, y = df[feats].to_numpy(float), df["label"].to_numpy(int)
    return fit_model(cfg["models"]["explain_model"], seed, cfg, X[s["train"]], y[s["train"]],
                     X[s["select"]], y[s["select"]], feats), s


def _f1(m, df, feats):
    return classification_metrics(df["label"].to_numpy(int), m.predict_proba(df[feats].to_numpy(float))[:, 1])


def degenerate(n, alpha):
    """True when the finite-sample rank ceil((n+1)(1-alpha)) reaches n, i.e. the threshold is the largest score."""
    return int(np.ceil((n + 1) * (1 - alpha))) >= n


# --------------------------------------------------------------------------------------------------- parts
def part_members(cfg):
    A, NEW = set(artifact_set(cfg)), set(new_in_ibd_set())
    usable = {ds: set(usable_features(load_features(cfg, ds))) for ds in TT}
    common = set.intersection(*usable.values())
    rows = []
    for f in sorted(A | NEW):
        rows.append({"feature": f, "artifact_prone": f in A, "new_in_ibd": f in NEW,
                     **{ds: f in usable[ds] for ds in TT}, "in_common_set": f in common})
    t = pd.DataFrame(rows)
    write_table(t, cfg, "r2_artifact_members")
    summ = [{"dataset": ds, "n_usable": len(usable[ds]), "n_A": len(A & usable[ds]),
             "n_new": len(NEW & usable[ds]), "n_A_and_new": len(A & NEW & usable[ds]),
             "n_new_outside_A": len((NEW - A) & usable[ds])} for ds in TT]
    summ.append({"dataset": "common to all three", "n_usable": len(common), "n_A": len(A & common),
                 "n_new": len(NEW & common), "n_A_and_new": len(A & NEW & common),
                 "n_new_outside_A": len((NEW - A) & common)})
    s = pd.DataFrame(summ)
    write_table(s, cfg, "r2_artifact_members_summary")
    print(t.to_string(index=False)); print(s.to_string(index=False))
    print("A in common set:", sorted(A & common))
    print("A & NEW:", sorted(A & NEW)); print("NEW - A:", sorted(NEW - A))


def part_common(cfg):
    A = set(artifact_set(cfg))
    common = set.intersection(*(set(usable_features(load_features(cfg, ds))) for ds in TT))
    rows = []
    for ds in TT:
        df = load_features(cfg, ds)
        feats = [f for f in usable_features(df) if f in common]
        sets = {"A (common)": [f for f in feats if f in A],
                "A + counts (common)": [f for f in feats if f in A or f in COUNTS]}
        per = {k: {"sdr": [], "pf1": [], "pauc": [], "rm": []} for k in sets}
        base = []
        for seed in cfg["models"]["seeds"]:
            m, s = _fit(cfg, df, feats, seed)
            te = df.iloc[s["test"]]
            Xte, yte = te[feats].to_numpy(float), te["label"].to_numpy(int)
            b = _f1(m, te, feats)["f1"]; base.append(b)
            sv = shap_values(m, Xte[: cfg["explain"]["shap_max_samples"]], df.iloc[s["train"]][feats].to_numpy(float), cfg)
            for k, S in sets.items():
                jp = joint_permutation(m, Xte, yte, feats, S, N_PERM, 100 + seed)
                rest = [f for f in feats if f not in set(S)]
                m2, _ = _fit(cfg, df, rest, seed)
                per[k]["sdr"].append(sdr(sv, feats, S)); per[k]["pf1"].append(jp["delta_F1"])
                per[k]["pauc"].append(jp["delta_AUC"]); per[k]["rm"].append(_f1(m2, te, rest)["f1"] - b)
        for k, v in per.items():
            rows.append({"dataset": ds, "set": k, "n_features_model": len(feats), "n_in_set": len(sets[k]),
                         "F1_common_model": mean_std(base), "SDR": mean_std(v["sdr"]),
                         "perm_delta_F1": mean_std(v["pf1"]), "perm_delta_AUC": mean_std(v["pauc"]),
                         "retrain_delta_F1": mean_std(v["rm"])})
        LOG.info("common-set audit %s done", ds)
    t = pd.DataFrame(rows); write_table(t, cfg, "r2_audit_common"); print(t.to_string(index=False))
    print("A in common set:", sorted(A & common))


def part_disjoint(cfg):
    A, NEW = set(artifact_set(cfg)), set(new_in_ibd_set())
    outside = NEW - A
    frames = {ds: load_features(cfg, ds) for ds in TT}
    c17_no_ff = frames["cresci17"][frames["cresci17"]["group"] != "fake_followers"].reset_index(drop=True)
    rows = []
    # in-dataset
    for ds in TT:
        df = frames[ds]; feats = usable_features(df)
        rest = [f for f in feats if f not in outside]
        d = []
        for seed in cfg["models"]["seeds"]:
            m, s = _fit(cfg, df, feats, seed); m2, _ = _fit(cfg, df, rest, seed)
            te = df.iloc[s["test"]]
            d.append(_f1(m2, te, rest)["f1"] - _f1(m, te, feats)["f1"])
        rows.append({"train": ds, "test": ds, "n_removed": len(set(feats) & outside), "F1_all": "",
                     "F1_without_new_outside_A": "", "delta_in_dataset": mean_std(d)})
    # cross-dataset, same protocol as Table 9
    for a in TT:
        for b in TT:
            if a == b:
                continue
            tr = c17_no_ff if (a == "cresci17" and b == "cresci15") else frames[a]
            fa, fb = usable_features(tr), set(usable_features(frames[b]))
            common = [f for f in fa if f in fb]
            rest = [f for f in common if f not in outside]
            f_all, f_rest = [], []
            for seed in cfg["models"]["seeds"]:
                te = frames[b].iloc[make_splits(frames[b], seed, cfg)["test"]]
                if a == "cresci15" and b == "cresci17":
                    te = te[te["group"] != "fake_followers"]
                m, _ = _fit(cfg, tr, common, seed); m2, _ = _fit(cfg, tr, rest, seed)
                f_all.append(_f1(m, te, common)["f1"]); f_rest.append(_f1(m2, te, rest)["f1"])
            rows.append({"train": a, "test": b, "n_removed": len(set(common) & outside), "F1_all": mean_std(f_all),
                         "F1_without_new_outside_A": mean_std(f_rest), "delta_in_dataset": ""})
            LOG.info("disjoint %s -> %s done", a, b)
    t = pd.DataFrame(rows); write_table(t, cfg, "r2_cross_disjoint"); print(t.to_string(index=False))
    print("new outside A:", sorted(outside))


def part_overlap(cfg):
    frames = {ds: load_features(cfg, ds) for ds in TT + ["fox8"]}
    ids = {ds: set(f["account_id"].astype(str)) for ds, f in frames.items()}
    c17_no_ff = set(frames["cresci17"].loc[frames["cresci17"]["group"] != "fake_followers", "account_id"].astype(str))
    rows = []
    for a in TT:
        for b in TT + ["fox8"]:
            if a == b:
                continue
            ia, ib = ids[a], ids[b]
            if a == "cresci17" and b == "cresci15":
                ia = c17_no_ff
            if a == "cresci15" and b == "cresci17":
                ib = c17_no_ff
            rows.append({"train": a, "test": b, "n_train_side": len(ia), "n_test_side": len(ib),
                         "shared_accounts_as_run": len(ia & ib), "shared_accounts_full_sets": len(ids[a] & ids[b])})
    t = pd.DataFrame(rows); write_table(t, cfg, "r2_pair_overlap"); print(t.to_string(index=False))


def part_crawl(cfg):
    ca = cresci17_crawl_age(cfg["paths"]["cresci17"])
    ca["crawl_date"] = pd.to_datetime(ca["crawled_at"], unit="s")
    grp = ca.groupby("group_raw").agg(n=("account_id", "size"), crawl_first=("crawl_date", "min"),
                                      crawl_last=("crawl_date", "max"),
                                      source=("crawl_source", "first")).reset_index()
    write_table(grp, cfg, "r2_crawl_dates"); print(grp.to_string(index=False))
    df = load_features(cfg, "cresci17")
    feats = usable_features(df)
    A = set(artifact_set(cfg))
    comps = {"genuine vs social spambots (crawled Apr-Jun 2014)": ["social_spambots_1", "social_spambots_2", "social_spambots_3"],
             "genuine vs social spambots 2 and 3 (crawled 1-5 May 2014)": ["social_spambots_2", "social_spambots_3"]}
    rows = []
    for name, bots in comps.items():
        sub = df[df["group"].isin(["genuine_accounts"] + bots)].reset_index(drop=True)
        y = sub["label"].to_numpy(int)
        fav = roc_auc_score(y, sub["favourites_count"].fillna(sub["favourites_count"].median()))
        r = {"comparison": name, "n_humans": int((y == 0).sum()), "n_bots": int(y.sum()),
             "AUC_favourites_count": 1 - fav if fav < 0.5 else fav, "favourites_lower_for_bots": fav < 0.5}
        for tag, fs in (("all", feats), ("without_A_counts_period",
                                          [f for f in feats if f not in A and f not in COUNTS
                                           and f not in ("emoji_rate", "avg_urls", "capitalization_rate")])):
            f1, auc = [], []
            for seed in cfg["models"]["seeds"]:
                m, s = _fit(cfg, sub, fs, seed)
                met = _f1(m, sub.iloc[s["test"]], fs); f1.append(met["f1"]); auc.append(met["auc"])
            r[f"F1_{tag}"], r[f"AUC_{tag}"] = mean_std(f1), mean_std(auc)
        rows.append(r)
    t = pd.DataFrame(rows); write_table(t, cfg, "r2_crawl_window"); print(t.to_string(index=False))


def part_recal(cfg):
    s11.N_TARGET = [700]  # fox8-23 has no calibration split: hold out 700 random accounts (about 350 per class)
    rows = []
    pairs = [("cresci17", "twibot20"), ("cresci17", "fox8"), ("twibot20", "cresci17"), ("twibot20", "fox8")]
    for a, b in pairs:
        feats = common_features(cfg, a, b)
        for seed in cfg["models"]["seeds"]:
            _, model, _, _ = cross_eval(cfg, a, b, seed, feats)
            pool, te = s11.target_pools(cfg, b, seed)
            pt, yt = model.predict_proba(te[feats].to_numpy(float)), te["label"].to_numpy(int)
            ok = pt.argmax(1) == yt
            pp, yp = model.predict_proba(pool[feats].to_numpy(float)), pool["label"].to_numpy(int)
            rng = np.random.default_rng(900 + seed)
            for alpha in cfg["conformal"]["alphas"]:
                for n in N_PER_CLASS:
                    if min((yp == 0).sum(), (yp == 1).sum()) < n:
                        continue
                    for draw in range(10):
                        idx = np.concatenate([rng.choice(np.where(yp == c)[0], n, replace=False) for c in (0, 1)])
                        sets = MondrianConformal().fit(pp[idx], yp[idx], alpha).predict_set(pt)
                        r = set_summary(sets, yt); single = sets.sum(1) == 1
                        rows.append({"train": a, "test": b, "alpha": alpha, "n_per_class": n, "seed": seed,
                                     "draw": draw, "degenerate": degenerate(n, alpha),
                                     "coverage_bot": r["coverage_bot"], "coverage_human": r["coverage_human"],
                                     "ambiguous_rate": r["ambiguous_rate"], "empty_rate": r["empty_rate"],
                                     "singleton_rate": r["singleton_rate"],
                                     "acc_singleton": ok[single].mean() if single.any() else np.nan})
        LOG.info("recal sweep %s -> %s done", a, b)
    d = pd.DataFrame(rows)
    write_table(d, cfg, "r2_recal_sweep_per_draw")
    cols = ["coverage_bot", "coverage_human", "ambiguous_rate", "empty_rate", "singleton_rate", "acc_singleton"]
    out = d.groupby(["train", "test", "alpha", "n_per_class", "degenerate"]).agg(
        {c: mean_std for c in cols}).reset_index()
    write_table(out, cfg, "r2_recal_sweep"); print(out.to_string(index=False))
    mn = [{"alpha": al, "smallest_non_degenerate_n_per_class": next(n for n in range(1, 1000) if not degenerate(n, al))}
          for al in cfg["conformal"]["alphas"]]
    write_table(pd.DataFrame(mn), cfg, "r2_recal_min_n"); print(pd.DataFrame(mn))


def part_lsabre(cfg):
    tw = load_features(cfg, "twibot20")
    lsab = load_features(cfg, "lsabre")
    feats = [f for f in s11.text_features(usable_features(tw)) if f in set(usable_features(lsab))]
    rows, smd_rows = [], []
    for seed in cfg["models"]["seeds"]:
        _, model, te, _ = cross_eval(cfg, "twibot20", "lsabre", seed, feats)
        s = make_splits(tw, seed, cfg)
        test = tw.iloc[s["test"]]
        hum = test[test["label"] == 0]
        groups = {"TwiBot-20 test bots not in LSABRE": test[(test["label"] == 1) & (test["in_lsabre"] == 0)],
                  "TwiBot-20 test bots in LSABRE (166)": test[(test["label"] == 1) & (test["in_lsabre"] == 1)],
                  "all 1,000 LSABRE source bots (TwiBot-20 values)": tw[tw["in_lsabre"] == 1],
                  "all other TwiBot-20 bots": tw[(tw["label"] == 1) & (tw["in_lsabre"] == 0)]}
        ph = model.predict_proba(hum[feats].to_numpy(float))[:, 1]
        for g, fr in groups.items():
            pb = model.predict_proba(fr[feats].to_numpy(float))[:, 1]
            y = np.r_[np.zeros(len(ph)), np.ones(len(pb))]
            rows.append({"seed": seed, "bots": g, "n_bots": len(fr), "AUC_vs_test_humans": roc_auc_score(y, np.r_[ph, pb]),
                         "mean_bot_score": float(pb.mean())})
    t = pd.DataFrame(rows).groupby("bots", sort=False).agg(n_bots=("n_bots", "first"),
                                                           AUC_vs_test_humans=("AUC_vs_test_humans", mean_std),
                                                           mean_bot_score=("mean_bot_score", mean_std)).reset_index()
    write_table(t, cfg, "r2_lsabre_selection"); print(t.to_string(index=False))
    # standardized mean differences, LSABRE source bots vs other TwiBot-20 bots, on the tweet features
    lb, ob = tw[tw["in_lsabre"] == 1], tw[(tw["label"] == 1) & (tw["in_lsabre"] == 0)]
    for f in feats:
        a, b = lb[f].astype(float), ob[f].astype(float)
        sd = np.sqrt((a.var() + b.var()) / 2)
        smd_rows.append({"feature": f, "mean_lsabre": a.mean(), "mean_other_bots": b.mean(),
                         "SMD": (a.mean() - b.mean()) / sd if sd > 0 else 0.0})
    smd = pd.DataFrame(smd_rows).sort_values("SMD", key=np.abs, ascending=False)
    write_table(smd, cfg, "r2_lsabre_smd"); print(smd.head(10).to_string(index=False))
    print("features with |SMD| > 0.1:", int((smd["SMD"].abs() > 0.1).sum()), "of", len(smd),
          "; > 0.2:", int((smd["SMD"].abs() > 0.2).sum()))
    # drops relative to the original accounts (from step 11)
    ex = pd.read_csv(Path(cfg["paths"]["results"]).parent / "results" / "tables" / "ext_lsabre_text_only.csv") \
        if (Path(cfg["paths"]["results"]).parent / "results" / "tables" / "ext_lsabre_text_only.csv").exists() else None
    if ex is not None:
        ex = ex[ex["model"] == "tweet-only"].copy()
        num = lambda v: float(str(v).split(" ")[0])
        orig = [num(v) for g, v in zip(ex["test"], ex["auc"]) if "original" in g.lower()]
        if orig:
            ex["AUC"] = ex["auc"].map(num); ex["drop_vs_original"] = ex["AUC"] - orig[0]
            write_table(ex[["test", "AUC", "drop_vs_original", "recall", "ambiguous_rate"]], cfg, "r2_lsabre_drops")
            print(ex[["test", "AUC", "drop_vs_original"]].to_string(index=False))


def part_variance(cfg):
    rows = []
    for ds in TT:
        for seed in cfg["models"]["seeds"]:
            run = get_run(cfg, ds, seed)
            pc, yc = run.model.predict_proba(run.X("calib")), run.y("calib")
            pt, yt = run.model.predict_proba(run.X("test")), run.y("test")
            P, Y = np.vstack([pc, pt]), np.r_[yc, yt]
            ncal = {c: int((yc == c).sum()) for c in (0, 1)}
            rng = np.random.default_rng(1000 + seed)
            for alpha in cfg["conformal"]["alphas"]:
                orig = set_summary(MondrianConformal().fit(pc, yc, alpha).predict_set(pt), yt)
                cov = {0: [], 1: []}
                for _ in range(1000):
                    cal_idx, te_idx = [], []
                    for c in (0, 1):
                        idx = rng.permutation(np.where(Y == c)[0])
                        cal_idx.append(idx[:ncal[c]]); te_idx.append(idx[ncal[c]:])
                    ci, ti = np.concatenate(cal_idx), np.concatenate(te_idx)
                    r = set_summary(MondrianConformal().fit(P[ci], Y[ci], alpha).predict_set(P[ti]), Y[ti])
                    cov[0].append(r["coverage_human"]); cov[1].append(r["coverage_bot"])
                for c, name in ((1, "bot"), (0, "human")):
                    rows.append({"dataset": ds, "alpha": alpha, "class": name, "seed": seed,
                                 "coverage_original": orig[f"coverage_{name}"],
                                 "partition_mean": float(np.mean(cov[c])), "partition_sd": float(np.std(cov[c]))})
        LOG.info("variance %s done", ds)
    d = pd.DataFrame(rows); write_table(d, cfg, "r2_coverage_variance_per_seed")
    out = []
    for (ds, al, c), g in d.groupby(["dataset", "alpha", "class"], sort=False):
        within = float(np.mean(g["partition_sd"] ** 2)); between = float(np.var(g["partition_mean"], ddof=1))
        out.append({"dataset": ds, "alpha": al, "class": c, "n_seeds_refit": len(g),
                    "table11_mean": g["coverage_original"].mean(), "sd_original_over_seeds": g["coverage_original"].std(ddof=1),
                    "sd_partition_within_model": np.sqrt(within), "sd_between_refits": np.sqrt(between),
                    "share_var_partition": within / (within + between),
                    "mean_over_partitions": g["partition_mean"].mean(),
                    "min_seed_partition_mean": g["partition_mean"].min()})
    t = pd.DataFrame(out); write_table(t, cfg, "r2_coverage_variance"); print(t.to_string(index=False))


def part_figure(cfg):
    """Fig. 9 with two panels: (a) TwiBot-20 (step 8 curves) and (b) Cresci-17 (step 8 run with
    --set trust_gate.dataset=cresci17 --suffix _cresci17)."""
    import matplotlib.pyplot as plt
    from ibd import plots
    root = Path(cfg["paths"]["results"]).parent
    src = {"(a) TwiBot-20": root / "results" / "tables" / "trust_gate_curve.csv",
           "(b) Cresci-17": Path(cfg["paths"]["results"]) / "tables" / "trust_gate_curve_cresci17.csv"}
    styles = [(plots.BLUE, "-", "o"), (plots.ORANGE, "--", "s"), (plots.AQUA, ":", "^"), (plots.MUTED, "-.", "D")]
    pols = ["confidence only", "singleton only", "singleton + DAUC <= tau", "confidence + DAUC <= tau"]
    plt.rcParams["font.serif"] = ["Times New Roman", "FreeSerif", "DejaVu Serif"]
    fig, axes = plt.subplots(2, 1, figsize=(4.2, 6.2))
    for ax, (title, f) in zip(axes, src.items()):
        cr = pd.read_csv(f)
        g = cr.groupby(["policy", "target"], sort=False).mean(numeric_only=True).reset_index()
        for p, (c, ls, mk) in zip(pols, styles):
            h = g[g.policy == p].sort_values("coverage")
            ax.plot(h["coverage"], h["accuracy"], color=c, ls=ls, lw=2, marker=mk, ms=4, label=p)
        ax.set_title(title, loc="left", color=plots.INK)
        ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.3f"))
        ax.set_xlabel("test coverage (share of accounts decided automatically)")
        ax.set_ylabel("test accuracy on retained accounts")
    axes[0].legend(loc="lower left", fontsize=8)
    axes[1].yaxis.set_major_locator(plt.MultipleLocator(0.005))
    fig.tight_layout()
    out = Path(cfg["paths"]["results"]) / "figures" / "fig9_trust_gate_two_datasets"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out) + ".png", dpi=300, bbox_inches="tight"); fig.savefig(str(out) + ".pdf", bbox_inches="tight")
    LOG.info("wrote %s.png/.pdf", out)


PARTS = {"members": part_members, "common": part_common, "disjoint": part_disjoint, "overlap": part_overlap,
         "crawl": part_crawl, "recal": part_recal, "lsabre": part_lsabre, "variance": part_variance, "figure": part_figure}


def main():
    def extra(ap):
        ap.add_argument("--part", default="all", help="one of: " + ", ".join(PARTS) + ", all")
    cfg, args = cli(__doc__, extra)
    for name, fn in PARTS.items():
        if args.part in (name, "all"):
            LOG.info("=== part %s", name); fn(cfg)


if __name__ == "__main__":
    main()
