# ---------------------------------------------------------------------------
# How cross-validation shapes what a toxicity model seems to have learned
#
# A synthetic demonstration: a small dataset that reproduces four constraints of
# real toxicological data, then the same random forest validated three ways.
#
# Produces: tox_synthetic_dataset.csv, loco_per_class.csv, cv_strategies.png
# Runtime : about 4 minutes (the permutation-importance step dominates).
#
# Requires: numpy, pandas, scikit-learn, matplotlib
# ---------------------------------------------------------------------------

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold, GroupKFold, LeaveOneGroupOut
from sklearn.metrics import (balanced_accuracy_score, f1_score,
                             matthews_corrcoef)
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).parent
SEED = 20261204

DESC = ["logP", "MW", "HBD", "HBA", "TPSA", "arom_rings"]
CLASSES = ["organophosphate", "chlorophenol", "aromatic_amine",
           "pyrethroid", "aliphatic_alcohol", "nitroaromatic"]
N_PER_CLASS = [78, 62, 55, 41, 38, 26]

# Each class sits in its own region of descriptor space.
CENTRES = {
    "organophosphate":   (2.8, 290, 0.4, 5.0, 65, 1.0),
    "chlorophenol":      (3.6, 180, 1.0, 1.2, 25, 1.0),
    "aromatic_amine":    (2.1, 165, 1.6, 1.8, 40, 1.4),
    "pyrethroid":        (5.9, 395, 0.2, 3.5, 52, 2.0),
    "aliphatic_alcohol": (1.4, 120, 1.0, 1.1, 22, 0.0),
    "nitroaromatic":     (2.5, 205, 0.5, 3.8, 78, 1.3),
}
SPREADS = np.array([0.55, 35, 0.5, 0.8, 10, 0.4])

# A shared mode of action per class, not deducible from the descriptors alone.
CLASS_EFFECT = {"organophosphate": 2.0, "chlorophenol": 0.9, "aromatic_amine": 0.2,
                "pyrethroid": 1.5, "aliphatic_alcohol": -2.2, "nitroaromatic": 0.6}


def build_dataset(seed=SEED):
    # Returns (compounds, rows). Call order fixes the random draws: do not
    # reorder the rng calls or the dataset changes.
    rng = np.random.default_rng(seed)

    recs = []
    for cls, n in zip(CLASSES, N_PER_CLASS):
        d = rng.normal(np.array(CENTRES[cls], float), SPREADS, size=(n, 6))
        recs += [[cls, *d[i]] for i in range(n)]
    cmp_df = pd.DataFrame(recs, columns=["chem_class"] + DESC)
    for col in ["HBD", "HBA", "arom_rings"]:
        cmp_df[col] = cmp_df[col].clip(0).round()
    cmp_df["compound_id"] = [f"C{i:04d}" for i in range(len(cmp_df))]

    # Ground truth. The compound-specific term stands for everything the
    # descriptors do not encode, which is why the descriptors are a partial
    # proxy rather than a complete one.
    logP_z = (cmp_df.logP - cmp_df.logP.mean()) / cmp_df.logP.std()
    tpsa_z = (cmp_df.TPSA - cmp_df.TPSA.mean()) / cmp_df.TPSA.std()
    idio = rng.normal(0, 1.30, len(cmp_df))
    eta = (0.75 + 1.10 * logP_z - 0.40 * tpsa_z
           + cmp_df.chem_class.map(CLASS_EFFECT) + idio)
    cmp_df["p_toxic"] = 1 / (1 + np.exp(-eta))

    # The leak: a use label that tracks the OUTCOME, not the chemistry.
    # This is the curation artefact Schuer et al. (2023) keep out of ADORE.
    p_bio = 1 / (1 + np.exp(-(2.2 * (cmp_df.p_toxic - 0.55) * 4)))
    cmp_df["use_category"] = np.where(
        rng.random(len(cmp_df)) < p_bio, "biocide",
        rng.choice(["solvent", "dye_intermediate"], len(cmp_df)))

    # Repeat testing: most compounds tested once or twice, a few dozens of
    # times, as in the ADORE dataset.
    n_reps = 1 + rng.poisson(1.2, len(cmp_df))
    heavy = rng.random(len(cmp_df)) < 0.06
    n_reps[heavy] = rng.integers(25, 95, heavy.sum())
    cmp_df["n_tests"] = n_reps

    rows = []
    for _, r in cmp_df.iterrows():
        for _ in range(int(r.n_tests)):
            rows.append({"compound_id": r.compound_id, "chem_class": r.chem_class,
                         **{d: r[d] for d in DESC},
                         "use_category": r.use_category,
                         "toxic": int(rng.random() < r.p_toxic)})
    return cmp_df, pd.DataFrame(rows)


def design(df, with_leak):
    X = df[DESC].copy()
    if with_leak:
        for u in sorted(df.use_category.unique()):
            X[f"use_{u}"] = (df.use_category == u).astype(int)
    return X.values


def feat_names(df, with_leak):
    n = list(DESC)
    if with_leak:
        n += [f"use_{u}" for u in sorted(df.use_category.unique())]
    return n


def rf():
    return RandomForestClassifier(n_estimators=400, min_samples_leaf=2,
                                  random_state=0, n_jobs=-1)


def out_of_fold(df, splitter, groups, with_leak):
    # Predictions are pooled across folds, then scored once.
    X, y = design(df, with_leak), df.toxic.values
    pred = np.empty(len(y), dtype=int)
    for tr, te in splitter.split(X, y, groups):
        pred[te] = clone(rf()).fit(X[tr], y[tr]).predict(X[te])
    return y, pred


def scores(y, p):
    return {"bal_acc": balanced_accuracy_score(y, p),
            "F1": f1_score(y, p),
            "MCC": matthews_corrcoef(y, p)}


def perm_imp_oof(df, splitter, groups, with_leak):
    # Permutation importance measured on held-out folds, as Burgoon et al.
    # (2023) describe for opening a black box.
    X, y = design(df, with_leak), df.toxic.values
    acc = []
    for tr, te in splitter.split(X, y, groups):
        m = clone(rf()).fit(X[tr], y[tr])
        r = permutation_importance(m, X[te], y[te], n_repeats=15,
                                   random_state=0, scoring="balanced_accuracy")
        acc.append(r.importances_mean)
    return pd.Series(np.mean(acc, axis=0), index=feat_names(df, with_leak))


def main():
    cmp_df, data = build_dataset()
    data.to_csv(OUT / "tox_synthetic_dataset.csv", index=False)

    print("=" * 70)
    print("DATASET")
    print("=" * 70)
    print(f"compounds         : {len(cmp_df)}")
    print(f"experimental rows : {len(data)}")
    print(f"tests per compound: median {int(cmp_df.n_tests.median())}, "
          f"max {int(cmp_df.n_tests.max())}")
    print(f"toxic rows        : {100 * data.toxic.mean():.1f} %")

    schemes = {
        "A. random (rows)":       (StratifiedKFold(5, shuffle=True, random_state=0), None),
        "B. by compound":         (GroupKFold(5), data.compound_id.values),
        "C. leave-one-class-out": (LeaveOneGroupOut(), data.chem_class.values),
    }

    print("\n" + "=" * 70)
    print("EFFECT OF THE SPLITTING SCHEME (descriptors only)")
    print("=" * 70)
    res_clean = {}
    for name, (sp, g) in schemes.items():
        res_clean[name] = scores(*out_of_fold(data, sp, g, False))
        s = res_clean[name]
        print(f"{name:24s} bal.acc {s['bal_acc']:.3f}  F1 {s['F1']:.3f}  "
              f"MCC {s['MCC']:.3f}")

    print("\n" + "=" * 70)
    print("EFFECT OF THE LEAKY FEATURE (use_category)")
    print("=" * 70)
    res_leak = {}
    for name, (sp, g) in schemes.items():
        res_leak[name] = scores(*out_of_fold(data, sp, g, True))
        b, a = res_leak[name]["MCC"], res_clean[name]["MCC"]
        print(f"{name:24s} MCC {a:.3f} -> {b:.3f}  ({b - a:+.3f})")

    sk = StratifiedKFold(5, shuffle=True, random_state=0)
    shared = [np.mean([c in set(data.compound_id.values[tr])
                       for c in data.compound_id.values[te]])
              for tr, te in sk.split(data, data.toxic)]
    print(f"\nRandom split: {100 * np.mean(shared):.1f} % of test rows concern "
          f"a compound already seen in training.")

    print("\n" + "=" * 70)
    print("PERMUTATION IMPORTANCE (drop in balanced accuracy)")
    print("=" * 70)
    tab = pd.DataFrame({
        "clean / by compound":   perm_imp_oof(data, GroupKFold(5), data.compound_id.values, False),
        "leaky / by compound":   perm_imp_oof(data, GroupKFold(5), data.compound_id.values, True),
        "leaky / leave-class-out": perm_imp_oof(data, LeaveOneGroupOut(), data.chem_class.values, True),
    })
    print(tab.round(3).to_string())

    print("\n" + "=" * 70)
    print("LEAVE-ONE-CLASS-OUT, CLASS BY CLASS")
    print("=" * 70)
    X, Xl = design(data, False), design(data, True)
    y, g = data.toxic.values, data.chem_class.values
    Z = StandardScaler().fit_transform(X)
    out = []
    for tr, te in LeaveOneGroupOut().split(X, y, g):
        p_clean = clone(rf()).fit(X[tr], y[tr]).predict(X[te])
        p_leak = clone(rf()).fit(Xl[tr], y[tr]).predict(Xl[te])
        d = np.sqrt(((Z[te][:, None, :] - Z[tr][None, :, :]) ** 2).sum(-1)).min(1)
        out.append({"held_out_class": g[te][0], "n_rows": len(te),
                    "pct_toxic": round(100 * y[te].mean(), 1),
                    "median_dist": round(float(np.median(d)), 2),
                    "bal_acc_clean": round(balanced_accuracy_score(y[te], p_clean), 3),
                    "bal_acc_leaky": round(balanced_accuracy_score(y[te], p_leak), 3)})
    loco = pd.DataFrame(out).sort_values("median_dist").reset_index(drop=True)
    print(loco.to_string(index=False))
    loco.to_csv(OUT / "loco_per_class.csv", index=False)

    make_figure(res_clean, res_leak, schemes, tab, loco)
    print(f"\nWritten to {OUT}: tox_synthetic_dataset.csv, loco_per_class.csv, "
          f"cv_strategies.png")


def make_figure(res_clean, res_leak, schemes, tab, loco):
    TEAL, CORAL, GREY = "#2A7F8E", "#D1603D", "#9A9A9A"
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
                         "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "legend.frameon": False,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlelocation": "left", "figure.dpi": 400,
                         "savefig.dpi": 400, "savefig.bbox": "tight"})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0))

    # a: the split changes the score, and the leak only pays under the strictest
    ax = axes[0]
    clean = [res_clean[k]["MCC"] for k in schemes]
    leaky = [res_leak[k]["MCC"] for k in schemes]
    xx = np.arange(3)
    ax.bar(xx - 0.21, clean, width=0.34, color=TEAL, label="descriptors only")
    ax.bar(xx + 0.21, leaky, width=0.34, color=CORAL, label="+ use category")
    for i in range(3):
        # where the two bars are nearly equal, stagger the labels so they do
        # not collide; otherwise put each above its own bar
        if abs(clean[i] - leaky[i]) < 0.05:
            top = max(clean[i], leaky[i])
            y_clean, y_leaky = top + 0.022, top + 0.075
        else:
            y_clean, y_leaky = clean[i] + 0.022, leaky[i] + 0.022
        ax.text(i - 0.21, y_clean, f"{clean[i]:.3f}", ha="center", fontsize=7)
        ax.text(i + 0.21, y_leaky, f"{leaky[i]:.3f}", ha="center", fontsize=7)
    ax.set_xticks(xx)
    ax.set_xticklabels(["Random\n(rows)", "By\ncompound", "Leave-one-\nclass-out"])
    ax.set_ylabel("MCC (pooled out-of-fold)")
    ax.set_ylim(0, 0.72)
    ax.legend(loc="upper right", bbox_to_anchor=(1.12, 1.0))
    ax.set_title("Stricter splits, lower scores")

    # b: the pooled score hides a per-class failure
    ax = axes[1]
    SHORT = {"nitroaromatic": "nitroarom.", "aromatic_amine": "arom. amine",
             "chlorophenol": "chlorophenol", "organophosphate": "organophosph.",
             "aliphatic_alcohol": "alcohol", "pyrethroid": "pyrethroid"}
    xx = np.arange(len(loco))
    ax.plot(xx, loco.bal_acc_clean, "o-", color=TEAL, ms=5)
    ax.plot(xx, loco.bal_acc_leaky, "s--", color=CORAL, ms=5)
    ax.axhline(0.5, color=GREY, lw=0.9, ls=":")
    ax.text(4.55, 0.437, "chance", color=GREY, fontsize=7, ha="left")
    ax.set_xticks(xx)
    ax.set_xticklabels([SHORT[c] for c in loco.held_out_class],
                       rotation=35, ha="right", fontsize=7)
    ax.set_xlim(-0.45, len(loco) - 0.55)
    ax.set_ylabel("balanced accuracy")
    ax.set_ylim(0.33, 0.78)
    ax.set_title("Per class, near chance")

    # c: the leak displaces the real driver
    ax = axes[2]
    feats = ["logP", "MW", "HBD", "use_biocide"]
    clean_v = [0 if pd.isna(tab.loc[f, "clean / by compound"])
               else tab.loc[f, "clean / by compound"] for f in feats]
    leak_v = [tab.loc[f, "leaky / by compound"] for f in feats]
    yy = np.arange(len(feats))
    ax.barh(yy + 0.19, clean_v, height=0.36, color=TEAL)
    ax.barh(yy - 0.19, leak_v, height=0.36, color=CORAL)
    ax.set_yticks(yy)
    ax.set_yticklabels(feats)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.115)
    ax.set_xlabel("drop in balanced accuracy")
    ax.set_title("The leak displaces lipophilicity")

    for ax, letter in zip(axes, "abc"):
        ax.text(-0.18, 1.02, letter, transform=ax.transAxes,
                fontweight="bold", fontsize=10, va="bottom")
    fig.tight_layout()
    fig.savefig(OUT / "cv_strategies.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
