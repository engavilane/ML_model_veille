"""
Case study: how the data-splitting scheme changes the measured performance
of a QSAR classifier on a real toxicological dataset.

Dataset : Tox21, estrogen receptor assay (NR-ER), a public benchmark.
Features: Morgan fingerprints (radius 2, 2048 bits).
Model   : random forest classifier (300 trees).
Compared: 5-fold cross-validation repeated 5 times under three splitting
          schemes - random, by Murcko scaffold, and by Murcko scaffold with
          acyclic compounds kept as separate groups.
"""

import numpy as np, pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import (matthews_corrcoef, f1_score, accuracy_score,
                             roc_auc_score, recall_score, precision_score)

RDLogger.DisableLog("rdApp.*")
OUT  = "/home/claude/cas"
DATA = "/tmp/claude-0/-home-claude/2edefd5b-b321-56c6-87db-71bcf2605b17/scratchpad/data/tox21.csv"
ENDPOINT, N_REPEATS, N_FOLDS = "NR-ER", 5, 5

# ------------------------------------------------------------------ data
# Compounds with no measured label for this endpoint are dropped, not
# imputed: a missing value means the assay was not run on that compound,
# which is not the same as a negative result.
df = pd.read_csv(DATA)[["smiles", ENDPOINT]].dropna().reset_index(drop=True)
mols = [Chem.MolFromSmiles(s) for s in df.smiles]
ok   = [i for i, m in enumerate(mols) if m is not None]
df, mols = df.iloc[ok].reset_index(drop=True), [mols[i] for i in ok]

gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
fps = [gen.GetFingerprint(m) for m in mols]                   # for similarity
X   = np.array([gen.GetFingerprintAsNumPy(m) for m in mols], dtype=np.uint8)
y   = df[ENDPOINT].astype(int).values

# The Murcko scaffold strips side chains and keeps the ring systems plus the
# linkers between them. It stands here for the "chemical class" of a compound.
# An acyclic compound has no ring system, so its scaffold is the empty string.
scaffolds = pd.Series([MurckoScaffold.MurckoScaffoldSmiles(mol=m) for m in mols])
acyclic   = (scaffolds == "").values

groups_scaffold = pd.factorize(scaffolds)[0]
# Repaired variant: every acyclic compound becomes its own group instead of
# being merged into one block of a quarter of the dataset.
groups_repaired = groups_scaffold.copy()
groups_repaired[acyclic] = groups_scaffold.max() + 1 + np.arange(acyclic.sum())

print(f"{ENDPOINT}: {len(y)} compounds, {y.sum()} active ({100*y.mean():.1f}%)")
print(f"distinct scaffolds: {scaffolds.nunique()}  |  acyclic compounds: "
      f"{acyclic.sum()} ({100*acyclic.mean():.1f}%)")
counts = scaffolds.value_counts()
print(f"two largest classes (acyclic, benzene) cover "
      f"{100*counts.head(2).sum()/len(scaffolds):.1f}% of the data")

# ------------------------------------------------------- similarity probe
def nearest_train_similarity(train_idx, test_idx):
    """Max Tanimoto similarity of each test compound to the training set."""
    train_fps = [fps[i] for i in train_idx]
    return [max(DataStructs.BulkTanimotoSimilarity(fps[j], train_fps))
            for j in test_idx]

# ------------------------------------------------------------ evaluation
def evaluate(splits, sim_on_first=N_FOLDS):
    """Fit and score one model per fold. The similarity probe is expensive,
    so it is run on the first repeat only (`sim_on_first` folds)."""
    rows, sims, comp = [], [], []
    for k, (train_idx, test_idx) in enumerate(splits):
        clf  = RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                      random_state=0).fit(X[train_idx], y[train_idx])
        pred = clf.predict(X[test_idx])
        prob = clf.predict_proba(X[test_idx])[:, 1]
        rows.append(dict(
            accuracy  = accuracy_score(y[test_idx], pred),
            roc_auc   = roc_auc_score(y[test_idx], prob),
            precision = precision_score(y[test_idx], pred, zero_division=0),
            recall    = recall_score(y[test_idx], pred, zero_division=0),
            f1        = f1_score(y[test_idx], pred, zero_division=0),
            mcc       = matthews_corrcoef(y[test_idx], pred)))
        comp.append(dict(n_test=len(test_idx), pct_active=100*y[test_idx].mean()))
        if k < sim_on_first:
            sims.extend(nearest_train_similarity(train_idx, test_idx))
    return pd.DataFrame(rows), np.array(sims), pd.DataFrame(comp)

def build(kind):
    out = []
    for seed in range(N_REPEATS):
        if kind == "random":
            out += list(StratifiedKFold(N_FOLDS, shuffle=True,
                                        random_state=seed).split(X, y))
        else:
            g = groups_scaffold if kind == "scaffold" else groups_repaired
            out += list(GroupKFold(N_FOLDS, shuffle=True,
                                   random_state=seed).split(X, y, g))
    return out

SCHEMES = {"random": "Random", "scaffold": "By scaffold",
           "repaired": "By scaffold, acyclic kept separate"}
results = {}
for key, label in SCHEMES.items():
    res, sim, comp = evaluate(build(key))
    results[key] = (res, sim, comp)
    res.to_csv(f"{OUT}/folds_{key}.csv", index=False)
    np.save(f"{OUT}/sim_{key}.npy", sim)
    print(f"\n--- {label}")
    print(f"fold size {comp.n_test.min():.0f}-{comp.n_test.max():.0f}, "
          f"actives {comp.pct_active.min():.1f}-{comp.pct_active.max():.1f}%, "
          f"mean similarity to nearest training compound {sim.mean():.3f}")
    print(res.agg(['mean', 'std']).round(3).to_string())

summary = pd.concat(
    {label: results[k][0].agg(['mean', 'std']).T.round(3)
     for k, label in SCHEMES.items()}, axis=1)
summary.to_csv(f"{OUT}/summary.csv")
print("\n", summary.to_string())
