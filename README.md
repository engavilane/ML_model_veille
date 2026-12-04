# Cross-validation, generalisation and interpretability in toxicological ML

A small, fully synthetic demonstration written for a bibliographic review on the
question: *how does cross-validation affect the generalisation and
interpretability of machine-learning models in toxicology?*

The dataset is **invented**. It is not a toxicological resource and must not be
used as one. Its only purpose is to reproduce, in a setting whose ground truth
is known, four constraints that real toxicological data impose, and to show what
each validation choice does to the result.

## What the dataset encodes

| Constraint | How it is reproduced | Why it matters |
|---|---|---|
| Compounds fall into chemical classes | 6 classes, each clustered in descriptor space, each with its own effect on toxicity | A model may be asked to predict a class it never saw |
| The same compound is tested many times | 1 to 93 tests per compound, labels drawn independently | A random split puts the same compound on both sides |
| Classes are imbalanced | 71 % of rows toxic | Accuracy alone is misleading |
| Curation labels can track the outcome | a "use category" generated from the outcome, not from the chemistry | It inflates scores and distorts explanations |

Toxicity is generated from lipophilicity, polar surface area, a class effect and
a large compound-specific term standing for everything the descriptors do not
capture.

## What the script does

The same random forest (400 trees, identical settings) is validated three ways,
with predictions pooled across held-out folds and scored once:

- **A** random 5-fold over experimental rows
- **B** 5-fold grouped by compound
- **C** leave-one-chemical-class-out

Each is run with and without the leaky use-category label. Permutation
importance is then measured on held-out folds, and the leave-one-class-out
result is broken down class by class.

## Results

| Split | MCC (descriptors only) | MCC (+ use category) |
|---|---|---|
| A. random (rows) | 0.547 | 0.552 |
| B. by compound | 0.390 | 0.387 |
| C. leave-one-class-out | 0.036 | 0.325 |

Three things come out of this:

1. The random split inflates the score, because 91 % of its test rows concern a
   compound already present in training.
2. Holding out a whole chemical class collapses the score to chance.
3. The leaky label is worthless under the lenient splits and highly profitable
   under the strict one, where it makes the model *appear* to extrapolate to
   unseen chemistry. Broken down class by class, balanced accuracy stays between
   0.40 and 0.58 with or without it: the pooled figure hides the failure.

Permutation importance tells the matching story. In the clean model,
lipophilicity dominates. Adding the leaky label cuts its measured importance by
two thirds and promotes the label in its place, although no chemistry changed.

## Limits

The parameters governing how much of the toxicity the descriptors explain were
chosen by hand. A different choice moves every number here, so only the
directions are informative, not the magnitudes. Distance to the nearest training
compound did **not** predict which held-out class would be hardest, so an
applicability-domain measure based on descriptor distance would not have flagged
these failures.

## Running it

```bash
pip install numpy pandas scikit-learn matplotlib
python cv_toxicity_demo.py
```

Takes about four minutes; the permutation-importance step dominates. Seed is
fixed (20261204), so the figures reproduce exactly.

Outputs: `tox_synthetic_dataset.csv`, `loco_per_class.csv`, `cv_strategies.png`.

## References informing the design

- Burgoon, L.D. et al. (2023) *Regul. Toxicol. Pharmacol.* 137, 105311 - class imbalance, black-box models, permutation importance, applicability domain
- Chatterjee, M. & Roy, K. (2022) *SAR QSAR Environ. Res.* 33, 463-484 - mixtures-out and compounds-out cross-validation, lipophilicity
- Kapoor, S. & Narayanan, A. (2023) *Patterns* 4, 100804 - taxonomy of leakage, non-independence, illegitimate features
- Kuca, K. et al. (2026) *Arch. Toxicol.* - external validation, generalisation, explainability
- Racz, A. et al. (2018) *SAR QSAR Environ. Res.* 29, 661-674 - cross-validation variants
- Schuer, C. et al. (2023) *Sci. Data* 10, 718 - ADORE, splits by compound and scaffold, functional-use leakage
- Sheridan, R.P. (2013) *J. Chem. Inf. Model.* 53, 783-790 - random, time and neighbour splits
