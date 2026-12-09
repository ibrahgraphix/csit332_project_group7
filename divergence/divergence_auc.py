"""Group 7's divergence_auc.csv (Week 4, Task 2): does the difference between versions change the AUC?

Recipe from the instructions, for each dataset (our version):
  1. take the study pool from the version's own split file; if it has more than 20,000 rows use a
     stratified random 20,000 (fixed seed);
  2. fit logistic regression and gradient boosting with Component B's settings in a StandardScaler pipeline;
  3. score on the frozen test set, capped at a stratified 10,000 rows, and record the AUC.

Usage: python divergence_auc.py <OUT folder> [dataset ids ...] [--out folder]
"""
import csv, os, sys, time
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------------------------
# COMPONENT B'S SETTINGS, copied from build_results.py in rk4500/CSIT332-Component-B:
#   LogisticRegression(C=1.0, max_iter=1000, random_state=0)
#   HistGradientBoostingClassifier(max_iter=100, random_state=0)      (not GradientBoostingClassifier)
#   TEST_CAP_SIZE = 10_000, TEST_CAP_SEED = 332
# The 20,000-row pool cap uses seed 42, the same single-run seed Group 1 used, so the two groups'
# numbers are comparable.
SETTINGS_CONFIRMED = True
LR_PARAMS = dict(C=1.0, max_iter=1000, random_state=0)
GB_PARAMS = dict(max_iter=100, random_state=0)
# ---------------------------------------------------------------------------------------------
POOL_CAP, TEST_CAP = 20000, 10000
POOL_SEED, TEST_SEED = 42, 332
GROUP = "G7"
SHARED = ["adult", "bank_marketing", "porto_seguro", "aps_failure", "miniboone", "nomao", "higgs"]

args = [a for a in sys.argv[1:]]
dest = None
if "--out" in args:
    i = args.index("--out"); dest = args[i + 1]; del args[i:i + 2]
OUT = args[0] if args else "out"
names = args[1:] or SHARED
dest = dest or os.path.join(OUT, "divergence")
os.makedirs(dest, exist_ok=True)


def capped(idx, y, cap, seed):
    """All of idx if it is small enough, otherwise a stratified random sample of `cap` rows."""
    if len(idx) <= cap:
        return np.asarray(idx)
    keep, _ = train_test_split(np.asarray(idx), train_size=cap, stratify=y[idx], random_state=seed)
    return np.sort(keep)


def model(kind):
    est = LogisticRegression(**LR_PARAMS) if kind == "logreg" else HistGradientBoostingClassifier(**GB_PARAMS)
    return make_pipeline(StandardScaler(), est)


rows = []
if not SETTINGS_CONFIRMED:
    print("WARNING: Component B's settings are not filled in. Results are marked settings_confirmed=False.")
for name in names:
    data_path = os.path.join(OUT, "prepared", f"{name}.csv")
    split_path = os.path.join(OUT, "splits", f"{name}_split.csv")
    if not (os.path.exists(data_path) and os.path.exists(split_path)):
        print(f"{name}: prepared file or split file missing, skipped")
        continue
    df = pd.read_csv(data_path)
    y = df["y"].to_numpy()
    X = df.drop(columns=["y"]).to_numpy()
    split = pd.read_csv(split_path)
    assert len(split) == len(df), f"{name}: split file and data have different lengths"
    pool = split.index[split["split"] == "pool"].to_numpy()
    test = split.index[split["split"] == "test"].to_numpy()
    tr, te = capped(pool, y, POOL_CAP, POOL_SEED), capped(test, y, TEST_CAP, TEST_SEED)
    for kind in ("logreg", "gb"):
        t0 = time.time()
        m = model(kind).fit(X[tr], y[tr])
        auc = roc_auc_score(y[te], m.predict_proba(X[te])[:, 1])
        rows.append({"dataset_id": name, "group": GROUP, "classifier": kind,
                     "n_train": len(tr), "train_positives": int(y[tr].sum()),
                     "n_test": len(te), "test_positives": int(y[te].sum()),
                     "auc": f"{auc:.4f}", "settings_confirmed": SETTINGS_CONFIRMED,
                     "sklearn": sklearn.__version__})
        print(f"{name:15s} {kind:7s} train {len(tr):6d} ({int(y[tr].sum()):5d} pos)  test {len(te):6d} "
              f"({int(y[te].sum()):5d} pos)  AUC {auc:.4f}  [{time.time() - t0:.0f}s]")

path = os.path.join(dest, "divergence_auc_g7.csv")
with open(path, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
print("\nwhich classifier is better on our version (higher AUC):")
for name in names:
    r = {x["classifier"]: float(x["auc"]) for x in rows if x["dataset_id"] == name}
    if len(r) == 2:
        print(f"  {name:15s} {'logreg' if r['logreg'] > r['gb'] else 'gb':7s} (logreg {r['logreg']:.4f}, gb {r['gb']:.4f})")
print("wrote", path)
