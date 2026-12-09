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
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------------------------
# COMPONENT B'S SETTINGS. The instructions say "exactly Component B's settings". Replace the two
# dictionaries below with B's values and set SETTINGS_CONFIRMED = True. Until then every row is
# written with settings_confirmed = False, so these numbers are never mistaken for the real ones.
SETTINGS_CONFIRMED = False
LR_PARAMS = dict(max_iter=1000)       # PLACEHOLDER, not confirmed
GB_PARAMS = dict(random_state=0)      # PLACEHOLDER, not confirmed
# ---------------------------------------------------------------------------------------------
POOL_CAP, TEST_CAP = 20000, 10000
SAMPLE_SEED = 332                      # fixed seed for the two stratified caps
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


def capped(idx, y, cap):
    """All of idx if it is small enough, otherwise a stratified random sample of `cap` rows."""
    if len(idx) <= cap:
        return np.asarray(idx)
    keep, _ = train_test_split(np.asarray(idx), train_size=cap, stratify=y[idx], random_state=SAMPLE_SEED)
    return np.sort(keep)


def model(kind):
    est = LogisticRegression(**LR_PARAMS) if kind == "logreg" else GradientBoostingClassifier(**GB_PARAMS)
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
    tr, te = capped(pool, y, POOL_CAP), capped(test, y, TEST_CAP)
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
