"""Porto Seguro's Safe Driver Prediction. Target: target = 1 (a claim was filed)."""
NAME = "porto_seguro"
OPENML_ID = 42206
EXPECTED_ROWS = 595212   # rows in the register; the script stops if the download differs
SOURCE = f"OpenML {OPENML_ID} (https://www.openml.org/d/{OPENML_ID})"

# ---- shared steps: identical in all ten scripts ----
import hashlib, json, os, sys, urllib.request
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split

SEED = 332            # fixed random seed for the frozen split
TEST_FRACTION = 0.30  # 30% frozen test set, stratified on y
MAX_MISSING = 0.30    # a column with more than 30% missing (in the study pool) is dropped
SAMPLE_SIZES = [50, 100, 200, 500, 1000, 2000]
MIN_POSITIVES = 5     # Component B skips a sample with fewer than 5 positive cases
OUT = sys.argv[1] if len(sys.argv) > 1 else "out"   # where outputs are written


def download(url, filename):
    """Download once into OUT/raw and return the local path."""
    os.makedirs(os.path.join(OUT, "raw"), exist_ok=True)
    path = os.path.join(OUT, "raw", filename)
    if not os.path.exists(path):
        urllib.request.urlretrieve(url, path)
    return path


def finish(name, X, y, log, cat=()):
    """X: DataFrame of features (may hold NaN; columns in `cat` are categorical).
    y: 0/1 Series. Order of work: freeze the split first, then learn everything
    (missing-value rule, medians, constant columns, means, sds) from the STUDY POOL
    ONLY, and apply it to all rows. Writes the clean file, split file and log."""
    X = X.reset_index(drop=True)
    y = pd.Series(y).astype(int).reset_index(drop=True)
    assert set(y.unique()) <= {0, 1}, "y must contain only 0 and 1"
    assert len(X) == len(y)
    cat = list(cat)

    # 1. frozen split: row positions in the file after any rows were dropped (0 = first row)
    idx = np.arange(len(X))
    pool_idx, test_idx = train_test_split(
        idx, test_size=TEST_FRACTION, stratify=y, random_state=SEED, shuffle=True)
    pool_idx = np.sort(pool_idx)
    split = pd.DataFrame({"row_index": idx, "split": "pool"})
    split.loc[test_idx, "split"] = "test"
    os.makedirs(os.path.join(OUT, "splits"), exist_ok=True)
    split.to_csv(os.path.join(OUT, "splits", f"{name}_split.csv"), index=False, lineterminator="\n")

    log["features_before_cleanup"] = int(X.shape[1])

    # 2. missing-value rule, measured on the pool: drop columns with more than 30% missing
    miss_pool = X.iloc[pool_idx].isna().mean()
    too_missing = miss_pool[miss_pool > MAX_MISSING]
    log["columns_dropped_over_30pct_missing"] = {c: round(float(v), 4) for c, v in too_missing.items()}
    X = X.drop(columns=list(too_missing.index))
    cat = [c for c in cat if c in X.columns]
    num = [c for c in X.columns if c not in cat]

    # 3. numeric columns: fill the remaining gaps with the pool median
    imputed = {}
    for c in num:
        n_na = int(X[c].isna().sum())
        if n_na:
            X[c] = X[c].fillna(X[c].iloc[pool_idx].median())
            imputed[c] = n_na
    log["numeric_cells_filled_with_pool_median"] = imputed
    # categorical columns: a missing value becomes its own level, then one-hot (first level dropped)
    miss_cat = {c: int(X[c].isna().sum()) for c in cat if X[c].isna().any()}
    log["categorical_missing_made_a_level"] = miss_cat
    for c in cat:
        X[c] = X[c].astype(object).where(X[c].notna(), "missing").astype(str)
    if cat:
        before = X.shape[1]
        X = pd.get_dummies(X, columns=cat, drop_first=True, dtype=float)
        log["categorical_columns"] = cat
        log["new_columns_from_categorical"] = int(X.shape[1] - (before - len(cat)))
    X = X.astype(float)

    # 4. drop columns that are constant in the pool (they cannot be standardised)
    const = [c for c in X.columns if X.iloc[pool_idx][c].nunique() < 2]
    if const:
        X = X.drop(columns=const)
    log["constant_columns_dropped"] = const

    # 5. rename to f1..fk, standardise with the POOL mean and sd (population sd, ddof=0)
    log["feature_names_original"] = [str(c) for c in X.columns]
    X.columns = [f"f{i}" for i in range(1, X.shape[1] + 1)]
    mean = X.iloc[pool_idx].mean()
    sd = X.iloc[pool_idx].std(ddof=0)
    X = (X - mean) / sd

    # 6. checks
    assert not X.isna().any().any() and not y.isna().any(), "no missing values allowed"
    assert all(np.issubdtype(t, np.number) for t in X.dtypes), "numeric features only"
    P = X.iloc[pool_idx]
    assert np.allclose(P.mean(), 0, atol=1e-8) and np.allclose(P.std(ddof=0), 1, atol=1e-8)

    data = X.copy()
    data["y"] = y
    os.makedirs(os.path.join(OUT, "prepared"), exist_ok=True)
    path = os.path.join(OUT, "prepared", f"{name}.csv")
    data.to_csv(path, index=False, float_format="%.8f", lineterminator="\n")
    with open(path, "rb") as fh:
        md5 = hashlib.md5()
        for block in iter(lambda: fh.read(1 << 20), b""):
            md5.update(block)

    # 7. smallest of 50, 100, 200, 500, 1000, 2000 with at least 5 expected positives
    prev_pool = float(y.iloc[pool_idx].mean())
    feasible = [n for n in SAMPLE_SIZES if n <= len(pool_idx) and n * prev_pool >= MIN_POSITIVES]
    log.update({
        "dataset": name,
        "final_rows": int(len(data)),
        "final_features": int(X.shape[1]),
        "prevalence_y1": float(y.mean()),
        "n_y1": int(y.sum()), "n_y0": int((1 - y).sum()),
        "split_seed": SEED, "test_fraction": TEST_FRACTION,
        "pool_rows": int(len(pool_idx)), "test_rows": int(len(test_idx)),
        "test_prevalence": float(y.iloc[test_idx].mean()),
        "pool_prevalence": prev_pool,
        "expected_positives_by_sample_size": {str(n): round(n * prev_pool, 1) for n in SAMPLE_SIZES},
        "smallest_feasible_sample_size": feasible[0] if feasible else None,
        "split_file": f"splits/{name}_split.csv",
        "md5_prepared_csv": md5.hexdigest(),
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
    })
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    with open(os.path.join(OUT, "logs", f"{name}_log.json"), "w") as f:
        json.dump(log, f, indent=2)
    print(f"{name}: rows={log['final_rows']} features={log['final_features']} "
          f"prevalence={log['prevalence_y1']:.4f} seed={SEED} md5={md5.hexdigest()} "
          f"smallest_feasible_n={log['smallest_feasible_sample_size']}")
# ---- end of shared steps ----


# ---- OpenML loader: identical in the five Week 3 scripts ----
from sklearn.datasets import fetch_openml

MAX_LEVELS = 20   # a categorical column with more levels than this is dropped (too many one-hot columns)


def load_openml(data_id, expected_rows):
    """Download an OpenML dataset (cached in OUT/raw) and return features, target, provenance."""
    b = fetch_openml(data_id=data_id, as_frame=True, parser="auto",
                     data_home=os.path.join(OUT, "raw"))
    X = b.data.copy().reset_index(drop=True)
    t = b.target.copy().reset_index(drop=True)
    d = b.details or {}
    info = {"openml_id": data_id, "openml_name": d.get("name"), "openml_version": d.get("version"),
            "openml_file_md5": d.get("md5_checksum"), "openml_licence": d.get("licence")}
    # the row count is checked here against the number recorded in the register
    assert len(X) == expected_rows, f"expected {expected_rows} rows, got {len(X)}: wrong file or version"
    return X, t, info


def minority_as_one(t, low, high):
    """y = 1 for the minority class (same convention as the register). The share must fall in [low, high]."""
    s = t.astype(str)
    counts = s.value_counts()
    assert len(counts) == 2, f"target must have two values, found {list(counts.index)}"
    one, zero = counts.idxmin(), counts.idxmax()
    y = (s == one).astype(int)
    assert low <= y.mean() <= high, f"prevalence {y.mean():.4f} is outside the expected range {low}-{high}"
    return y, f"original label '{one}' -> 1 (minority, {int(y.sum())} rows); original label '{zero}' -> 0"


def to_numbers(X, log):
    """Turn every column into numbers. Count any value that could not be converted."""
    lost = {}
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            before = int(X[c].notna().sum())
            X[c] = pd.to_numeric(X[c], errors="coerce")
            n = before - int(X[c].notna().sum())
            if n:
                lost[c] = n
    log["values_that_were_not_numbers_made_missing"] = lost
    return X.astype(float)


def drop_wide_categoricals(X, cat, log):
    """Drop categorical columns with more than MAX_LEVELS levels. This is a schema rule (number of
    distinct codes), no statistic is learned from the rows."""
    wide = {c: int(X[c].nunique()) for c in cat if X[c].nunique() > MAX_LEVELS}
    X = X.drop(columns=list(wide))
    log["categorical_columns_dropped_too_many_levels"] = wide
    return X, [c for c in cat if c not in wide]
# ---- end of OpenML loader ----


X, t, info = load_openml(OPENML_ID, EXPECTED_ROWS)
log = {"script": "scripts/prepare_porto_seguro.py", "source": SOURCE, **info,
       "rows_raw": int(len(X)), "columns_raw": int(X.shape[1])}
y, rule = minority_as_one(t, 0.03, 0.043)
log["target_rule"] = rule

# the id column is not a feature
ids = [c for c in X.columns if c.lower() == "id"]
X = X.drop(columns=ids)
log["dropped_columns"] = {c: "row identifier, not a feature" for c in ids}

# in this dataset -1 is the code for "missing" (no real value is -1)
X = to_numbers(X, log)
minus1 = {c: int((X[c] == -1).sum()) for c in X.columns if (X[c] == -1).any()}
log["minus_one_made_missing"] = minus1
X = X.mask(X == -1)

# columns ending _cat are categories coded as numbers: make them text so they get one-hot columns
cat = [c for c in X.columns if c.endswith("_cat")]
for c in cat:
    X[c] = X[c].map(lambda v: np.nan if pd.isna(v) else str(int(v)))
X, cat = drop_wide_categoricals(X, cat, log)
log["rows_dropped_missing"] = 0
finish(NAME, X, y, log, cat=cat)
