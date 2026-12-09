"""Group 7's rows of divergence_table.csv (Week 4, Task 1).

Reads the JSON logs that the prepare scripts wrote, so no number is typed by hand.
Usage:  python make_divergence_table.py <OUT folder used by the prepare scripts> [output folder]
Writes: <output>/divergence_table_g7.csv  (one row per shared dataset, our version)
"""
import csv, json, os, sys

OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
DEST = sys.argv[2] if len(sys.argv) > 2 else os.path.join(OUT, "divergence")
SHARED = ["adult", "bank_marketing", "porto_seguro", "aps_failure", "miniboone", "nomao", "higgs"]
GROUP = "G7"
COLUMNS = ["dataset_id", "group", "source", "raw_rows", "final_rows", "final_features", "prevalence",
           "binarisation", "missing_values", "encoding", "dropped_columns"]


def fmt(d, limit=6):
    """{'a': 3, 'b': 5} -> 'a 3, b 5' (largest first, at most `limit` items)."""
    items = sorted(d.items(), key=lambda kv: -kv[1] if isinstance(kv[1], (int, float)) else 0)
    out = [f"{k} {v:,}" if isinstance(v, int) else f"{k} {v}" for k, v in items[:limit]]
    if len(items) > limit:
        out.append(f"and {len(items) - limit} more")
    return ", ".join(out)


def source_text(L):
    s = L.get("source", "")
    if L.get("openml_id"):
        s += f"; version {L.get('openml_version')}; OpenML name '{L.get('openml_name')}'"
    return s


def missing_text(L):
    parts = []
    n = L.get("rows_dropped_missing", 0)
    if n:
        why = L.get("rows_dropped_reason")
        if not why and L.get("missing_columns"):
            why = "missing value in " + fmt(L["missing_columns"])
        parts.append(f"dropped {n:,} rows ({why})")
    if L.get("minus_one_made_missing"):
        m = L["minus_one_made_missing"]
        parts.append(f"-1 codes treated as missing: {sum(m.values()):,} cells in {len(m)} columns")
    if L.get("minus_999_made_missing"):
        m = L["minus_999_made_missing"]
        parts.append(f"-999 codes treated as missing: {sum(m.values()):,} cells in {len(m)} columns")
    if L.get("unknown_counts"):
        parts.append("no empty cells; 'unknown' kept as its own category (" + fmt(L["unknown_counts"]) + ")")
    c30 = L.get("columns_dropped_over_30pct_missing") or {}
    if c30:
        parts.append("columns dropped for more than 30% missing in the pool: " +
                     ", ".join(f"{k} ({100 * v:.1f}%)" for k, v in c30.items()))
    med = L.get("numeric_cells_filled_with_pool_median") or {}
    if med:
        parts.append(f"{sum(med.values()):,} numeric cells in {len(med)} columns filled with the pool median")
    lvl = L.get("categorical_missing_made_a_level") or {}
    if lvl:
        parts.append("missing made its own level: " + fmt(lvl))
    return "; ".join(parts) if parts else "no missing values"


def encoding_text(L):
    parts = []
    cat = L.get("categorical_columns") or []
    if cat:
        parts.append(f"one-hot (first level dropped) for {len(cat)} columns ({', '.join(cat)}) giving "
                     f"{L.get('new_columns_from_categorical', 0)} new 0/1 columns")
    wide = L.get("categorical_columns_dropped_too_many_levels") or {}
    if wide:
        parts.append("categorical columns with more than 20 levels dropped, not encoded: " +
                     ", ".join(f"{k} ({v} levels)" for k, v in wide.items()))
    parts.append(("all other columns" if cat else "all columns") + " numeric, standardised on the study pool")
    if not cat and not wide:
        parts.insert(0, "no categorical columns")
    return "; ".join(parts)


def dropped_text(L):
    parts = [f"{k}: {v}" for k, v in (L.get("dropped_columns") or {}).items()]
    wide = L.get("categorical_columns_dropped_too_many_levels") or {}
    parts += [f"{k}: more than 20 levels" for k in wide]
    c30 = L.get("columns_dropped_over_30pct_missing") or {}
    parts += [f"{k}: more than 30% missing" for k in c30]
    const = L.get("constant_columns_dropped") or []
    if const:
        parts.append(f"{len(const)} column(s) constant in the pool")
    return "; ".join(parts) if parts else "none"


rows, missing = [], []
for name in SHARED:
    path = os.path.join(OUT, "logs", f"{name}_log.json")
    if not os.path.exists(path):
        missing.append(name)
        continue
    L = json.load(open(path))
    rows.append({
        "dataset_id": name, "group": GROUP, "source": source_text(L),
        "raw_rows": L["rows_raw"], "final_rows": L["final_rows"], "final_features": L["final_features"],
        "prevalence": f"{L['prevalence_y1']:.3f}", "binarisation": L["target_rule"],
        "missing_values": missing_text(L), "encoding": encoding_text(L), "dropped_columns": dropped_text(L)})

os.makedirs(DEST, exist_ok=True)
with open(os.path.join(DEST, "divergence_table_g7.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=COLUMNS)
    w.writeheader()
    w.writerows(rows)
print(f"wrote {len(rows)} rows to {os.path.join(DEST, 'divergence_table_g7.csv')}")
if missing:
    print("no log found for:", ", ".join(missing), "(run their prepare scripts first)")
