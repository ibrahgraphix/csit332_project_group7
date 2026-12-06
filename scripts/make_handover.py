"""Build the Week 3 hand-over files from the logs the ten preparation scripts wrote.

Usage:  python make_handover.py out      (out = the folder the scripts were run with)
Writes into out/handover/:  manifest.csv, profile_table.md, profile_table.csv,
                            cleaning_decisions.md, versions.txt
Nothing here is typed in by hand: every number comes from out/logs/<dataset_id>_log.json.
"""
import csv, glob, json, os, sys

OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
PREPARED_BY = "Ibrahim Shelukindo"   # change this if another group member prepared a dataset
ORDER = ["adult", "bank_marketing", "online_shoppers", "credit_default", "magic_gamma",
         "mammography", "rain_australia", "letter_recognition", "connect4", "avila"]
TITLE = {"adult": "Adult (Census Income)", "bank_marketing": "Bank Marketing",
         "online_shoppers": "Online Shoppers Purchasing Intention",
         "credit_default": "Default of Credit Card Clients", "magic_gamma": "MAGIC Gamma Telescope",
         "mammography": "Mammography", "rain_australia": "Rain in Australia (weatherAUS)",
         "letter_recognition": "Letter Recognition", "connect4": "Connect-4", "avila": "Avila (training split)"}

logs = {}
for name in ORDER:
    p = os.path.join(OUT, "logs", f"{name}_log.json")
    if os.path.exists(p):
        logs[name] = json.load(open(p))
missing = [n for n in ORDER if n not in logs]
if missing:
    print("WARNING: no log for", ", ".join(missing), "- run those scripts first. They are left out.")

os.makedirs(os.path.join(OUT, "handover"), exist_ok=True)
H = lambda f: os.path.join(OUT, "handover", f)

# ---- manifest.csv ----
cols = ["dataset_id", "script", "source", "final_rows", "final_features", "prevalence",
        "split_file", "split_seed", "md5", "prepared_by"]
with open(H("manifest.csv"), "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(cols)
    for n, d in logs.items():
        w.writerow([n, d["script"], d["source"], d["final_rows"], d["final_features"],
                    f"{d['prevalence_y1']:.3f}", d["split_file"], d["split_seed"],
                    d["md5_prepared_csv"], PREPARED_BY])

# ---- profile table ----
prof = ["dataset", "final_rows", "final_features", "prevalence", "split_seed", "pool_rows", "test_rows",
        "smallest_feasible_sample_size"]
with open(H("profile_table.csv"), "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n"); w.writerow(["dataset_id"] + prof[1:])
    for n, d in logs.items():
        w.writerow([n, d["final_rows"], d["final_features"], f"{d['prevalence_y1']:.3f}", d["split_seed"],
                    d["pool_rows"], d["test_rows"], d["smallest_feasible_sample_size"]])
with open(H("profile_table.md"), "w") as f:
    f.write("| Dataset | Final rows | Final features | Prevalence (y=1) | Split seed | Pool rows | Test rows | Smallest feasible sample |\n")
    f.write("|---|---:|---:|---:|---:|---:|---:|---:|\n")
    for n, d in logs.items():
        f.write(f"| {TITLE[n]} | {d['final_rows']:,} | {d['final_features']} | {100*d['prevalence_y1']:.2f}% | "
                f"{d['split_seed']} | {d['pool_rows']:,} | {d['test_rows']:,} | {d['smallest_feasible_sample_size']} |\n")
    f.write("\nSmallest feasible sample = the smallest of 50, 100, 200, 500, 1000, 2000 whose sample is expected to hold "
            "at least 5 positive cases (sample size x pool prevalence >= 5).\n")

# ---- versions ----
with open(H("versions.txt"), "w") as f:
    seen = {}
    for n, d in logs.items():
        seen.setdefault(json.dumps(d["versions"], sort_keys=True), []).append(n)
    for v, names in seen.items():
        f.write(f"{', '.join(names)}\n  " + "\n  ".join(f"{k}=={x}" for k, x in json.loads(v).items()) + "\n")

# ---- cleaning decisions ----
def lst(x):
    return ", ".join(f"{k} ({v:,})" if isinstance(v, int) else f"{k} ({v})" for k, v in x.items())

with open(H("cleaning_decisions.md"), "w") as f:
    f.write("# Component A, Group 7, Week 3: cleaning decisions\n\nGroup 7 (CSIT332). Members: Ibrahim Shelukindo, Abhinav N, Nakul Shyamkumar.\n\n")
    f.write("""## Rules that apply to every dataset

- **Output shape.** One file per dataset: columns `f1, f2, ... fk` and `y`. Numbers only, no missing values, no text, no ID columns.
- **Which class is 1.** `y = 1` is the minority class, so "prevalence" is always the share of 1s.
- **Order of work.** The frozen split is made first. Every later step is then fitted on the **study pool only** and applied to all rows: the 30% missing-value rule, the median used to fill gaps, which columns are constant, and the mean and standard deviation used for standardising (population sd, ddof = 0). Nothing is learned from the test rows.
- **Missing values.** A column with more than 30% missing in the study pool is dropped. Remaining gaps in number columns are filled with the pool median. A missing value in a category column becomes its own level. Where a dataset needed different handling, its section says so.
- **Categorical columns.** One-hot encoding, first level dropped. A category column with more than 20 levels is dropped (rule applied only where it matters; each section lists it).
- **The split.** 30% frozen test set, stratified on `y`, seed **332** (`train_test_split(test_size=0.30, stratify=y, random_state=332, shuffle=True)`). The split file has `row_index` (position in the prepared file, from 0, after any rows were dropped) and `split` (`pool` or `test`).
- **Smallest feasible sample.** Component B skips a sample with fewer than 5 positive cases. For each dataset we give the smallest of 50, 100, 200, 500, 1000, 2000 where sample size x pool prevalence is at least 5.
- **Not uploaded.** The scripts download the data. The prepared files are not part of the submission.

""")
    for i, (n, d) in enumerate(logs.items(), 1):
        f.write(f"## {i}. {TITLE[n]}: `{d['script'].split('/')[-1]}`\n\n")
        f.write(f"- **Source.** {d['source']}\n")
        f.write(f"- **Target.** {d['target_rule']}.\n")
        mv = []
        if d.get("missing_columns"): mv.append("missing values in " + lst(d["missing_columns"]))
        if d.get("unknown_counts"): mv.append("the word `unknown` was kept as its own category in " + lst(d["unknown_counts"]))
        if d.get("minus_one_made_missing"): mv.append("-1 means 'missing', so these -1 values were made missing: " + lst(d["minus_one_made_missing"]))
        if d.get("minus_999_made_missing"): mv.append("-999 means 'not measured', so these values were made missing: " + lst(d["minus_999_made_missing"]))
        if d.get("values_that_were_not_numbers_made_missing"): mv.append("values that were not numbers were made missing: " + lst(d["values_that_were_not_numbers_made_missing"]))
        if d.get("null_values") is not None and not mv: mv.append(f"{d['null_values']} empty cells")
        f.write("- **Missing values.** " + ("; ".join(mv) if mv else "none found") + ".\n")
        f.write(f"  - Rows dropped: **{d.get('rows_dropped_missing', 0):,}**" + (f" ({d['rows_dropped_reason']})" if d.get("rows_dropped_reason") and d.get("rows_dropped_missing") else "") + ".\n")
        c30 = d["columns_dropped_over_30pct_missing"]
        f.write("  - Columns dropped for more than 30% missing in the pool: " + (", ".join(f"{k} ({100*v:.1f}%)" for k, v in c30.items()) if c30 else "none") + ".\n")
        fill = d["numeric_cells_filled_with_pool_median"]
        f.write("  - Number cells filled with the pool median: " + (f"{sum(fill.values()):,} cells in {len(fill)} columns" if fill else "none") + ".\n")
        cm = d["categorical_missing_made_a_level"]
        if cm: f.write("  - Category cells that were missing and became their own level: " + lst(cm) + ".\n")
        cats = d.get("categorical_columns", [])
        f.write(f"- **Categorical columns.** " + (f"{len(cats)} column(s) ({', '.join(cats)}) became **{d['new_columns_from_categorical']} new columns**." if cats else "none.") + "\n")
        if d.get("boolean_columns_to_0_1"): f.write("  - Changed from True/False to 1/0: " + ", ".join(d["boolean_columns_to_0_1"]) + ".\n")
        if d.get("integer_codes_one_hot_encoded"): f.write("  - Integer codes that are labels, not measurements, one-hot encoded: " + ", ".join(d["integer_codes_one_hot_encoded"]) + ".\n")
        if d.get("left_as_numeric_codes"): f.write("  - Kept as numbers although they are codes: " + ", ".join(d["left_as_numeric_codes"]) + ".\n")
        if d.get("categorical_columns_dropped_too_many_levels"): f.write("  - Dropped for having more than 20 levels: " + lst(d["categorical_columns_dropped_too_many_levels"]) + ".\n")
        dc = d.get("dropped_columns", {})
        f.write("- **Columns dropped (and why).** " + ("; ".join(f"`{k}`: {v}" for k, v in dc.items()) if dc else "none") + ".\n")
        cc = d["constant_columns_dropped"]
        f.write("- **Constant in the pool (dropped).** " + (", ".join(cc) if cc else "none") + ".\n")
        f.write(f"- **Final.** {d['final_rows']:,} rows, {d['final_features']} features, prevalence {100*d['prevalence_y1']:.2f}% "
                f"({d['n_y1']:,} ones, {d['n_y0']:,} zeros). Pool {d['pool_rows']:,} rows at {100*d['pool_prevalence']:.2f}%, "
                f"test {d['test_rows']:,} rows at {100*d['test_prevalence']:.2f}%. Seed {d['split_seed']}.\n")
        ep = d["expected_positives_by_sample_size"]
        f.write("- **Smallest feasible sample size: " + str(d["smallest_feasible_sample_size"]) + ".** Expected positives at 50 / 100 / 200 / 500 / 1000 / 2000 rows: " +
                " / ".join(str(ep[k]) for k in ["50", "100", "200", "500", "1000", "2000"]) + ".\n\n")
print("wrote", H("manifest.csv"), "and 4 other files for", len(logs), "datasets")
