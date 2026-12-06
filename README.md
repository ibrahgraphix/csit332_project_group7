# CSIT332 ML Course Project — Component A, Group 7

## Members
- Ibrahim Shelukindo
- Abhinav N
- Nakul Shyamkumar

## Component A — The Engine
We supply the datasets the project runs on. Datasets are not uploaded; each script downloads its own data.

## Week 3 hand-over
- `manifest.csv` — one row per prepared dataset (10 rows): dataset_id, script, source, final_rows, final_features, prevalence, split_file, split_seed, md5, prepared_by.
- `scripts/` — ten preparation scripts, plus `make_handover.py`, which builds the manifest, profile table and cleaning decisions from the logs the scripts write.
- `splits/` — the ten frozen 30% test splits (`row_index`, `split`), stratified on `y`, seed 332.
- `profile_table.md` / `profile_table.csv` — final rows, final features, prevalence, split seed, pool and test rows, and the smallest feasible sample size for each dataset.
- `cleaning_decisions.md` — what was done to each dataset.
- `versions.txt` — package versions the scripts ran with.

### The ten datasets
First five (Weeks 1 and 2): Adult, Bank Marketing, Online Shoppers, Default of Credit Card Clients, MAGIC Gamma Telescope.
Five new this week (our assigned set): Mammography, Rain in Australia, Letter Recognition, Connect-4, Avila.

### Week 3 corrections
- **Duplicate datasets.** Our earlier Week 3 submission contained Group 1's five datasets (Porto Seguro, APS Failure, MiniBooNE, Nomao, Higgs) instead of ours. They are removed. The five above are our assigned set.
- **Online Shoppers.** OperatingSystems, Browser, Region and TrafficType are labels, not measurements, so they are now one-hot encoded (26 features became 67).
- **Pool-only fitting.** Every step learned from the data (missing-value rule, median fill, constant-column check, mean and standard deviation) is fitted on the study pool only and then applied to the test rows.
- **Group label.** This README previously said Group 1. We are Group 7.

### Binarisation rules for the multi-class datasets
y = 1 is always the minority class.
- Letter Recognition: vowels (A, E, I, O, U) = 1, the 21 consonants = 0 (Y counts as a consonant). 19.39% ones.
- Connect-4: not a win (loss or draw) = 1, win = 0. 34.17% ones.
- Avila: scribe class A = 1, the other 11 classes = 0. 41.09% ones.

## How to reproduce
```
pip install pandas scikit-learn
cd scripts
for s in adult bank_marketing online_shoppers credit_default magic_gamma mammography rain_australia letter_recognition connect4 avila; do python prepare_$s.py ../out; done
python make_handover.py ../out
```
Each script prints the dataset's rows, features, prevalence, seed and MD5. The MD5s must match `manifest.csv`.
