# Component A, Group 7, Week 3: cleaning decisions

Group 7 (CSIT332). Members: Ibrahim Shelukindo, Abhinav N, Nakul Shyamkumar.

## Rules that apply to every dataset

- **Output shape.** One file per dataset: columns `f1, f2, ... fk` and `y`. Numbers only, no missing values, no text, no ID columns.
- **Which class is 1.** `y = 1` is the minority class, so "prevalence" is always the share of 1s.
- **Order of work.** The frozen split is made first. Every later step is then fitted on the **study pool only** and applied to all rows: the 30% missing-value rule, the median used to fill gaps, which columns are constant, and the mean and standard deviation used for standardising (population sd, ddof = 0). Nothing is learned from the test rows.
- **Missing values.** A column with more than 30% missing in the study pool is dropped. Remaining gaps in number columns are filled with the pool median. A missing value in a category column becomes its own level. Where a dataset needed different handling, its section says so.
- **Categorical columns.** One-hot encoding, first level dropped. A category column with more than 20 levels is dropped (rule applied only where it matters; each section lists it).
- **The split.** 30% frozen test set, stratified on `y`, seed **332** (`train_test_split(test_size=0.30, stratify=y, random_state=332, shuffle=True)`). The split file has `row_index` (position in the prepared file, from 0, after any rows were dropped) and `split` (`pool` or `test`).
- **Smallest feasible sample.** Component B skips a sample with fewer than 5 positive cases. For each dataset we give the smallest of 50, 100, 200, 500, 1000, 2000 where sample size x pool prevalence is at least 5.
- **Not uploaded.** The scripts download the data. The prepared files are not part of the submission.

## 1. Adult (Census Income): `prepare_adult.py`

- **Source.** https://raw.githubusercontent.com/jbrownlee/Datasets/master/adult-all.csv
- **Target.** income '>50K' = 1, '<=50K' = 0 (already binary).
- **Missing values.** missing values in workclass (2,799), occupation (2,809), native_country (857).
  - Rows dropped: **3,620**.
  - Columns dropped for more than 30% missing in the pool: none.
  - Number cells filled with the pool median: none.
- **Categorical columns.** 7 column(s) (workclass, marital_status, occupation, relationship, race, sex, native_country) became **75 new columns**.
- **Columns dropped (and why).** `education`: same information as education_num (a text version of the same number); `fnlwgt`: survey sampling weight, not a property of the person.
- **Constant in the pool (dropped).** none.
- **Final.** 45,222 rows, 80 features, prevalence 24.78% (11,208 ones, 34,014 zeros). Pool 31,655 rows at 24.79%, test 13,567 rows at 24.78%. Seed 332.
- **Smallest feasible sample size: 50.** Expected positives at 50 / 100 / 200 / 500 / 1000 / 2000 rows: 12.4 / 24.8 / 49.6 / 123.9 / 247.9 / 495.7.

## 2. Bank Marketing: `prepare_bank_marketing.py`

- **Source.** https://raw.githubusercontent.com/khatrideepti/Bank-Marketing-Data-Analysis/master/bank-full.csv
- **Target.** y 'yes' = 1, 'no' = 0 (already binary).
- **Missing values.** the word `unknown` was kept as its own category in job (288), education (1,857), contact (13,020), poutcome (36,959).
  - Rows dropped: **0**.
  - Columns dropped for more than 30% missing in the pool: none.
  - Number cells filled with the pool median: none.
- **Categorical columns.** 9 column(s) (job, marital, education, default, housing, loan, contact, month, poutcome) became **35 new columns**.
- **Columns dropped (and why).** `duration`: call length is only known after the call, so it cannot be used to predict the outcome (the UCI notes say to drop it for a realistic model).
- **Constant in the pool (dropped).** none.
- **Final.** 45,211 rows, 41 features, prevalence 11.70% (5,289 ones, 39,922 zeros). Pool 31,647 rows at 11.70%, test 13,564 rows at 11.70%. Seed 332.
- **Smallest feasible sample size: 50.** Expected positives at 50 / 100 / 200 / 500 / 1000 / 2000 rows: 5.8 / 11.7 / 23.4 / 58.5 / 117.0 / 234.0.

## 3. Online Shoppers Purchasing Intention: `prepare_online_shoppers.py`

- **Source.** https://raw.githubusercontent.com/sharmaroshan/Online-Shoppers-Purchasing-Intention/master/online_shoppers_intention.csv
- **Target.** Revenue True = 1, False = 0 (already binary).
- **Missing values.** 0 empty cells.
  - Rows dropped: **0**.
  - Columns dropped for more than 30% missing in the pool: none.
  - Number cells filled with the pool median: none.
- **Categorical columns.** 6 column(s) (Month, VisitorType, OperatingSystems, Browser, Region, TrafficType) became **57 new columns**.
  - Changed from True/False to 1/0: Weekend.
  - Integer codes that are labels, not measurements, one-hot encoded: OperatingSystems, Browser, Region, TrafficType.
- **Columns dropped (and why).** none.
- **Constant in the pool (dropped).** TrafficType_17.
- **Final.** 12,330 rows, 67 features, prevalence 15.47% (1,908 ones, 10,422 zeros). Pool 8,631 rows at 15.48%, test 3,699 rows at 15.46%. Seed 332.
- **Smallest feasible sample size: 50.** Expected positives at 50 / 100 / 200 / 500 / 1000 / 2000 rows: 7.7 / 15.5 / 31.0 / 77.4 / 154.8 / 309.6.

## 4. Default of Credit Card Clients: `prepare_credit_default.py`

- **Source.** https://raw.githubusercontent.com/YuChenAmberLu/Data-Science--Credit-Card-Default/master/UCI_Credit_Card.csv
- **Target.** default.payment.next.month: 1 = default, 0 = no default (already binary).
- **Missing values.** 0 empty cells.
  - Rows dropped: **0**.
  - Columns dropped for more than 30% missing in the pool: none.
  - Number cells filled with the pool median: none.
- **Categorical columns.** 3 column(s) (SEX, EDUCATION, MARRIAGE) became **10 new columns**.
- **Columns dropped (and why).** `ID`: row identifier.
- **Constant in the pool (dropped).** none.
- **Final.** 30,000 rows, 30 features, prevalence 22.12% (6,636 ones, 23,364 zeros). Pool 21,000 rows at 22.12%, test 9,000 rows at 22.12%. Seed 332.
- **Smallest feasible sample size: 50.** Expected positives at 50 / 100 / 200 / 500 / 1000 / 2000 rows: 11.1 / 22.1 / 44.2 / 110.6 / 221.2 / 442.4.

## 5. MAGIC Gamma Telescope: `prepare_magic_gamma.py`

- **Source.** https://raw.githubusercontent.com/EpistasisLab/tpot/master/tutorials/MAGIC%20Gamma%20Telescope/MAGIC%20Gamma%20Telescope%20Data.csv
- **Target.** Class 'h' (hadron) = 1, 'g' (gamma) = 0 (already binary; hadron is the minority class).
- **Missing values.** 0 empty cells.
  - Rows dropped: **0**.
  - Columns dropped for more than 30% missing in the pool: none.
  - Number cells filled with the pool median: none.
- **Categorical columns.** none.
- **Columns dropped (and why).** none.
- **Constant in the pool (dropped).** none.
- **Final.** 19,020 rows, 10 features, prevalence 35.16% (6,688 ones, 12,332 zeros). Pool 13,314 rows at 35.17%, test 5,706 rows at 35.16%. Seed 332.
- **Smallest feasible sample size: 50.** Expected positives at 50 / 100 / 200 / 500 / 1000 / 2000 rows: 17.6 / 35.2 / 70.3 / 175.8 / 351.7 / 703.3.

## 6. Mammography: `prepare_mammography.py`

- **Source.** https://raw.githubusercontent.com/jbrownlee/Datasets/master/mammography.csv
- **Target.** class '1' (calcification found) = 1, class '-1' (not found) = 0 (already binary; '1' is the minority class).
- **Missing values.** 0 empty cells.
  - Rows dropped: **0**.
  - Columns dropped for more than 30% missing in the pool: none.
  - Number cells filled with the pool median: none.
- **Categorical columns.** none.
- **Columns dropped (and why).** none.
- **Constant in the pool (dropped).** none.
- **Final.** 11,183 rows, 6 features, prevalence 2.32% (260 ones, 10,923 zeros). Pool 7,828 rows at 2.32%, test 3,355 rows at 2.32%. Seed 332.
- **Smallest feasible sample size: 500.** Expected positives at 50 / 100 / 200 / 500 / 1000 / 2000 rows: 1.2 / 2.3 / 4.6 / 11.6 / 23.2 / 46.5.

## 7. Rain in Australia (weatherAUS): `prepare_rain_australia.py`

- **Source.** https://raw.githubusercontent.com/acakin/weatherAUS/master/weatherAUS.csv
- **Target.** RainTomorrow 'Yes' = 1, 'No' = 0 (already binary; 'Yes' is the minority class).
- **Missing values.** missing values in RainTomorrow (target) (3,267).
  - Rows dropped: **3,267** (RainTomorrow (the target) is missing).
  - Columns dropped for more than 30% missing in the pool: Evaporation (42.9%), Sunshine (47.8%), Cloud9am (37.9%), Cloud3pm (40.3%).
  - Number cells filled with the pool median: 52,622 cells in 12 columns.
  - Category cells that were missing and became their own level: WindGustDir (9,330), WindDir9am (10,013), WindDir3pm (3,778), RainToday (1,406).
- **Categorical columns.** 4 column(s) (WindGustDir, WindDir9am, WindDir3pm, RainToday) became **50 new columns**.
- **Columns dropped (and why).** `Date`: a calendar date, not a measurement (would act as a row identifier); `Location`: text label with 49 places; one-hot would add 48 columns that mostly describe where, not the weather.
- **Constant in the pool (dropped).** none.
- **Final.** 142,193 rows, 62 features, prevalence 22.42% (31,877 ones, 110,316 zeros). Pool 99,535 rows at 22.42%, test 42,658 rows at 22.42%. Seed 332.
- **Smallest feasible sample size: 50.** Expected positives at 50 / 100 / 200 / 500 / 1000 / 2000 rows: 11.2 / 22.4 / 44.8 / 112.1 / 224.2 / 448.4.

## 8. Letter Recognition: `prepare_letter_recognition.py`

- **Source.** https://raw.githubusercontent.com/aiez/klassif/main/letter.csv
- **Target.** 26 letter classes made binary: vowels A, E, I, O, U = 1 (minority class), the 21 consonants = 0. Y is counted as a consonant.
- **Missing values.** 0 empty cells.
  - Rows dropped: **0**.
  - Columns dropped for more than 30% missing in the pool: none.
  - Number cells filled with the pool median: none.
- **Categorical columns.** none.
- **Columns dropped (and why).** none.
- **Constant in the pool (dropped).** none.
- **Final.** 20,000 rows, 16 features, prevalence 19.39% (3,878 ones, 16,122 zeros). Pool 14,000 rows at 19.39%, test 6,000 rows at 19.38%. Seed 332.
- **Smallest feasible sample size: 50.** Expected positives at 50 / 100 / 200 / 500 / 1000 / 2000 rows: 9.7 / 19.4 / 38.8 / 97.0 / 193.9 / 387.9.

## 9. Connect-4: `prepare_connect4.py`

- **Source.** https://raw.githubusercontent.com/ducanng/Decision-Tree-with-scikit-learn/master/connect-4.data
- **Target.** 3 outcomes made binary: 'loss' or 'draw' = 1 (not a win for the first player, the minority class), 'win' = 0.
- **Missing values.** 0 empty cells.
  - Rows dropped: **0**.
  - Columns dropped for more than 30% missing in the pool: none.
  - Number cells filled with the pool median: none.
- **Categorical columns.** 42 column(s) (sq1, sq2, sq3, sq4, sq5, sq6, sq7, sq8, sq9, sq10, sq11, sq12, sq13, sq14, sq15, sq16, sq17, sq18, sq19, sq20, sq21, sq22, sq23, sq24, sq25, sq26, sq27, sq28, sq29, sq30, sq31, sq32, sq33, sq34, sq35, sq36, sq37, sq38, sq39, sq40, sq41, sq42) became **84 new columns**.
- **Columns dropped (and why).** none.
- **Constant in the pool (dropped).** none.
- **Final.** 67,557 rows, 84 features, prevalence 34.17% (23,084 ones, 44,473 zeros). Pool 47,289 rows at 34.17%, test 20,268 rows at 34.17%. Seed 332.
- **Smallest feasible sample size: 50.** Expected positives at 50 / 100 / 200 / 500 / 1000 / 2000 rows: 17.1 / 34.2 / 68.3 / 170.8 / 341.7 / 683.4.

## 10. Avila (training split): `prepare_avila.py`

- **Source.** https://raw.githubusercontent.com/simonharris/cleandata/master/offline_data/AvilaTR.csv
- **Target.** 12 scribe-style classes made binary: class 'A' = 1 (the minority class), the other 11 classes = 0.
- **Missing values.** 0 empty cells.
  - Rows dropped: **0**.
  - Columns dropped for more than 30% missing in the pool: none.
  - Number cells filled with the pool median: none.
- **Categorical columns.** none.
- **Columns dropped (and why).** none.
- **Constant in the pool (dropped).** none.
- **Final.** 10,430 rows, 10 features, prevalence 41.09% (4,286 ones, 6,144 zeros). Pool 7,301 rows at 41.09%, test 3,129 rows at 41.10%. Seed 332.
- **Smallest feasible sample size: 50.** Expected positives at 50 / 100 / 200 / 500 / 1000 / 2000 rows: 20.5 / 41.1 / 82.2 / 205.5 / 410.9 / 821.8.

