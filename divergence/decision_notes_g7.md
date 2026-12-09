# Week 4, Task 1: decisions behind each difference (Group 7's view)

Our rows of the divergence table come from our own logs (`divergence_table_g7.csv`). What we say about
Group 1's versions is as Group 1 reported it in the joint summary; we have not run their scripts.

Datasets that were identical in the clean data: aps_failure, miniboone, nomao. They differ only in the split
seed (Group 1 used 42 in Week 3, we use 332).

| Dataset | What differs | Decision that caused it | Which choice we think is better justified |
| --- | --- | --- | --- |
| higgs | 1,000,000 rows (OpenML 42769) against our 98,050 rows (OpenML 23512), 28 features in both | The instructions did not pin an OpenML ID, so each group picked a different copy | Neither is wrong. Component B caps the training pool at 20,000 rows, so the larger copy adds little to the fits. Pin one ID. We suggest 23512 because it is the copy recorded in our register. |
| adult (rows) | 48,842 rows (Group 1) against 45,222 rows (ours) | Group 1 filled 6,465 missing cells with the most common value; we dropped the 3,620 rows with a missing value | Of the two, dropping does not invent values. A third option is better than both: keep a missing category as its own level, as we did for Bank Marketing. Our own policy is not consistent here. |
| adult (columns) | 96 features (Group 1) against 80 (ours) | We dropped education (a text copy of education_num) and fnlwgt (a survey weight) | Ours: education repeats education_num, and fnlwgt describes the survey, not the person. |
| porto_seguro (copy) | 119 features (Group 1, OpenML 42742) against 86 (ours, OpenML 42206); 595,212 rows in both | Different OpenML copies. Group 1 reports that 42206 lacks the 20 ps_calc_* columns | Not a quality judgement. Pin one ID. |
| porto_seguro (high-cardinality column) | ps_car_11_cat kept as its top 20 levels (Group 1) against dropped (ours) | Our rule drops any categorical column with more than 20 levels | Group 1's: it keeps information that we throw away. Our rule is simpler, but it discards a column. |
| bank_marketing | 39 features (Group 1) against 41 (ours); 45,211 rows in both | We kept unknown as its own category in 4 columns (poutcome 36,959 rows, contact 13,020, education 1,857, job 288); Group 1 mostly filled unknown with the most common value | Ours: unknown is an answer (for example no earlier campaign), not random missing data, and filling it invents values for 28.8% of rows in contact. |

## What we would change if we agreed one policy
1. Pin the OpenML ID for every shared dataset (we suggest higgs 23512 and porto_seguro 42206 or 42742, to be agreed).
2. One missing-value policy: categorical missing becomes its own level, numeric missing gets the pool median. Adult would then keep all 48,842 rows.
3. One rule for high-cardinality columns: keep the top 20 levels and group the rest as "other".
4. One split seed (332), so the test rows are identical.

Items 2 and 3 would change our Adult and Porto Seguro files and their MD5s, so we have not applied them. They are for the joint report.
