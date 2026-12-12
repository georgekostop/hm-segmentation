# H&M customer segmentation: getting rare shoppers to buy more often

**Objective:** *"I want active club members who rarely shop to buy more often."*

This repo follows the course's ten-step segmentation guide (Dolnicar, Grün and Leisch 2018) on the
H&M Kaggle data.

- **Deliverable 1:** [`segmentation_report.html`](segmentation_report.html). It documents the ten steps. Each step
  has a *Decision* box, a *Why* box and an *Evidence* box. Download the file and open it in a browser.
  The extra checks behind it are on a companion page, [`extra_checks.html`](extra_checks.html), linked from the steps.
- **Deliverable 2:** the Python code for every step is in [`src/`](src). One command runs all of it.

## Run it

```bash
pip install -r requirements.txt
# put articles.csv, customers.csv, transactions_train.csv in data/   (see data/README.md)
python run_all.py --quick      # the ten steps, about 40 minutes
```

`--quick` runs every step of the ten-step process and builds both pages. It skips only the extra checks
(other scalings and outliers, other scores, 255 column combinations and dimension reduction, maps, synthetic data,
other definitions of "on sale")
and reuses their results, which are already in `outputs/`. For the full run also install
`pip install -r requirements-extra.txt` (UMAP and PyTorch, used only by those extra checks).

To only rebuild the two HTML pages from the results already in `outputs/` (about a minute):

```bash
python src/build_report.py
```

A full run (`python run_all.py`) takes about 105 minutes on a laptop. Step 0 (joining the 3.5 GB of transactions)
takes about 10 minutes, the Step 8 bootstrap about 15, the check of 255 column combinations and dimension reduction
about 30, and the synthetic-data check about 25. Useful options:

```bash
python run_all.py --from 4     # start from a later step (earlier outputs must exist)
python run_all.py --only 10    # one step only
python tests/test_pipeline.py      # unit tests (need the outputs)
python tests/test_report_numbers.py # the key numbers written in the report's sentences match outputs/ (20 checks; build_report.py runs it)
```

The row order is fixed (sorted by `customer_id`) and every random step has a seed, so a run gives the same
results as the ones committed in `outputs/`.

## The ten steps and where they are

| Step | Script in `src/` | What it does |
|---|---|---|
| 0 | `step00_merge.py` | Joins transactions, customers and articles into `data/merged.parquet` |
| 1 | `step01_decide.py`, `step01b_tenure_check.py` | Goal and target conditions. Selects ACTIVE club members who are reachable (newsletter), bought at least once in the year before (the data starts in September 2018), and had 1–2 purchase days in the last year. The check shows who that last rule removes |
| 2 | `step02_understand.py` | Data dictionary: what every column means, its type and missing values |
| 3 | `step03_clean.py` | Cleaning rules (contradictory newsletter fields, bulk buyers, duplicate rows), with a log of what each rule removed |
| 4 | `step04a_build_columns.py`, `step04b_describe_columns.py`, `step04c_choose_columns.py` | One row per customer; descriptive statistics, histograms and correlations of the 13 candidates; each column gets a role (form groups / describe / filter / leave out) by the guide's five rules |
| 5 | `step05_prepare.py` | Logarithms for skewed amounts, then every column on a 0-to-1 scale |
| 6 | `step06_kmeans.py` | k-means for 2 to 10 groups, 50 random starts each |
| 7 | `step07_options.py`, `step07b_indices.py` | Silhouette and smallest-group size per option; elbow, Calinski-Harabasz, Davies-Bouldin and a Bayesian Gaussian mixture |
| 8 | `step08a_stability.py`, `step08b_centres.py`, `step08c_alternatives.py`, `step08d_rule_by_option.py`, `step08e_sale_proxy.py` | The Step 10 group rule applied to every option; other definitions of "bought on sale" with everything after Step 4 rerun; Bootstrap stability (Jaccard, 100 samples), centres back in original units to choose the number of groups, and a check: could fewer columns (all 255 combinations) or dimension reduction (PCA, UMAP, t-SNE) do better? |
| 9 | `step09_describe.py`, `step09b_maps.py`, `step09c_what_they_buy.py` | Group profiles (medians), top products, names; maps of the groups with PCA, UMAP and t-SNE; what each group buys against the pool (the evidence behind the messages) |
| 10 | `step10a_baseline_2019.py`, `step10b_targets.py`, `step10c_test_design.py`, `step10d_backtest.py` | Knock-outs, customer filters, a 20% control group, the 2019 baseline, the smallest detectable lift (baselines from the backtest; Bonferroni for the two arms of group 1), a comparison with plain rules, a Bayesian reading of the test (simulated), and a backtest (Steps 1-6 rerun at 2020-07-28, with the group decisions remade by a written rule, then who really bought again, and on how many days, in the next 8 weeks; plus the timing of purchases and a buying-rhythm model, BG/NBD, fitted on data up to the cutoff only). The test also gives the power of offer vs no offer and of a later pilot beyond the 26-week line. `step10d` runs before `step10b`, which uses its rates |
| check | `check_preparation.py`, `check_synthetic.py`, `tests/test_pipeline.py` | Other scalings and multivariate outliers (Isolation Forest, robust Mahalanobis); synthetic data (one field at a time, cross-tabs, CART, TVAE, plus CART and a tuned TVAE on finer bands and synthpop-style sequential CART; a copy check; Gaussian mixture and latent class analysis on the known-answer test); unit tests |
| report | `report_figures.py`, `build_report.py` | Figures and the two HTML pages (`segmentation_report.html`, `extra_checks.html`), filled from the CSVs in `outputs/` |

## Folder layout

```
run_all.py                 runs every step in order
segmentation_report.html   Deliverable 1: the ten steps
extra_checks.html          companion page: the extra checks behind the steps
src/                       one script per step, plus src/report/ (report template and the guide's CSS)
tests/test_pipeline.py     unit tests
tests/test_report_numbers.py  checks the numbers written in the report's sentences against outputs/
data/                      the three Kaggle files go here (not in git)
outputs/steps1-3/          the pool of customers: Steps 1-3 and the per-customer columns
outputs/steps4-10/         everything from Step 4 on: roles, groups, stability, profiles, campaign list
                           (the per-customer files, about 50 MB, are kept so the report and the tests can be
                           rebuilt in a minute without the 2-hour run; customer ids are Kaggle's anonymous hashes)
```

### Decisions made by hand

Three choices are the analyst's, not a script's. Each is a small file in `outputs/steps4-10/`, and the report
explains it:

- `k_chosen.txt`: **9 groups** (Step 8). This is the fewest stable groups that put the target customers in
  groups of their own.
- `names.csv`: the plain-language name of each group (Step 9).
- `decisions.csv`: keep or knock out each group against the Step 1 conditions (Step 10).

If you change the data or the columns, look at the Step 8 and Step 9 outputs again before reusing these files.

## Main results

- **79,889** active club members who rarely shop, after cleaning.
- **9 groups**, all stable: the weakest group's bootstrap overlap is 0.97. The silhouette is low (0.24, "no real structure" in the guide's bands), so
  the groups divide a smooth spread rather than separate types of people.
- **3 target groups:** recent online Ladieswear, recent online mixed wardrobe, and recent store Ladieswear.
  That is **31,485 customers**, with a 20% control group.
- **Plain rules would find the same customers:** all 31,485 are among the 37,467 the rules pick. The groups'
  added value is the message for each group, not the list itself. The report discusses this.

The full reasoning is in the report.
