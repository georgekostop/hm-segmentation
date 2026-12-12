"""Run the whole segmentation, step by step, and build the report.

    python run_all.py              # everything (about 105 minutes; Step 0 ~10 min, Step 8 bootstrap ~15 min, 255 combinations ~30 min, synthetic check ~25 min)
    python run_all.py --from 4     # start from a later step (earlier outputs must exist)
    python run_all.py --only 10    # run a single step
    python run_all.py --quick      # the ten steps only (about 40 minutes): skips the appendix checks and reuses
                                   # their results already in outputs/ (extra checks A1-A6, A8)

Needs the three Kaggle files in data/ (see data/README.md). Results go to outputs/, the report to
segmentation_report.html.
"""
import runpy
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    (0, "step00_merge.py", "Join transactions, customers and articles"),
    (1, "step01_decide.py", "Decide what you want: the pool of active club members who rarely shop"),
    (1, "step01b_tenure_check.py", "Check: who the 'bought in the year before' rule removes"),
    (2, "step02_understand.py", "Understand the data"),
    (3, "step03_clean.py", "Clean the data"),
    (4, "step04a_build_columns.py", "Build one row per customer with every candidate column"),
    (4, "step04b_describe_columns.py", "Descriptive statistics, histograms and correlations of the 13 candidates"),
    (4, "step04c_choose_columns.py", "Choose the columns (form / describe / filter / leave out)"),
    (5, "step05_prepare.py", "Prepare the columns (logs, 0-to-1 scale)"),
    (6, "step06_kmeans.py", "Find the groups (k-means, 2 to 10 groups, 50 starts)"),
    (7, "step07_options.py", "List the options (silhouette, smallest group)"),
    (7, "step07b_indices.py", "More scores: elbow, Calinski-Harabasz, Davies-Bouldin, Bayesian mixture"),
    (8, "step08a_stability.py", "Check the groups are real (100 bootstrap samples)"),
    (8, "step08b_centres.py", "Centres back in original units"),
    (8, "step08d_rule_by_option.py", "The Step 10 group rule applied to every option (one criterion for k)"),
    (8, "step08e_sale_proxy.py", "Check: other definitions of 'bought on sale' (everything after Step 4 rerun)"),
    (8, "step08c_alternatives.py", "Check: fewer columns (255 combinations) or dimension reduction (PCA, UMAP, t-SNE)"),
    (9, "step09_describe.py", "Describe and name the groups"),
    (9, "step09b_maps.py", "Maps of the groups (PCA, UMAP, t-SNE), to look at them"),
    (9, "step09c_what_they_buy.py", "What each group buys: product types against the pool, and the season"),
    (10, "step10a_baseline_2019.py", "Baseline: what rare shoppers did by themselves a year earlier"),
    (10, "step10d_backtest.py", "Backtest: Steps 1-6 at 2020-07-28, then who really bought in the next 8 weeks"),
    (10, "step10b_targets.py", "Choose targets and design the test"),
    (10, "step10c_test_design.py", "Test size curve and the Bayesian reading of the test (simulated)"),
    (11, "check_preparation.py", "Check Step 5: other scalings and multivariate outliers"),
    (11, "check_synthetic.py", "Check with synthetic data"),
    (11, "report_figures.py", "Figures"),
    (11, "build_report.py", "Build segmentation_report.html and extra_checks.html (also runs the unit tests and the report-number checks)"),
]


# appendix checks: skipped by --quick (their results are already in outputs/)
APPENDIX_ONLY = {"step07b_indices.py", "step08c_alternatives.py", "step09b_maps.py", "check_preparation.py", "check_synthetic.py", "step08e_sale_proxy.py"}


def main():
    args = sys.argv[1:]
    start = int(args[args.index("--from") + 1]) if "--from" in args else 0
    only = int(args[args.index("--only") + 1]) if "--only" in args else None
    quick = "--quick" in args
    t0 = time.time()
    for num, script, title in STEPS:
        if (only is not None and num != only) or num < start:
            continue
        if quick and script in APPENDIX_ONLY:
            print(f"(--quick) skipping src/{script}: its results in outputs/ are reused", flush=True)
            continue
        print(f"\n{'=' * 90}\nSTEP {num}: {title}  [src/{script}]\n{'=' * 90}", flush=True)
        t = time.time()
        sys.argv = [script]
        runpy.run_path(str(ROOT / "src" / script), run_name="__main__")
        print(f"--> done in {time.time() - t:.0f}s", flush=True)
    print(f"\nFinished in {(time.time() - t0) / 60:.1f} minutes. Report: {ROOT / 'segmentation_report.html'}")


if __name__ == "__main__":
    main()
