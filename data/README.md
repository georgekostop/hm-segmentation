# Data

Download the three files of the Kaggle competition
**H&M Personalized Fashion Recommendations**
(https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data)
and put them in this folder:

| File | Size | What it is |
|---|---|---|
| `transactions_train.csv` | 3.5 GB | one row per item bought, 20 Sep 2018 - 22 Sep 2020 |
| `customers.csv` | 207 MB | one row per customer: club status, newsletter, age |
| `articles.csv` | 36 MB | one row per product: type, department, colour |

`python run_all.py` then builds `merged.parquet` here (Step 0) and everything else in `../outputs/`.
