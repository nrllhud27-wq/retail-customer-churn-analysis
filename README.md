# Retail Customer Churn Analysis
### End-to-End Data Analysis Project: Python (Pandas, scikit-learn)

📄 **[Read the full technical documentation →](docs/TECHNICAL_DOCUMENTATION.md)** *(data checks, churn definition, modelling choices, and evaluation)*

---

## Executive Summary

Analysis of **100,000 retail customer–product records** to understand who stops buying and how reliably purchase behaviour can estimate it. Churn is defined as no purchase on or before 2018-08-01 (about six months before the end of the data), which applies to **66.6%** of records.

The strongest pattern is **purchase frequency**: churn falls from 79.1% for records with one transaction to 15.2% for those with 51 or more, with a sharp drop between 10 and 11 transactions. Product matters far less (60.1% to 68.2%), and transaction amount adds almost nothing once frequency is known. Value is highly concentrated: Loyal records are 25.2% of the data but hold 81.0% of total spend, while churned records hold only 26.3% of spend.

A Logistic Regression model estimates churn probability with a **ROC-AUC of 0.74** and **76.2% accuracy** (baseline: 66.6%). Probabilities are calibrated to the real churn rate and scored out-of-fold.

---

## Key Metrics

| KPI | Value |
|---|---|
| Customer–product records | 100,000 (73,194 distinct Customer_IDs) |
| Actual churn rate | 66.6% |
| Model ROC-AUC (test / 5-fold CV) | 0.737 / 0.740 ± 0.002 |
| Accuracy vs baseline | 76.2% vs 66.6% |
| Precision / recall (churn, threshold 0.5) | 77.5% / 90.6% |

---

## Key Findings

- **Frequency drives churn.** Churn is 79.1% at 1 transaction, 72.4% at 4–10, 30.6% at 11–50, and 15.2% at 51+.
- **Product differences are modest:** Jaket 68.2%, Sepatu 67.3%, Baju 62.8%, Tas 60.1%.
- **Value is concentrated.** Loyal records hold 81.0% of total spend. At Risk records have high spend per record (avg 18.2M vs 1.6M for Lost), and 4,993 of them are High value.
- **Lost is the largest segment** (38.7% of records), followed by Loyal (25.2%), Regular (24.9%), and At Risk (11.3%).
- **The model is useful but moderate.** It rarely misses churned records (recall 90.6%) but flags many active ones, so the threshold should be chosen for the campaign.

## Recommendations

- **Short-term:** Focus retention on first purchases. Records with 1–2 transactions churn at roughly 77–79%.
- **Medium-term:** Run a win-back test on the 4,993 At Risk × High value records, and test a loyalty milestone near 10–11 purchases.
- **Long-term:** Collect a unique customer key and transaction-level dates so churn can be predicted prospectively.

*These are hypotheses to test, not proven cause-and-effect relationships.*

---

## Analysis Preview

**Churn rate by product**
![Churn by product](outputs/figures/01_churn_rate_by_product.png)

**Churn rate by purchase frequency**
![Churn by frequency](outputs/figures/03_churn_by_frequency.png)

**ROC curve (test set)**
![ROC curve](outputs/figures/05_roc_curve.png)

---

## Limitations

- Churn is defined from the last transaction date, so the model estimates which records have lapsed. It is not a forecast of future churn.
- `Customer_ID` is not unique, so results are at record level.
- Lost and At Risk segments are 100% churned by construction.
- No time-based validation and no control group, so findings are associations.

See Section 11 of the technical documentation for the full list.

---

## Tech Stack

`Python` (Pandas, NumPy, scikit-learn, Matplotlib)

## Repository Structure

```
/notebooks  → churn_analysis.ipynb (checks, churn label, RFM, model, export)
/outputs    → summary tables, model metrics, figures
/docs       → full technical documentation
README.md
```

The dataset is not published in this repository. To reproduce, place your copy of `data_retail.csv` next to the notebook and run it from top to bottom. The notebook also writes the scored file `retail_monitoring_data.csv` locally.

---

## Author

*Nurul Huda*
Data Analyst Portfolio Project
