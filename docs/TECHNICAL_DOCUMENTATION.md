# Technical Documentation

This document explains how the retail churn analysis was conducted and why certain decisions were made, from the initial assumptions and data checks to the modelling choices and evaluation. The full workflow is in `notebooks/churn_analysis.ipynb`.

## 1. Background & Objective

**Dataset overview.** The dataset contains 100,000 rows of retail purchase history with eight columns: `no`, `Row_Num`, `Customer_ID`, `Product`, `First_Transaction`, `Last_Transaction`, `Average_Transaction_Amount`, and `Count_Transaction`. The first transaction dates from March 2013 and the last from February 2019. Products are Sepatu (shoes, 49,154 rows), Jaket (jackets, 34,950), Tas (bags, 12,484), and Baju (clothing, 3,412). The currency of the amount column is not specified.

**Unit of analysis.** One row is one *customer–product record*. `Customer_ID` is not a unique key (see Section 2), so counts are reported in **records**, not customers.

**Project objective.** The analysis was designed to answer five business questions:

1. How large is churn, and how is it distributed across products and purchase behaviour?
2. Which behaviours are most strongly associated with churn?
3. Which customer segments hold the most value, and which are slipping away?
4. Can purchase behaviour estimate the probability that a record has churned, and how reliable is that estimate?
5. Which records should a retention team prioritize?

**Analytical approach.** The process followed a clear sequence: data checks → churn definition → exploratory analysis → RFM segmentation → modelling and evaluation → scored export. Every number in this document is produced by the notebook, so it can be reproduced end to end.

## 2. Initial Assumptions vs. What Verification Showed

At the start, several assumptions were made about the data. Each one was tested before use, and several changed the approach.

| Initial assumption | What verification showed | Decision |
|---|---|---|
| `Customer_ID` identifies one customer | 73,194 distinct IDs across 100,000 rows. 19,853 IDs appear more than once, and 5,703 IDs repeat the *same* product | Analyze at **record level**. Report distinct IDs only as a reference |
| The data contains a churn label | It does not | Define churn from `Last_Transaction` (Section 4) |
| Recency can be used as a feature | Recency is built from the same field that defines churn, so it would leak the answer | **Excluded**. Tenure and the last-transaction year are excluded for the same reason |
| An earlier version used `Year_Diff` (last year − first year) as a feature | It is derived from `Last_Transaction`, so it partly leaks the label | **Removed**. Removing it changed ROC-AUC only from 0.720 to 0.718 |
| Quartiles can score Frequency | 49.3% of records have exactly one transaction, so quartiles would split identical records arbitrarily | Use **fixed thresholds** for the Frequency score |
| `class_weight="balanced"` is harmless | It pulled the average predicted probability to 53% while the real churn rate is 66.6%, so the output was not a usable probability | **Removed**. The average predicted probability now matches the real churn rate |
| Clothing has the highest churn | Only the earlier model said so (about 62% predicted vs 49–57% for other products), and that model had no product feature. **Actual** churn: Jaket 68.2%, Sepatu 67.3%, Baju (clothing) 62.8%, Tas 60.1% | Claim **dropped**. Product is now a model feature and the actual churn rate is reported |
| Predictions can be made on the training rows | In-sample scores overstate quality | Use **out-of-fold** probabilities (Section 7.4) |
| Zero amounts are errors | Only 20 records have an average amount of 0, and nothing marks them as wrong | **Kept and flagged** with `Zero_Amount_Flag` |

## 3. Tools

| Stage | Tool | Reason |
|---|---|---|
| Checks, cleaning, labelling, segmentation | **Python** (Pandas, NumPy) | Flexible data handling, and every step is reproducible in one notebook |
| Modelling and evaluation | **scikit-learn** | Pipelines, stratified splitting, cross-validation, and standard evaluation metrics |
| Visualization | **Matplotlib** | Figures are saved automatically to `outputs/figures/` |

## 4. Data Preparation

**4.1 Data quality checks.**

| Check | Result |
|---|---|
| Missing cells | 0 |
| Fully duplicated rows | 0 |
| `Count_Transaction` ≤ 0 | 0 |
| `Last_Transaction` earlier than `First_Transaction` | 0 |
| Average amount = 0 | 20 records |
| Distribution of `Count_Transaction` | Extremely skewed: median 2, up to the thousands |

**4.2 Cleaning.**

- Timestamps are Unix epoch values in milliseconds and were converted to dates.
- `no` was renamed to `Record_ID`, and the duplicate row counter `Row_Num` was dropped.
- No values were imputed or removed.

**4.3 Churn definition.** The reference date is the latest transaction in the data (2019-02-01). A record is **churned** if its last transaction is on or before **2018-08-01**, which is 184 days (about six months) of inactivity before the reference date. Overall, **66.6%** of records are churned. This cutoff is a convention: it is not given in the data and was not tested against alternatives.

**4.4 Derived fields.**

| Field | Definition |
|---|---|
| `Recency_Days` | Reference date − `Last_Transaction` |
| `Recency_Bucket` | 0–30, 31–90, or >90 days |
| `Total_Spend` | `Average_Transaction_Amount × Count_Transaction` |
| `Frequency_Band` | 1, 2, 4–10, 11–50, or 51+ transactions (no record has exactly 3) |
| `Is_Churn` | 1 if `Last_Transaction` ≤ 2018-08-01 |

## 5. Exploratory Analysis

- **Churn by product.** Jaket 68.2%, Sepatu 67.3%, Baju 62.8%, Tas 60.1%. The spread between products is only about 8 percentage points.
- **Churn by purchase frequency is the strongest pattern.** Records with 1 transaction churn at 79.1%, 2 transactions at 77.2%, 4–10 at 72.4%, 11–50 at 30.6%, and 51+ at 15.2%. The sharp drop happens between 10 and 11 transactions.
- **Recency.** 77,378 records (77.4%) have had no purchase for more than 90 days, and 86.0% of them are churned. Records seen within the last 90 days have 0% churn. This is true **by construction**, because the churn cutoff is 184 days.
- **Skew.** Both `Count_Transaction` and `Average_Transaction_Amount` are heavily right-skewed, so both were log-transformed for the model.

![Churn by purchase frequency](../outputs/figures/03_churn_by_frequency.png)

## 6. RFM Segmentation

**6.1 Scoring.**

| Dimension | Field | Scoring |
|---|---|---|
| Recency (R) | `Recency_Days` | Quartiles, 4 = most recent |
| Frequency (F) | `Count_Transaction` | Fixed thresholds: 1 → 1, 2 → 2, 4–10 → 3, 11+ → 4 (counts: 49,255 / 14,272 / 15,016 / 21,457) |
| Monetary (M) | `Total_Spend` | Quartiles, 4 = highest |

Fixed thresholds were used for Frequency because roughly half of all records share a single value, and quartiles would split identical records into different groups.

**6.2 Segment rules.** Segments use Recency and Frequency. Monetary defines a separate value tier.

| Segment | Rule |
|---|---|
| Loyal | R ≥ 3 and F ≥ 3 |
| Regular | R ≥ 3 and F ≤ 2 (recent, low frequency) |
| At Risk | R ≤ 2 and F ≥ 3 |
| Lost | R ≤ 2 and F ≤ 2 |

Value tier: **High** = M score 4, **Medium** = M score 2–3, **Low** = M score 1.

**6.3 Results.**

| Segment | Records | Share | Churn rate | Avg days since last purchase | Median transactions | Avg total spend | Share of total spend |
|---|---|---|---|---|---|---|---|
| Lost | 38,659 | 38.7% | 100% | 790 | 1 | 1,649,856 | 3.9% |
| Loyal | 25,183 | 25.2% | 21.1% | 98 | 26 | 52,736,059 | 81.0% |
| Regular | 24,868 | 24.9% | 45.5% | 168 | 1 | 1,715,226 | 2.6% |
| At Risk | 11,290 | 11.3% | 100% | 710 | 6 | 18,240,525 | 12.6% |

Value is highly concentrated. The High value tier holds **91.5%** of total spend, and its median record has 28 transactions, against a median of 1 for the Medium and Low tiers. Churned records are 66.6% of all records but hold only **26.3%** of total spend.

**6.4 How to read the segments.** Churn is defined from `Last_Transaction`, and Recency is built from the same field. Every record with R ≤ 2 is therefore churned by construction (Lost and At Risk both show 100%). The segments describe behaviour and are useful for reporting. They are not an independent test of the model.

## 7. Churn Model

**7.1 Design choices.**

| Choice | Decision | Reason |
|---|---|---|
| Algorithm | Logistic Regression | Interpretable, and its coefficients explain what drives the estimate |
| Features | `log1p(Count_Transaction)`, `log1p(Average_Transaction_Amount)`, product (one-hot) | Purchase behaviour and product only |
| Excluded | Recency, tenure, last-transaction year, RFM segments | All derived from `Last_Transaction`, which defines the label |
| Scaling | `StandardScaler` inside a pipeline | Makes coefficients comparable and avoids leakage from the test set |
| Class weights | None | Keeps predicted probabilities calibrated to the real churn rate |
| Split | 75% train / 25% test, stratified, `random_state=42` | Preserves the 66.6% churn rate in both sets |

**7.2 Results (held-out test set, 25,000 records).**

| Metric | Value |
|---|---|
| Baseline accuracy (always predict churn) | 66.6% |
| Model accuracy | **76.2%** |
| ROC-AUC | **0.737** |
| 5-fold cross-validated ROC-AUC | 0.740 ± 0.002 (folds: 0.743, 0.742, 0.741, 0.737, 0.737) |
| Precision (churn) | 77.5% |
| Recall (churn) | 90.6% |
| Brier score | 0.177 |
| Mean predicted probability vs actual churn rate | 66.8% vs 66.6% |

Confusion matrix at threshold 0.5:

| | Predicted active | Predicted churn |
|---|---|---|
| **Actual active** | 3,975 | 4,383 |
| **Actual churn** | 1,564 | 15,078 |

The model rarely misses a churned record, but it also flags many active records: only 47.6% of active records are classified correctly at this threshold.

![ROC curve](../outputs/figures/05_roc_curve.png)

**7.3 Calibration, drivers, and thresholds.**

- **Calibration.** Predicted probabilities track actual churn closely in most deciles. The largest gap is decile 3 (56% predicted vs 67% actual).
- **Drivers.** Purchase frequency dominates. Standardized coefficients: `log_Count_Transaction` −1.03 (odds ratio 0.36 per standard deviation), `product_Tas` −0.14, `product_Baju` −0.12, `log_Average_Transaction_Amount` −0.03, `product_Jaket` −0.02, `product_Sepatu` +0.15. Once frequency is known, transaction amount has almost no effect.
- **Threshold trade-off.** 0.5 is a default, not a business decision.

| Threshold | Precision | Recall | Share of records flagged |
|---|---|---|---|
| 0.3 | 72.2% | 97.2% | 89.6% |
| 0.5 | 77.5% | 90.6% | 77.8% |
| 0.7 | 79.4% | 74.6% | 62.6% |
| 0.8 | 81.1% | 52.5% | 43.1% |

**7.4 Out-of-fold scoring.** Scoring the rows the model was trained on would overstate its quality. Each record in the exported file is scored by a model that **never saw it**, using 5-fold cross-validated probabilities. The mean out-of-fold probability is 66.6%, matching the actual churn rate, and the out-of-fold ROC-AUC is 0.740.

Records are grouped into risk bands:

| Risk band | Records | Share | Actual churn rate |
|---|---|---|---|
| Low (<40%) | 18,380 | 18.4% | 23.5% |
| Medium (40–70%) | 19,374 | 19.4% | 65.8% |
| High (>70%) | 62,246 | 62.2% | 79.6% |

Because the High band holds 62% of records, it is too broad to prioritize on its own. A higher threshold (for example 0.8) narrows the list at the cost of recall.

## 8. Outputs

The notebook writes all results to `outputs/`:

| File | Content |
|---|---|
| `retail_monitoring_data.csv` | Every record with its segment, value tier, out-of-fold churn probability, predicted status, and risk band (100,000 rows). Created locally when the notebook runs and not committed to this repository, because it contains the full source dataset |
| `summary_by_*.csv` | Summary tables by product, segment, value tier, recency bucket, and risk band |
| `summary_spend_concentration.csv` | Share of records vs share of total spend by segment |
| `model_coefficients.csv` and `model_metrics.json` | Model drivers and evaluation metrics |
| `figures/` | Seven figures: churn by product, feature distributions, churn by frequency, segment distribution, ROC curve, calibration, and coefficients |

The repository includes the summary tables, model files, and figures. These are aggregates and contain no record-level data.

## 9. Key Findings & Evidence

| Question | Finding | Evidence |
|---|---|---|
| How large is churn? | Two thirds of records have lapsed | 66.6% of records churned, using a 184-day inactivity rule |
| What drives churn? | Purchase frequency, by far | Churn falls from 79.1% (1 transaction) to 15.2% (51+). Coefficient −1.03, odds ratio 0.36 per standard deviation |
| Is there a threshold effect? | Yes, between 10 and 11 transactions | Churn is 72.4% for 4–10 transactions and 30.6% for 11–50 |
| Does product matter? | Only modestly | Jaket 68.2%, Sepatu 67.3%, Baju 62.8%, Tas 60.1%. The earlier "clothing churns most" finding was an artefact and was dropped |
| Does spend matter? | Not on its own | Amount coefficient −0.03. High-value records are mostly high-frequency records (median 28 transactions) |
| Where is the value? | In a small group of loyal, frequent records | Loyal is 25.2% of records but 81.0% of total spend. Churned records are 66.6% of records but 26.3% of spend |
| Who should be won back first? | At Risk records with high spend | 4,993 At Risk × High value records. At Risk averages 18.2M total spend per record, against 1.6M for Lost |
| How good is the model? | Useful but moderate | ROC-AUC 0.74 (CV 0.740 ± 0.002); accuracy 76.2% vs a 66.6% baseline; recall 90.6% |
| Are the probabilities usable? | Yes, on average | Mean predicted 66.8% vs actual 66.6%. Risk bands separate 23.5% (Low) from 79.6% (High) actual churn |

## 10. Recommendations

These recommendations are hypotheses to test, not proven cause-and-effect relationships.

1. **Focus retention on the first purchases.** Records with 1–2 transactions churn at roughly 77–79%, and they make up about 64% of all records. Test follow-up offers or reminders aimed at a second and third purchase.
2. **Test a loyalty milestone near 10–11 purchases.** Churn drops sharply beyond that point. Whether reaching it *causes* lower churn needs a controlled test.
3. **Prioritize win-back for At Risk × High value records (4,993).** They carry high spend per record but have not purchased for about two years.
4. **Use a higher probability threshold for campaigns.** The High band covers 62% of records. A threshold near 0.8 flags 43% of records at 81% precision.
5. **Do not allocate retention budget by product alone.** Product differences are small compared with frequency.
6. **Improve the data.** Provide a unique customer key, transaction-level dates, and a label based on a prospective window, so that churn can be predicted before it happens.

## 11. Limitations & Assumptions

- **Retrospective label.** Churn is defined from `Last_Transaction`, so the model estimates which records *have lapsed* given their behaviour. It is not a forecast of future churn.
- **Frequency is partly mechanical.** A record that stayed active longer has had more time to accumulate transactions, so part of the frequency effect reflects how long the record was active. Tenure itself was excluded because it would leak the label.
- **`Customer_ID` is not unique.** Results are at record level, and the number of real customers is unknown.
- **Segments are partly circular.** Lost and At Risk are 100% churned by construction, and records seen in the last 90 days are 0% churned.
- **Random split.** There was no time-based validation, because the label depends on a single observation window.
- **Cutoff not tested.** The 2018-08-01 cutoff was not tested against alternatives.
- **Unspecified currency.** Spend values are used on a relative basis only.
- **Zero-amount records.** 20 records with an average amount of 0 were kept and flagged.
- **Associations, not causes.** No experiment or control group was available.

## 12. How to Reproduce

1. Place your copy of `data_retail.csv` in the working folder (or change `DATA_PATH` in the first code cell). The dataset is not published in this repository.
2. Run `notebooks/churn_analysis.ipynb` from top to bottom. It requires Python 3, pandas, numpy, matplotlib, and scikit-learn.
3. The notebook writes all results to `outputs/`, as listed in Section 8. With `random_state=42`, the results are reproducible.

## 13. What I Learned

- A feature can hide the label. Recency was excluded, but `Year_Diff` was built from the same column and still leaked part of the answer. Checking where each feature comes from matters more than checking its name.
- A headline finding must be checked against actual outcomes. The first "clothing churns most" result came from the model's structure, not from the data.
- `class_weight="balanced"` improves recall but breaks the meaning of a probability. If the output is shown as a risk percentage, it should be calibrated.
- Always test whether an ID column is really unique before calling the rows "customers".
- Scoring the training rows flatters a model. Out-of-fold scoring gives numbers that can be defended.
