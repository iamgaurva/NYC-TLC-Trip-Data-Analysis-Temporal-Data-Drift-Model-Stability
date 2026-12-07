# NYC TLC Trip Data Analysis: Temporal Data Drift & Model Stability

A machine learning evaluation framework that measures how a trained model's reliability degrades when real-world data changes over time. It compares NYC Taxi & Limousine Commission (TLC) trips from **pre-COVID (2019)** and **post-COVID (2024)** using statistical drift tests and a custom **Stability Index**.

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange)
![Status](https://img.shields.io/badge/Status-Completed-green)

---

## Why this project

Models are usually evaluated on data that looks like their training data. In production, data changes: behavior shifts, seasons change, and events like COVID reshape patterns. This project asks:

- **How much does the data distribution change between two periods?**
- **How much does model performance drop as a result?**
- **Can we summarize a model's reliability under shift in a single number?**

## Key results

| Metric | Result |
|---|---|
| Dataset size | 200K NYC TLC trip records |
| Time periods compared | Pre-COVID (2019) vs Post-COVID (2024) |
| Custom Stability Index | **0.803** |
| Validation R² (same period) | 0.7548 |
| Validation R² (after shift) | 0.6061 |
| Top-20 feature overlap across periods | 90% |
| Adversarial validation AUC | [add your value] |

**Main finding:** model performance dropped noticeably under temporal shift (R² from 0.7548 to 0.6061), even though 90% of the top 20 most predictive features stayed the same. This suggests the model's reliability depends on more than which features matter: the *distribution of those features* shifted.

> [Add one sentence on which features drifted most, based on your KS test results.]

## Approach

1. **Data preparation:** clean and sample 200K trip records from each period, and engineer features such as [list your features, e.g. trip distance, pickup hour, passenger count].
2. **Baseline model:** train a [model name, e.g. Random Forest / Linear Regression] on the 2019 data to predict [target, e.g. fare amount / trip duration].
3. **Drift detection:**
   - **Kolmogorov-Smirnov (KS) tests** compare each feature's distribution across periods.
   - **Adversarial validation** trains a classifier to tell 2019 from 2024 records. The easier it is, the larger the shift.
4. **Performance under shift:** evaluate the same model on 2024 data and compare R² against the same-period baseline.
5. **Stability Index:** a custom score that summarizes how stable the model's behavior is under shift. [Add one line on the formula, e.g. "ratio of shifted-data performance to baseline performance, adjusted by feature overlap".]

## Tech stack

- **Language:** Python
- **Libraries:** Pandas, NumPy, Scikit-learn, SciPy (KS tests)
- **Environment:** Google Colab / Jupyter Notebook

## Repository structure

```
.
├── README.md
├── requirements.txt
├── data/                 # Data download instructions (raw files not committed)
├── notebooks/
│   └── analysis.ipynb    # Main analysis notebook
├── src/                  # Optional: reusable functions (drift tests, stability index)
└── results/
    └── figures/          # Plots: distributions, R² comparison, feature importance
```

> Adjust this tree to match your actual repository.

## Getting started

```bash
# 1. Clone the repository
git clone https://github.com/iamgaurva/[your-repo-name].git
cd [your-repo-name]

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download the data (see data/README or the link below)

# 4. Open the notebook
jupyter notebook notebooks/analysis.ipynb
```

**Data source:** [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page). Download the 2019 and 2024 files and place them in `data/`.

## Results and visuals

Add 2 to 3 images here, since they make the repository much more engaging:

- Feature distribution comparison (2019 vs 2024)
- KS test statistics per feature
- R² before and after the shift

```markdown
![Feature drift](results/figures/feature_drift.png)
```

## Limitations and future work

- Evaluated on **temporal** shift only. Spatial shift (borough-level) is a natural next step.
- Results are based on a [model name] baseline. Other models may react differently to shift.
- Possible extensions: drift-aware retraining, monitoring in a live pipeline, and testing additional drift metrics.

## Author

**Kumar Gaurav**
Integrated M.Tech CSE, Noida Institute of Engineering and Technology (2023 to 2028)

[GitHub](https://github.com/iamgaurva) | [LinkedIn](https://www.linkedin.com/in/iamgaurravv)

## License

This project is licensed under the MIT License. See `LICENSE` for details. *(Add a LICENSE file, or remove this section.)*
