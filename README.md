# Loan Default Prediction

Machine learning model that predicts the probability a customer will default on a loan, built for the in-class competition **Home Credit Default Risk** (GCI Global 2026), based on the original [Kaggle competition](https://www.kaggle.com/c/home-credit-default-risk).

## Results

| Metric | Score |
|---|---|
| 5-fold cross-validation AUC | 0.758 |
| Public leaderboard AUC | [your score] |
| Final rank | [your rank] |

![Leaderboard](images/leaderboard.png)

## Approach

- **Model:** Gradient Boosting (scikit-learn `HistGradientBoostingClassifier`)
- **Validation:** Stratified 5-fold CV, repeated with 2 seeds; test predictions are averaged across all 10 models
- **Feature engineering (~40 new features):**
  - Ratios: credit / income, annuity / income, annuity / credit, goods price / income
  - Aggregates of `EXT_SOURCE_1/2/3`: mean, min, max, std, product, weighted sum
  - Age, employment length and registration ratios
  - Fixed the `DAYS_EMPLOYED = 365243` anomaly and added a flag for it
  - Count encoding and group statistics for categorical columns
- **Evaluation metric:** ROC AUC

## Project structure

```
solution.ipynb   # notebook version
solution.py      # script version (python solution.py <input_dir> <output_csv>)
input/           # train.csv, test.csv, sample_submission.csv (not included)
```

## How to run

1. Download the data from the competition and place it in `input/`.
2. Run `solution.ipynb`, or `python solution.py input output/submission.csv`.

All random seeds are fixed, so results are reproducible.

## Notes

- No external data was used.
- Dataset: Home Credit Default Risk (Kaggle, 2018). The data is not included in this repo.
- License: MIT
