# Adult Census Income Classification
### Machine Learning Capstone Project

A binary classification project that predicts whether an individual's annual income is **greater than $50,000** using census-related demographic and employment attributes.

## Team Members
- Demiana Melad
- Rahma Mohammed
- Reda Mohammed
- Khalil Tghyan

## Project Links
- **Dataset (Kaggle):** https://www.kaggle.com/datasets/uciml/adult-census-income
- **Notebook / Google Drive link provided by the team:** https://drive.google.com/file/d/1wXB0gStb1Ho8jsaNtenw352lhL1fO9DQ/view?usp=sharing
- **Final report:** [`project_report.pdf`](project_report.pdf)

> Before submission, confirm that the shared notebook link opens the actual Colab notebook and that the grading team has Viewer access. The supplied URL is a Google Drive file-sharing URL.

## Dataset
The working CSV used in the notebook contains **32,561 rows and 15 columns** (14 input attributes plus the `income` target). The target has two classes:
- `<=50K` → 0
- `>50K` → 1

The class distribution is imbalanced: 75.92% `<=50K` and 24.08% `>50K`.

## Workflow
1. Load the CSV into a Pandas DataFrame and inspect sample rows, dimensions, data types, and categories.
2. Convert the `?` missing-value markers to missing values.
3. Identify and remove 24 duplicate rows.
4. Impute numerical values with the median and categorical values with the most frequent category.
5. Engineer `net_capital = capital.gain - capital.loss` and `has_capital_activity`.
6. Keep the ten most frequent `native.country` categories and group the rest as `Other`.
7. Drop `education` (represented numerically by `education.num`) and `fnlwgt` from the model features.
8. Encode the target and split the data into stratified 80% training and 20% test subsets.
9. Apply numerical preprocessing (median imputation + StandardScaler) and categorical preprocessing (most-frequent imputation + OneHotEncoder) using a ColumnTransformer and pipelines.
10. Compare Logistic Regression, Random Forest, and HistGradientBoosting using 5-fold StratifiedKFold cross-validation.
11. Compare class weighting with SMOTENC and tune decision thresholds using out-of-fold predicted probabilities.

## Models and Results
### Baseline cross-validation
| Model | CV ROC-AUC | CV Accuracy | CV Precision | CV Recall | CV F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9094 | 0.8076 | 0.5692 | 0.8291 | 0.6750 | 0.9032 |
| Random Forest | 0.9204 | 0.8099 | 0.5711 | 0.8482 | 0.6826 | 0.9116 |
| HistGradientBoosting | 0.9283 | 0.8337 | 0.6119 | 0.8476 | 0.7107 | 0.9223 |

### Best tuned holdout configuration
**Class Weight + HistGradientBoosting (threshold 0.65)**
- Accuracy: **0.8571**
- Precision: **0.6844**
- Recall: **0.7551**
- F1-score: **0.7180**
- ROC-AUC: **0.9223**

The highest recall among the reported final configurations is obtained by **SMOTENC + HistGradientBoosting** (threshold 0.50), with recall **0.7787** and F1-score **0.7163**.

## Repository Structure
```text
ML-Capstone-Project/
├── data/
│   └── adult.csv                 # Raw dataset (if redistribution is permitted)
├── notebooks/
│   └── Adult_Census_Income_SMOTENC_Threshold_Comparison-v2.ipynb
├── results/
│   ├── figures/                  # Exported EDA and evaluation plots
│   └── metrics/                  # Saved metric tables / confusion matrices
├── README.md
└── project_report.pdf
```

## How to Run
### Option A: Google Colab
1. Open the notebook using the link above.
2. Upload `adult.csv` to the Colab session (or mount Google Drive and update the file path).
3. Run the notebook cells from top to bottom.

### Option B: Local Python environment
Install the main dependencies:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter imbalanced-learn
```
Then launch Jupyter:
```bash
jupyter notebook
```
Open the notebook in `notebooks/` and ensure `adult.csv` is available at the path expected by the notebook.

## Evaluation Notes
Accuracy alone can hide poor performance on the minority class. Precision, recall, F1-score, ROC-AUC, and confusion matrices are therefore reported. In the confusion matrix, TP/TN represent correct predictions; FP/FN represent the two types of classification error.

The report does not invent exact TP/TN/FP/FN counts where those final tuned counts have not been exported. Add the exact confusion-matrix values from the notebook before final submission if your instructor requires them.

## Reproducibility and Responsible Use
- Use the same train/test split and random seed as the notebook when reproducing the reported metrics.
- Do not fit preprocessing transformations on the held-out test set.
- The dataset contains demographic attributes and reflects historical data. Model outputs should not be used as definitive judgments about individuals. Consider fairness checks before any real-world application.

## References
- Kaggle Adult Census Income: https://www.kaggle.com/datasets/uciml/adult-census-income
- Scikit-learn: https://scikit-learn.org/stable/
- Imbalanced-learn: https://imbalanced-learn.org/stable/
