# Fraud Detection ML System
### IEEE-CIS Financial Transaction Fraud Detection


A production-ready fraud detection pipeline built on 590,540 real e-commerce transactions from the IEEE-CIS Fraud Detection dataset. The system identifies fraudulent transactions using gradient-boosted trees with SMOTE-based class imbalance handling, and explains every individual prediction using SHAP values. Served via a FastAPI endpoint with a Streamlit demo dashboard.

**Live demo:** [link coming soon]  
**Dataset:** [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection)

---

## Table of contents

1. [Project overview](#project-overview)
2. [Dataset](#dataset)
3. [Exploratory data analysis](#exploratory-data-analysis)
4. [Feature engineering](#feature-engineering)
5. [Preprocessing](#preprocessing)
6. [Model training](#model-training)
7. [Results](#results)
8. [SHAP explainability](#shap-explainability)
9. [API & deployment](#api--deployment)
10. [Project structure](#project-structure)
11. [Reproducing this project](#reproducing-this-project)

---

## Project overview

Fraud detection is a canonical imbalanced classification problem. Fraudulent transactions represent only 3.5% of all transactions in this dataset, meaning a naive model that predicts "not fraud" for every transaction achieves 96.5% accuracy while being completely useless. This project addresses that core challenge through:

- **SMOTE oversampling** to synthetically balance the training set
Instead of simply copying existing minority data (which can lead to overfitting), SMOTE (Synthetic Minority Over-sampling Technique) creates entirely new, synthetic data points based on the feature similarities of the minority samples.

- **PR-AUC evaluation** instead of accuracy, which is a better metric for imbalanced classification
PR-AUC(Precision-Recall Area Under the Curve) calculates the area under a curve created by plotting Precision against Recall across various decision thresholds.


- **Threshold optimization** to control the precision-recall tradeoff based on business cost
Lowering the threshold increases Recall but lowers Precision. This minimizes False Negatives but increases False Positives. Whereas, raising the threshold increases Precision but lowers Recall. This minimizes False Positives but increases False Negatives. 
Here, the cost of a missed fraud is almost always higher than the cost of a false positive. So, I am trying to lower the threshold.

- **SHAP explainability** to make individual predictions interpretable. Not just "this transaction is fraud" but "here is exactly why"
SHAP (SHapley Additive exPlanations) calculates the contribution of each feature by iteratively testing the model with and without that feature across all possible combinations. This determines exactly how much adding a specific feature changes the final prediction compared to a baseline average.

---

## Dataset

The IEEE-CIS dataset was provided by Vesta Corporation and contains real-world e-commerce transaction data split across two tables:

| Table | Rows | Columns | Description |
|---|---|---|---|
| `train_transaction.csv` | 590,540 | 394 | Core transaction features including amount, card info, email domains, and anonymized Vesta features |
| `train_identity.csv` | 144,233 | 41 | Device and identity features for a subset of transactions |

**Key statistics:**
- Total transactions: 590,540
- Fraudulent transactions: 20,663 (3.50%)
- Legitimate transactions: 569,877 (96.50%)
- Transactions with identity data: 144,233 (24.4%)
- Transactions without identity data: 446,307 (75.6%)

The two tables are joined on `TransactionID` using a left join, preserving all transactions regardless of whether identity data exists.

**To download the dataset:**
```bash
# Accept competition rules at https://www.kaggle.com/competitions/ieee-fraud-detection/rules first
kaggle competitions download -c ieee-fraud-detection -p data/
cd data && unzip ieee-fraud-detection.zip && cd ..
```

---

## Exploratory data analysis

### Class imbalance
The dataset has a severe class imbalance: 96.5% legitimate vs 3.5% fraud. This makes accuracy a misleading metric and motivates the use of PR-AUC as the primary evaluation criterion. A model predicting "not fraud" for every transaction achieves 96.5% accuracy while catching zero fraud cases.

### Transaction amount
| | Median | Mean | Max |
|---|---|---|---|
| Legitimate | $68.50 | — | — |
| Fraud | $75.00 | — | — |

Fraud transactions have a slightly higher median amount but the distributions overlap substantially. Transaction amount alone is a weak signal — a threshold-based rule would generate too many false positives to be operationally useful.

### Missing data
- Features with >90% null in transaction table: **12 features** dropped entirely
- Features with 0% null: core transaction fields (TransactionAmt, card fields, ProductCD)
- **75.6% of transactions have no identity data**. This means identity features cannot serve as primary signals. The model must work on transaction features alone for the majority of cases.

This finding directly motivated engineering a `has_identity` binary flag as a feature rather than dropping transactions without identity data.

### Time patterns
`TransactionDT` is a time delta in seconds from a reference point, not a real timestamp. Converting to hours reveals a clear fraud pattern:

- **Highest fraud rate: Hour 7 (10.61%)**: nearly 3x the overall average
- **Lowest fraud rate: Hour 13 (2.29%)**
- **Hours 3–11 consistently above average**: a classic pattern where fraud operators work overnight and early morning when transaction monitoring teams are less active

### Email domain analysis
Email domain is a strong fraud signal. Among domains with >500 transactions:

| Domain | Fraud rate |
|---|---|
| mail.com | 17.5% |
| outlook.com | ~10.0% |
| live.com.mx | ~6.0% |
| hotmail.com | ~6.0% |
| gmail.com | ~5.0% |

Anonymous and disposable email providers (mail.com) show fraud rates nearly 5x the overall average, confirming the well-known pattern that fraudsters prefer untraceable email addresses.

### Card type analysis
| Card type | Fraud rate |
|---|---|
| Discover | 7.73% |
| Visa | 3.48% |
| Mastercard | 3.43% |
| American Express | 2.87% |

Discover cards show a 2.7x higher fraud rate than American Express. This is a statistically significant difference that motivates including card type as a model feature.

---

## Feature engineering

Nine features were engineered beyond the raw dataset. Two hypotheses were tested and **rejected** based on data evidence. This was a key part of responsible feature engineering.

### Features retained

| Feature | Description | Fraud signal |
|---|---|---|
| `has_identity` | Binary flag: does this transaction have identity data? | Fraud rate 7.85% with identity vs 2.09% without |
| `is_high_risk_hour` | Binary flag: transaction occurred between hours 3–11 | Fraud rate 5.71% vs 3.20% in low-risk hours |
| `is_suspicious_domain` | Binary flag: purchaser email is mail.com, outlook.com, live.com.mx, or hotmail.com | Fraud rate 5.86% vs 3.27% |
| `TransactionAmt_log` | Log-transformed transaction amount (handles extreme outliers) | Normalizes right-skewed distribution |
| `amt_vs_card_avg` | Transaction amount divided by that card's historical mean amount | Fraud ratio 1.17x vs 0.98x for legitimate |
| `card_day_velocity` | Number of transactions on this card on this day | Included as contextual signal |
| `email_domain_freq` | Frequency encoding of purchaser email domain (rare domains = lower value) | Fraud mean 0.2602 vs 0.2267 for legitimate |
| `is_discover` | Binary flag: card type is Discover | 7.73% fraud rate vs 3.45% for other cards |

### Features tested and rejected

| Feature | Hypothesis | Finding | Decision |
|---|---|---|---|
| `card_hour_velocity` | High transactions per card per hour = fraud signal | Fraud mean 2.59 = Legit mean 2.59 - zero discriminative power | **Dropped** |

The rejection of `card_hour_velocity` is an important finding: fraud transactions in this dataset do not cluster by hourly card usage rate. This is likely because legitimate high-volume commercial cards also transact frequently. The daily velocity feature was retained as a weaker contextual signal.

---

## Preprocessing

### Pipeline
1. **Drop high-null features:** 12 features with >90% missing values dropped
2. **Feature selection:** 52 features selected (engineered + key raw features)
3. **Categorical encoding:** 14 categorical columns (card type, email domains, product codes, M-flags) encoded using LabelEncoder after casting to string to handle mixed types
4. **Null imputation:** Remaining nulls filled with column median as it is robust to outliers and appropriate for tree-based models
5. **Train/test split:** 80/20 stratified split preserving the 3.50% fraud rate in both sets
6. **SMOTE oversampling:** Applied to training set **only**  (never to test set)

### Train/test split
| Set | Rows | Fraud rate |
|---|---|---|
| Training (pre-SMOTE) | 472,432 | 3.50% |
| Training (post-SMOTE) | 501,492 | 9.09% |
| Test | 118,108 | 3.50% |

### Why SMOTE on training only
Applying oversampling to the test set would create data leakage and produce optimistically biased evaluation metrics. The test set must reflect the real-world distribution to give honest performance estimates. SMOTE adds ~29,000 synthetic fraud cases to the training set using k-nearest neighbors interpolation in feature space, giving the model more fraud examples to learn from without distorting evaluation.

### Why PR-AUC over accuracy
With 3.5% fraud rate, a model predicting "not fraud" universally achieves 96.5% accuracy. PR-AUC measures performance specifically on the minority (fraud) class across all possible classification thresholds, making it the correct metric for this problem. A PR-AUC of 1.0 is perfect; a random classifier on this dataset scores approximately 0.035.

---

## Model training

Three models were trained to compare approaches:

### Model 1: Logistic Regression (baseline)
A linear baseline to establish a lower bound on performance. Trained on the SMOTE-balanced training set with `max_iter=1000`.

**Purpose:** Establish whether a simple linear model can capture fraud patterns. Expected to underperform given the non-linear nature of fraud signals.

### Model 2: XGBoost + SMOTE (primary model)
Gradient-boosted trees with the following configuration:

```python
XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    scale_pos_weight=10,    # additional weight on fraud class
    subsample=0.8,          # row subsampling per tree
    colsample_bytree=0.8,   # feature subsampling per tree
    random_state=42,
    eval_metric='aucpr'
)
```

`scale_pos_weight=10` provides an additional class weight signal on top of SMOTE, reinforcing the model's sensitivity to fraud cases. The combination of SMOTE + scale_pos_weight is a deliberate double emphasis: SMOTE adds synthetic fraud examples at the data level, while scale_pos_weight penalizes misclassification of fraud at the loss function level.

---

## Results

| Model | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.1630 | 0.2579 | 0.0595 | 0.0967 |
| XGBoost + SMOTE | **0.6188** | **0.3260** | **0.7430** | **0.4532** |

### Interpretation

**Logistic Regression** achieves a PR-AUC of 0.1630 and recall of only 0.0595 — it misses 94% of fraud cases. This confirms that fraud patterns in this dataset are non-linear and cannot be captured by a linear decision boundary.

**XGBoost** achieves a PR-AUC of 0.6188 — 3.8x better than the baseline. At the default 0.5 threshold, it catches 74.3% of fraud cases (recall) with 32.6% precision, meaning roughly 1 in 3 flagged transactions is actually fraudulent. In a real fraud operations context, this precision-recall tradeoff would be tuned based on the cost ratio of missed fraud vs. false positives.

**On precision:** 32.6% precision may seem low, but in fraud detection this is often acceptable — the cost of a missed fraud (full transaction loss + customer churn + regulatory exposure) typically far exceeds the cost of a false positive (manual review friction). The threshold can be lowered to increase recall at the cost of precision, or raised to improve precision at the cost of missing more fraud.

---

## SHAP explainability

SHAP (SHapley Additive exPlanations) provides both global and local model explanations, making predictions auditable and interpretable.

### Global feature importance
The SHAP summary bar plot shows the mean absolute SHAP value for each feature across 2,000 test transactions — i.e., on average, how much does each feature move the model's fraud probability prediction.

### Beeswarm plot
The beeswarm plot shows the distribution of SHAP values for each feature across all sampled transactions. Each dot is one transaction, colored by feature value (red = high, blue = low). This reveals not just which features matter but how they matter — for example, whether high transaction amounts push predictions toward or away from fraud.

### Individual transaction explanation
For any single transaction, a SHAP force plot shows which features pushed the fraud probability above or below the baseline expectation. Features in red pushed the prediction toward fraud; features in blue pushed it away. This makes the model's reasoning fully transparent for any individual decision — a critical requirement in production fraud systems where decisions must be explainable to customers and regulators.

---

## API & deployment

*(In progress — FastAPI endpoint and Streamlit dashboard)*

The trained XGBoost model will be served via:

- **FastAPI** — `POST /predict` endpoint accepting transaction features and returning fraud probability + risk level + top SHAP contributors
- **Streamlit** — interactive dashboard with transaction scorer, global feature importance, and individual explanation plots
- **HuggingFace Spaces** — live deployment accessible via public URL

---

## Project structure

```
fraud-detection/
├── data/                          # Raw CSVs (gitignored)
│   ├── train_transaction.csv
│   ├── train_identity.csv
│   ├── test_transaction.csv
│   └── test_identity.csv
├── notebooks/
│   └── 01_eda.ipynb               # EDA, feature engineering, preprocessing, modeling
├── models/                        # Saved model artifacts
│   ├── xgb_model.pkl
│   ├── lr_model.pkl
│   └── feature_names.pkl
├── api/
│   └── main.py                    # FastAPI app (in progress)
├── app/
│   └── streamlit_app.py           # Streamlit dashboard (in progress)
├── requirements.txt
└── README.md
```

---

## Reproducing this project

**1. Clone the repo**
```bash
git clone https://github.com/Shireen09/fraud-detection.git
cd fraud-detection
```

**2. Create and activate a virtual environment**
```bash
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Download the dataset**

Accept the competition rules at https://www.kaggle.com/competitions/ieee-fraud-detection/rules, then:
```bash
kaggle competitions download -c ieee-fraud-detection -p data/
cd data && unzip ieee-fraud-detection.zip && cd ..
```

**5. Run the notebook**
```bash
jupyter notebook notebooks/01_eda.ipynb
```

Run all cells in order. Total runtime approximately 5–10 minutes depending on hardware.

---

## Requirements

```
pandas
numpy==1.25.2
scikit-learn==1.3.2
imbalanced-learn==0.11.0
xgboost==1.7.6
shap==0.42.1
matplotlib
seaborn
plotly
jupyter
ipykernel
fastapi
uvicorn
streamlit
```

---

---

## Roadblocks encountered & lessons learned

This section documents the real engineering challenges encountered during this project for transparency and a reference for future projects.

### Dependency hell: the biggest time sink

The most significant roadblock was managing package version conflicts in an existing Anaconda environment. The core conflict was a three-way incompatibility between NumPy, Numba, and SHAP:

- SHAP's older versions depended on Numba for clustering computations
- Numba required NumPy ≤ 1.24
- scikit-learn 1.9.0 and newer pandas versions required NumPy ≥ 1.25
- No single NumPy version satisfied all three simultaneously

This resulted in multiple rounds of reinstalling packages, each fix breaking something else. The root cause was attempting to install project-specific packages into a shared Anaconda base environment already populated with conflicting versions from other projects.

**Lesson learned — always start with a virtual environment.** For every future project, the first step before installing a single package will be:

```bash
python -m venv venv
source venv/bin/activate
pip install only-what-this-project-needs
```

A clean isolated environment with pinned versions eliminates dependency conflicts entirely. The `requirements.txt` in this repo reflects the exact pinned versions that work together — future contributors should use these exact versions rather than installing latest.

### MLflow schema migration error

MLflow was initially included for experiment tracking but caused a persistent schema migration error after switching environments mid-project:

```
MlflowException: Detected out-of-date database schema
```

Deleting `mlruns/` and `.mlflow/` directories did not resolve it because the stale database persisted in a non-obvious location. Rather than spending more time debugging, MLflow was removed from the training pipeline and models were saved directly to disk using pickle. 

**For next time:** MLflow will be set up at the very beginning of a project in a clean environment, before any training runs, to avoid schema versioning issues. Alternatively, Weights & Biases (wandb) will be evaluated as a more robust experiment tracking alternative that doesn't rely on a local database.

### Single monolithic notebook

All code (EDA, feature engineering, preprocessing, and model training) was kept in a single notebook (`01_eda.ipynb`). While this simplified the workflow during exploration, it meant that every kernel restart (of which there were many due to dependency issues) required rerunning all cells from the top, including the computationally expensive SMOTE and XGBoost training steps.

**For next time:** Split work across multiple notebooks from the start, saving intermediate outputs as parquet files between stages:

- `01_eda.ipynb` — exploration and visualization only
- `02_feature_engineering.ipynb` — loads raw data, saves engineered features to `data/df_engineered.parquet`
- `03_modeling.ipynb` — loads engineered features, trains models, saves artifacts
- `04_evaluation.ipynb` — loads saved models, generates all evaluation plots

Each notebook becomes independently runnable, meaning a kernel restart in the modeling notebook doesn't require rerunning EDA. This structure also maps more cleanly to the `src/` module refactor done before deployment.


---

*Built by Shireen Malhotra, Purdue University, BS Data Science*