# Machine Learning Notebooks + Triage AI

A collection of hands-on machine learning work in Python. It has two parts:

1. **Triage AI** (`Creativa_Project_final.ipynb`): an end-to-end project that classifies emergency-department patients into **critical / moderate / normal** and is tuned to miss as few critical patients as possible.
2. **Course notebooks** (`S5`, `S7`, `S8`, `k-means`): practice notebooks covering the core scikit-learn algorithms (KNN, SVM, bagging, boosting, K-Means, DBSCAN).

## Table of Contents

- [Triage AI Project](#triage-ai-project)
  - [The Problem](#the-problem)
  - [How It Works](#how-it-works)
  - [Models and Results](#models-and-results)
  - [Critical-Recall Threshold Tuning](#critical-recall-threshold-tuning)
  - [Deployment Bundle](#deployment-bundle)
  - [Limitations](#limitations)
- [Course Notebooks](#course-notebooks)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Tech Stack](#tech-stack)
- [License](#license)

---

## Triage AI Project

### The Problem

In an emergency department, nurses assign each arriving patient an urgency level (ESI, the Emergency Severity Index, from 1 to 5). This project trains a model to predict that level from the information available at arrival (vital signs, age, complaint text, medical history) and to flag the most urgent patients so a doctor can see them first.

The ESI scale is grouped into three classes:

| ESI level | Class | Share of data |
|---|---|---|
| 1-2 | **critical** | 16.25% (9,442 visits) |
| 3 | **moderate** | 50.87% (29,562 visits) |
| 4-5 | **normal** | 32.88% (19,106 visits) |

**The key design decision:** missing a critical patient is far worse than over-flagging a normal one. So the main metric is **recall on the critical class**, together with **macro F1** (which treats the three classes equally and suits the class imbalance). Accuracy alone is not used to judge models.

**Dataset:** NHAMCS 2018-22 (US CDC National Hospital Ambulatory Medical Care Survey, emergency-department visits), prepared as `nhamcs_triage_ready.csv`: 58,124 rows and 43 columns before cleaning.

### How It Works

The notebook runs in four stages.

**1. Data loading and cleaning**
- Removes duplicate rows (58,124 down to 58,110).
- Converts placeholder values (`Blank`, `Unknown`, `998`, `-9`, `-8`) to missing values.
- Removes physiologically impossible vital signs (for example heart rate under 20, SpO2 under 50, temperature under 85 F) by setting them to missing.
- Fills missing numeric values with the median and missing text/categorical values with `Unknown`.
- Builds the 3-class target from the ESI level, then drops `target_triage_acuity`, `severity`, `year`, and `injury_cause_text`. The first two are the target itself, so keeping them would be **data leakage**.

**2. EDA and feature engineering**
- Looks at the class distribution, vital signs per class (box plots and histograms), a correlation heatmap, categorical columns against severity, and how often each chronic condition is associated with a critical case (stroke, end-stage renal disease, heart failure and coronary artery disease are the highest at roughly 32-34%, against 16% overall).
- Adds clinically meaningful features:
  - `shock_index` (heart rate / systolic BP), `pulse_pressure`, and `map` (mean arterial pressure)
  - flags: `hypoxia` (SpO2 < 92), `hypotension` (systolic BP < 90), `fever` (temp >= 100.4 F)
  - `arrival_hour`, `is_night`, `is_pediatric`, `is_elderly`
  - `n_comorbidities` (count of chronic conditions) and a merged `hist_diabetes_any`
  - `*_missing` indicators, so the model can learn from a measurement not being recorded

**3. Preprocessing and modeling**
- Stratified 80/20 train/test split (46,488 train rows, 11,622 test rows) so each split keeps the same class proportions.
- One `ColumnTransformer` handles everything, and it is fitted on the training set only to avoid leakage:
  - numeric columns: median imputation and `StandardScaler`
  - categorical columns: `OneHotEncoder`
  - binary and history flags: most-frequent imputation
  - `chief_complaint_text`: `CountVectorizer` keeping the 50 most common words and word pairs
- The result is 111 numeric features. Mutual information is used to see which features carry signal and which are candidates to drop.
- Class imbalance is handled with `class_weight="balanced"`, or `sample_weight` for models that lack that option (XGBoost, Voting, Bagging, Naive Bayes).
- A shared `evaluate()` function trains each model, prints the classification report and confusion matrix, and stores accuracy, macro F1, critical recall, and training time in one results table.

**4. Threshold tuning and saving the model** (see below).

### Models and Results

Fourteen configurations are compared on the same held-out test set, using the default decision rule:

| Model | Accuracy | Macro F1 | Critical recall |
|---|---|---|---|
| **XGBoost** | 0.588 | **0.570** | 0.546 |
| Voting (LR + RF + XGB) | 0.570 | 0.555 | 0.585 |
| LinearSVC | 0.580 | 0.549 | 0.435 |
| Random Forest | 0.562 | 0.548 | 0.584 |
| SGD (log loss) | 0.571 | 0.546 | 0.471 |
| Bagging (Decision Tree) | 0.559 | 0.544 | 0.568 |
| SVM rbf (5k sample) | 0.552 | 0.533 | 0.519 |
| Logistic Regression | 0.546 | 0.532 | **0.609** |
| Naive Bayes (complaint text only) | 0.542 | 0.529 | 0.603 |
| SVM poly (5k sample) | 0.543 | 0.511 | 0.384 |
| Decision Tree (entropy) | 0.518 | 0.503 | 0.545 |
| Decision Tree (gini) | 0.517 | 0.501 | 0.536 |
| KNN (k=15, 10k sample) | 0.553 | 0.446 | 0.094 |
| Dummy baseline (stratified) | 0.397 | 0.336 | 0.158 |

Takeaways:
- XGBoost has the best macro F1; Logistic Regression has the best raw critical recall.
- Every real model beats the dummy baseline, so the features carry real signal.
- KNN barely detects critical cases (recall 0.094), so it is a poor fit here.
- Triage from this data is a hard problem: the best models reach about 59% accuracy on three classes.

**Unsupervised analysis (supporting role, not for classification):**
- **PCA:** 20 components keep 86.4% of the variance; a 2D plot shows the classes overlap heavily.
- **K-Means (k=3)** ignoring the target gives an adjusted Rand index of only 0.018, so unsupervised clusters do not match severity.
- **DBSCAN** on scaled vital signs flags 6.0% of patients as outliers, and **38.2% of those outliers are critical** against 15.2% of the rest. Unusual vital signs are a useful warning sign.

### Critical-Recall Threshold Tuning

A model normally picks the class with the highest probability. For triage this is too cautious about critical patients, so the notebook instead:

1. Takes each model's predicted probability of the **critical** class.
2. Uses the precision-recall curve to find the threshold that reaches **at least 90% critical recall**, choosing the one with the best precision among those that qualify.
3. Predicts `critical` whenever the probability is at or above that threshold; otherwise it picks the more likely of `moderate` and `normal`.

Results with the 90% recall target:

| Model | Threshold | Critical precision | Critical recall | Macro F1 | Critical ROC-AUC |
|---|---|---|---|---|---|
| **Voting (LR+RF+XGB)** | 0.161 | 0.235 | 0.900 | **0.388** | **0.786** |
| XGBoost | 0.120 | 0.230 | 0.900 | 0.388 | 0.785 |
| Random Forest | 0.163 | 0.226 | 0.900 | 0.370 | 0.783 |
| Bagging (Decision Tree) | 0.134 | 0.216 | 0.900 | 0.348 | 0.771 |
| Logistic Regression | 0.154 | 0.208 | 0.900 | 0.332 | 0.760 |
| SGD (log loss) | 0.114 | 0.202 | 0.901 | 0.327 | 0.751 |
| Decision Tree (gini) | 0.117 | 0.194 | 0.901 | 0.304 | 0.731 |
| Decision Tree (entropy) | 0.105 | 0.181 | 0.929 | 0.241 | 0.734 |

The trade-off is explicit: the Voting model catches **90% of critical patients** (up from 58.5%), but only about **23.5% of the patients it flags as critical are truly critical**. That means many false alarms, and overall accuracy falls to 39%. Whether this is acceptable is a clinical decision; the recall target can be changed with `RECALL_TARGET` in the notebook.

### Deployment Bundle

The notebook saves two files:

- `triage_pipeline_only.joblib`: the best model by macro F1 (XGBoost) together with the preprocessor, in one `Pipeline` that accepts raw rows.
- `triage_model.joblib`: the deployment bundle for a GUI or prediction script, a dictionary containing:
  - `pipeline`: preprocessor and the threshold-tuned model (Voting classifier)
  - `threshold`: the critical-probability cut-off (0.1612)
  - `class_names`, `feature_columns`, `medians` (training medians for vital signs, used to fill missing values at prediction time), `model_name`, `critical_class`, and `recall_target`

**Using the bundle:**

```python
import joblib
bundle = joblib.load("triage_model.joblib")

# `row` is a DataFrame with bundle["feature_columns"], after the same
# feature engineering used in the notebook.
proba = bundle["pipeline"].predict_proba(row)
critical_col = list(bundle["pipeline"].classes_).index(bundle["critical_class"])
is_critical = proba[:, critical_col] >= bundle["threshold"]
```

In the intended app, a GUI takes a patient's details, computes the same engineered features, applies the bundle, and lists the critical patients first.

### Limitations

- **The threshold was chosen on the test set**, so the Part 4 numbers are exploratory and slightly optimistic. A proper evaluation picks the threshold on a separate validation set and uses the test set once at the end. The notebook itself notes this.
- **Precision for the critical class is low** (about 23%) at 90% recall, as explained above.
- The data comes from US hospitals, so the model may not transfer to other populations or triage practices.
- This is a student/educational project. It is **not a medical device** and must not be used for real clinical decisions.

---

## Course Notebooks

Practice notebooks covering classification, ensemble methods, and clustering with scikit-learn.

| Notebook | Type | Algorithms | Dataset |
|---|---|---|---|
| `S5_Machine_Learning.ipynb` | Supervised: classification | KNN (with GridSearchCV), SVM (linear kernel) | Synthetic (`make_classification`), Wine |
| `S7_Machine_Learning.ipynb` | Supervised: ensembles | Bagging (Decision Tree, KNN), AdaBoost, Gradient Boosting, XGBoost | Iris, synthetic, Breast Cancer |
| `S8_Machine_Learning.ipynb` | Unsupervised: clustering | K-Means, DBSCAN, outlier detection | Synthetic (`make_blobs`) |
| `k-means.ipynb` | Unsupervised: application | K-Means (elbow method), DBSCAN | Mall Customers |

**Highlights**
- **KNN:** best `k = 3` found via 5-fold grid search, about 96% test accuracy.
- **SVM:** linear kernel with decision boundary visualization on a binary Wine subset.
- **Bagging:** Decision Tree ensemble on Iris, KNN ensemble with accuracy against number of estimators.
- **Boosting:** AdaBoost, Gradient Boosting, and XGBoost compared on Breast Cancer (about 95-96% accuracy) with confusion matrices.
- **Clustering:** K-Means (k=3 on blobs, k=5 on Mall Customers) and DBSCAN with noise and outlier detection.

## Project Structure

```
.
├── Creativa_Project_final.ipynb   # Triage AI project
├── nhamcs_triage_ready.csv        # NHAMCS data used by the project (add it yourself)
├── triage_model.joblib            # created by the notebook (deployment bundle)
├── triage_pipeline_only.joblib    # created by the notebook (XGBoost pipeline)
├── S5_Machine_Learning.ipynb
├── S7_Machine_Learning.ipynb
├── S8_Machine_Learning.ipynb
├── k-means.ipynb
├── Mall_Customers.csv             # download from Kaggle (needed by k-means.ipynb)
└── README.md
```

## Getting Started

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
pip install numpy pandas scikit-learn xgboost matplotlib seaborn joblib jupyter
jupyter notebook
```

- **Triage AI:** place `nhamcs_triage_ready.csv` in the project folder and change the path in the first data-loading cell (it currently points to a local Windows path, `c:/Users/Mass/Desktop/nhamcs_triage_ready.csv`) to `nhamcs_triage_ready.csv`. Then run the cells from top to bottom. Training all models takes a few minutes; the slowest are Bagging (about 33 s) and the Voting classifier (about 23 s).
- **Course notebooks:** run top to bottom. `k-means.ipynb` expects `Mall_Customers.csv` in the same folder; the other notebooks use built-in or generated data.

## Tech Stack

Python, NumPy, pandas, scikit-learn, XGBoost, Matplotlib, Seaborn, joblib

## License

MIT
