# Machine Learning Capstone Project — California Housing

A complete, reproducible machine learning pipeline on the **California Housing** dataset: data acquisition, exploratory data analysis, preprocessing, **Linear Regression**, **Logistic Regression** and **K-Means clustering**, with evaluation, visualisations and a written report.

> **Status of external links** — GitHub repository URL: *pending (add after publishing)* · Google Colab URL: *pending (add after uploading)*. See [Colab](#google-colab) and [Publishing](#publishing-to-github) below.

## Table of contents
1. [Project overview](#project-overview) · 2. [Problem statement](#problem-statement) · 3. [Dataset](#dataset) · 4. [Project structure](#project-structure) · 5. [Technologies](#technologies-used) · 6. [Installation and setup](#installation-and-environment-setup) · 7. [How to run](#how-to-run-the-notebooks) · 8. [The three models](#the-three-models) · 9. [Results](#main-evaluation-results) · 10. [Visualisations](#important-visualizations) · 11. [Colab](#google-colab) · 12. [Report](#project-report) · 13. [Publishing](#publishing-to-github) · 14. [Limitations](#limitations-and-honest-notes) · 15. [Author](#author)

## Project overview
The project follows the *Machine Learning Capstone Project Manual* and covers three learning paradigms on one dataset:

| Task | Model | Goal |
|---|---|---|
| A — Regression | Linear Regression | Predict the continuous `median_house_value` |
| B — Classification | Logistic Regression | Predict the binary `high_value` (1 = value ≥ training median) |
| C — Clustering | K-Means | Discover groups of similar districts **without** any target label |

## Problem statement
Given the characteristics of a California census district (income, housing stock, population and location), how well can we (A) predict its median house value, (B) tell whether it is a high-value or low-value district, and (C) find natural groups of similar districts?

## Dataset
* **Name:** California Housing Prices (1990 U.S. Census); each row is a census *block group*.
* **Size:** 20,640 rows × 10 columns — 8 numeric features, 1 categorical feature (`ocean_proximity`) and the target `median_house_value`.
* **Data quality:** 207 missing values (only `total_bedrooms`), 0 duplicates; the target is capped at 500,001 USD.
* **Source:** the Kaggle page [California Housing Prices](https://www.kaggle.com/datasets/camnugent/california-housing-prices) describes this file as the version from A. Géron's book (derived from the StatLib / Luís Torgo data). The file used here was downloaded from Géron's public repository — <https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv> — because Kaggle was not reachable when the project was built. It has the same shape and column names as the Kaggle version, but a byte-for-byte match with the Kaggle download was not verified.
* The raw file is stored unchanged in `data/raw/housing.csv`; the notebooks re-download it automatically if it is missing.

## Project structure
```
ML-Capstone-Project/
├── data/
│   ├── raw/                      # original housing.csv (unchanged)
│   └── processed/                # housing_cleaned.csv, train.csv, test.csv, X_*_processed.csv, y_*.csv
├── notebooks/
│   ├── 01_data_exploration_and_preprocessing.ipynb
│   ├── 02_regression_and_classification.ipynb
│   ├── 03_kmeans_clustering.ipynb
│   └── ML_Capstone_Colab.ipynb   # the three notebooks combined in one file (single Colab link)
├── results/
│   ├── figures/                  # 19 high-resolution PNG figures
│   └── metrics/                  # JSON/CSV metric files (regression, classification, clustering, summary)
├── tools/
│   ├── make_report.py            # regenerates project_report.pdf from the saved results
│   └── requirements-report.txt
├── README.md
├── requirements.txt
├── .gitignore
└── project_report.pdf
```

## Technologies used
Python 3 · pandas · NumPy · scikit-learn (Pipelines, ColumnTransformer, LinearRegression, LogisticRegression, KMeans) · Matplotlib · seaborn · SciPy · Jupyter · ReportLab (report generation only).

## Installation and environment setup
```bash
git clone https://github.com/<your-username>/ML-Capstone-Project.git
cd ML-Capstone-Project

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## How to run the notebooks
**Locally:**
```bash
jupyter notebook notebooks/
```
Run the notebooks **in order** (`01` → `02` → `03`) with *Kernel → Restart & Run All*. Notebook 01 creates the files in `data/processed/` that notebook 02 uses; notebooks 02 and 03 can also run on their own because they rebuild the identical split from the raw data if needed. To run everything non-interactively:
```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 01_data_exploration_and_preprocessing.ipynb 02_regression_and_classification.ipynb 03_kmeans_clustering.ipynb
```
**Reproducibility:** every random operation uses `random_state=42`; re-running produces identical metrics. A run from an empty folder (fresh Colab-style session) was tested and reproduced the same results.

## The three models
* **Linear Regression** — fits a weighted sum of the features that minimises squared error; evaluated with MSE, RMSE and R².
* **Logistic Regression** — models the probability of the high-value class; evaluated with accuracy, confusion matrix, precision, recall and F1. The class label is `1` if `median_house_value` ≥ the **training-set median (179,850 USD)**; the threshold is learned from training data only and applied to the test data (no leakage), and neither value column is used as an input.
* **K-Means** — groups districts using eight scaled numeric features (no target information); K chosen with the Elbow Method (supported by the Silhouette Score) and evaluated with the Silhouette Score.

All supervised models use a scikit-learn `Pipeline` with a `ColumnTransformer` (median imputation + `StandardScaler` for numeric features, most-frequent imputation + One-Hot Encoding for `ocean_proximity`), fitted on the 80 % training split only (16,512 train / 4,128 test rows).

## Main evaluation results
All values come from the executed notebooks (`results/metrics/`).

| Task | Metric | Value |
|---|---|---|
| Regression | MSE | 4,778,547,424 USD² |
| Regression | RMSE | 69,127 USD |
| Regression | R² | 0.6353 |
| Classification | Accuracy | 0.8401 |
| Classification | Precision | 0.8407 |
| Classification | Recall | 0.8366 |
| Classification | F1-score | 0.8386 |
| Clustering | Selected K | 3 |
| Clustering | Inertia | 89,564.74 |
| Clustering | Silhouette Score | 0.3189 |

Confusion matrix (positive class = high-value): TN = 1,753, FP = 325, FN = 335, TP = 1,715.

**Reading the results (see the report for the full discussion):**
* *Regression:* R² ≈ 0.64 and RMSE ≈ 69 k USD — a moderate fit, better than the mean-only baseline (RMSE 114,486 USD) but not accurate enough for precise valuation; training R² (0.658) is close to test R², so there is no overfitting.
* *Classification:* accuracy 84.0% versus 50.3% for the majority-class baseline, with balanced precision and recall.
* *Clustering:* the Silhouette Score of 0.319 indicates weak-to-moderate structure; K = 3 is the elbow point, although K = 2 has a higher silhouette (0.428 on a 5,000-point sample). The clusters mainly reflect geography (north vs. south) and district size.
* The three groups of metrics measure different things and must not be compared with each other.

## Important visualizations
| | |
|---|---|
| ![Target distribution](results/figures/eda_01_target_distribution.png) | ![Correlation heatmap](results/figures/eda_04_correlation_heatmap.png) |
| ![Actual vs predicted](results/figures/reg_01_actual_vs_predicted.png) | ![Residual plot](results/figures/reg_03_residual_plot.png) |
| ![Confusion matrix](results/figures/clf_01_confusion_matrix.png) | ![Elbow and silhouette](results/figures/cluster_01_elbow_and_silhouette.png) |

All 19 figures are in [`results/figures/`](results/figures/).

## Google Colab
**Colab notebook link: _PENDING — not created yet_.** Replace this line with the real shareable URL once it exists.

How to get a link the grading team can open:
1. Go to <https://drive.google.com>, upload `notebooks/ML_Capstone_Colab.ipynb` (the three notebooks combined in one file).
2. Right-click the file → *Open with* → *Google Colaboratory*.
3. In Colab choose *Runtime → Run all* (the dataset is downloaded automatically; nothing else has to be uploaded).
4. Click **Share** → *General access* → **Anyone with the link** → role **Viewer** (or Commenter) → *Copy link*.
5. Paste the link here and into `COLAB_URL` in `tools/make_report.py`, then run `pip install -r tools/requirements-report.txt` and `python tools/make_report.py` to rebuild the PDF. **The submitted `project_report.pdf` must contain this link.**

*Alternative after the repository is public:* open `https://colab.research.google.com/github/<your-username>/ML-Capstone-Project/blob/main/notebooks/ML_Capstone_Colab.ipynb` (replace `<your-username>`).

## Project report
The written report is [`project_report.pdf`](project_report.pdf). It follows the required structure (Introduction; Data Preprocessing and EDA; Modeling and Results; Conclusion; References and Project Links). The GitHub and Colab link slots in Section V are marked **PENDING** until the real URLs are inserted (see above). Fill in your full name and academic year in the `CONFIG` block of `tools/make_report.py` before the final rebuild.

## Publishing to GitHub
The repository has been prepared locally but **not** pushed. To publish it (create an empty **public** repository named `ML-Capstone-Project` on GitHub first, without a README):
```bash
cd ML-Capstone-Project
git init
git add .
git commit -m "ML Capstone Project: California Housing"
git branch -M main
git remote add origin https://github.com/<your-username>/ML-Capstone-Project.git
git push -u origin main
```

## Limitations and honest notes
* The target is capped at 500,001 USD, which Linear Regression cannot model; there are also capped values in `housing_median_age` and `median_income`.
* Outliers were analysed and deliberately kept; Linear Regression is sensitive to them.
* Linear models cannot capture the strongly non-linear effect of location; Gradient Boosting, spatial features, log-transforms and PCA are natural next steps.
* One model was trained per task, so no claim of a "best model" among alternatives is made.
* Clustering structure is weak and K is a judgement call; cluster descriptions are descriptive, not causal.
* The data date from 1990 and do not reflect current prices.

## Author
Eyad — Badr University in Assiut (BUA), School of Artificial Intelligence & Data Management. Course: Machine Learning. *(Add full name and academic year as required by your university.)*
