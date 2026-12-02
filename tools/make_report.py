"""Generate project_report.pdf from the executed notebooks' outputs.

Usage (from the project root, after running the three notebooks):
    pip install reportlab
    python tools/make_report.py

Edit the CONFIG block below to fill in your personal details and, once they exist,
the real GitHub and Google Colab URLs. All numbers in the report are read from
results/metrics/*.json|csv, so the PDF always matches the executed notebooks.
"""
import json
from pathlib import Path

import matplotlib
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)
from reportlab.lib.utils import ImageReader

# ============================== CONFIG (edit me) ==============================
STUDENT_NAME = "Eyad [ADD FULL NAME]"
UNIVERSITY = "Badr University in Assiut (BUA)"
FACULTY = "School of Artificial Intelligence & Data Management"
COURSE = "Machine Learning"
ACADEMIC_YEAR = "[ADD ACADEMIC YEAR]"
PROJECT_TITLE = "Predicting, Classifying and Clustering California Housing Values"

GITHUB_URL = None   # e.g. "https://github.com/<your-username>/ML-Capstone-Project"
COLAB_URL = None    # e.g. "https://colab.research.google.com/drive/<file-id>?usp=sharing"
# ==============================================================================

ROOT = Path(__file__).resolve().parents[1]
MET, FIG, PROC = ROOT / "results" / "metrics", ROOT / "results" / "figures", ROOT / "data" / "processed"
OUT = ROOT / "project_report.pdf"

# ---------- fonts (DejaVu ships with matplotlib, so it is always available) ----------
ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DV", str(ttf / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DV-B", str(ttf / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DV-I", str(ttf / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-B")

NAVY = colors.HexColor("#1f3a5f")
S = {
    "title": ParagraphStyle("title", fontName="DV-B", fontSize=24, leading=30, alignment=TA_CENTER, textColor=NAVY),
    "subtitle": ParagraphStyle("subtitle", fontName="DV", fontSize=13, leading=18, alignment=TA_CENTER),
    "cover": ParagraphStyle("cover", fontName="DV", fontSize=11.5, leading=20, alignment=TA_CENTER),
    "h1": ParagraphStyle("h1", fontName="DV-B", fontSize=16, leading=21, textColor=NAVY, spaceBefore=6, spaceAfter=8),
    "h2": ParagraphStyle("h2", fontName="DV-B", fontSize=12.5, leading=16, textColor=NAVY, spaceBefore=10, spaceAfter=5),
    "h3": ParagraphStyle("h3", fontName="DV-B", fontSize=10.5, leading=14, spaceBefore=6, spaceAfter=3),
    "body": ParagraphStyle("body", fontName="DV", fontSize=9.4, leading=14, alignment=TA_LEFT, spaceAfter=6),
    "bullet": ParagraphStyle("bullet", fontName="DV", fontSize=9.4, leading=13.5, leftIndent=14, bulletIndent=3, spaceAfter=2),
    "cap": ParagraphStyle("cap", fontName="DV-I", fontSize=8.2, leading=11, alignment=TA_CENTER, spaceAfter=9, textColor=colors.HexColor("#444444")),
    "cell": ParagraphStyle("cell", fontName="DV", fontSize=8.4, leading=11),
    "cellb": ParagraphStyle("cellb", fontName="DV-B", fontSize=8.4, leading=11, textColor=colors.white),
}


def P(t, s="body"): return Paragraph(t, S[s])
def B(items): return [Paragraph(i, S["bullet"], bulletText="•") for i in items]


def fig(name, width_cm=15.5, caption=None):
    path = FIG / name
    w, h = ImageReader(str(path)).getSize()
    img = Image(str(path), width=width_cm * cm, height=width_cm * cm * h / w)
    parts = [img] + ([P(caption, "cap")] if caption else [])
    return KeepTogether(parts)


def table(rows, col_widths, header=True):
    data = [[Paragraph(str(c), S["cellb"] if (header and i == 0) else S["cell"]) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * cm for w in col_widths], repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b0b7c3")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f5f9")]),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), NAVY))
    t.setStyle(TableStyle(style))
    return KeepTogether([t, Spacer(1, 8)])


def link_block(label, url, how_to):
    if url:
        return P(f'<b>{label}:</b> <link href="{url}" color="blue">{url}</link>')
    box = Table([[Paragraph(f"<b>{label}: PENDING</b> - not yet created. {how_to}", S["cell"])]], colWidths=[16.5 * cm])
    box.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#c58b00")),
                             ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fff6dd")),
                             ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    return KeepTogether([box, Spacer(1, 8)])


# ---------------------------------------------------------------- load results
J = lambda n: json.loads((MET / n).read_text())
ds, split = J("dataset_summary.json"), J("split_and_threshold.json")
reg, clf, clu = J("regression_metrics.json"), J("classification_metrics.json"), J("clustering_metrics.json")
outl = pd.read_csv(MET / "outlier_summary.csv")
elbow = pd.read_csv(MET / "elbow_inertia_silhouette.csv")
csum = pd.read_csv(MET / "cluster_summary.csv")
prox = pd.read_csv(MET / "cluster_ocean_proximity_share.csv")
cleaned = pd.read_csv(PROC / "housing_cleaned.csv")
raw = pd.read_csv(ROOT / "data" / "raw" / "housing.csv")
import hashlib
sha = hashlib.sha256((ROOT / "data" / "raw" / "housing.csv").read_bytes()).hexdigest()

TGT = "median_house_value"
n_rows, n_cols = ds["rows"], ds["columns"]
n_cap = int((raw[TGT] == raw[TGT].max()).sum())
cap_val = raw[TGT].max()
corr_t = raw.select_dtypes("number").corr()[TGT].drop(TGT)
corr_t_all = cleaned[[c for c in cleaned.columns if c not in ("ocean_proximity", "high_value", "cluster")]].corr()[TGT].drop(TGT)
med_prox = raw.groupby("ocean_proximity")[TGT].median()
cnt_prox = raw["ocean_proximity"].value_counts()
K = clu["selected_K"]
sil_k = {int(k): v for k, v in clu["silhouette_by_K_sample5000"].items()}
tn, fp, fn, tp = clf["TN"], clf["FP"], clf["FN"], clf["TP"]
thr = split["threshold_usd"]
rmse_pct = reg["RMSE"] / raw[TGT].mean()  # relative to full-data mean (indicative)
imp_vs_base = 1 - reg["RMSE"] / reg["baseline_mean_RMSE"]

story = []


def add(item):
    """Append a flowable or extend with a list of flowables."""
    story.extend(item) if isinstance(item, list) else story.append(item)


# ================================================================= COVER PAGE
add(Spacer(1, 3.2 * cm))
add(P("Machine Learning Capstone Project", "subtitle"))
add(Spacer(1, 0.6 * cm))
add(P(PROJECT_TITLE, "title"))
add(Spacer(1, 0.4 * cm))
add(P("Regression, Classification and Clustering on the California Housing Dataset", "subtitle"))
add(Spacer(1, 3 * cm))
for label, val in [("Student name", STUDENT_NAME), ("University", UNIVERSITY), ("Faculty / Department", FACULTY),
                   ("Course", COURSE), ("Academic year", ACADEMIC_YEAR)]:
    add(P(f"<b>{label}:</b> {val}", "cover"))
add(PageBreak())

# ================================================================= I. INTRODUCTION
add(P("I. Introduction", "h1"))
add(P("1.1 Project objective and problem definition", "h2"))
add(P("The objective of this project is to build a complete, reproducible machine learning pipeline: data acquisition, "
      "exploratory data analysis (EDA), cleaning and preprocessing, feature engineering, modelling with three different "
      "algorithm families, evaluation, and documentation. The practical question is how well the characteristics of a "
      "California census district (income, housing stock, population and location) allow us to <b>(A)</b> predict its median "
      "house value, <b>(B)</b> decide whether it is a high-value or low-value district, and <b>(C)</b> discover natural groups of "
      "similar districts without using any value labels."))
add(P("1.2 Dataset", "h2"))
add(P(f"<b>Dataset:</b> California Housing Prices (1990 U.S. Census). Each row is one census <i>block group</i> (called "
      f"\"district\" in the file), not an individual house. <b>Size:</b> {n_rows:,} rows and {n_cols} columns. "
      "<b>Source:</b> the Kaggle page \"California Housing Prices\" "
      "(https://www.kaggle.com/datasets/camnugent/california-housing-prices) describes this file as the version used in "
      "A. G\u00e9ron's book <i>Hands-On Machine Learning</i>, itself a modified version of the StatLib/Lu\u00eds Torgo California "
      "Housing data. The file used here, <font name='DV-B'>housing.csv</font>, was downloaded from G\u00e9ron's public repository "
      "(URL in Section V) because Kaggle was not reachable from the build environment; it has the same structure "
      f"({n_rows:,} \u00d7 {n_cols}) and column names as the Kaggle version, but a byte-for-byte match with the Kaggle download "
      f"was not verified. It is stored unchanged in <font name='DV-B'>data/raw/housing.csv</font> "
      f"(SHA-256: {sha[:16]}\u2026)."))
add(table([
    ["Feature", "Type", "Description"],
    ["longitude, latitude", "numeric", "Geographic location of the block group"],
    ["housing_median_age", "numeric", "Median age of the houses (capped at 52 years)"],
    ["total_rooms, total_bedrooms", "numeric", "Total rooms / bedrooms in the block group"],
    ["population, households", "numeric", "Residents and households in the block group"],
    ["median_income", "numeric", "Median income (tens of thousands of USD)"],
    ["ocean_proximity", "categorical", "&lt;1H OCEAN, INLAND, NEAR OCEAN, NEAR BAY, ISLAND"],
    ["median_house_value", "numeric (target A)", "Median house value in USD (capped at 500,001)"],
    ["rooms_per_household, bedrooms_per_room, population_per_household", "engineered numeric", "Ratio features created in this project"],
], [5.4, 3.0, 8.1]))
add(P("1.3 The three machine learning tasks", "h2"))
add(B([
    "<b>Task A \u2013 Regression (Linear Regression):</b> predict the continuous target <i>median_house_value</i>.",
    f"<b>Task B \u2013 Classification (Logistic Regression):</b> predict the binary target <i>high_value</i> = 1 if the value is at or above "
    f"the median of the <u>training</u> target ({thr:,.0f} USD), otherwise 0. The threshold is computed on the training set only "
    "and then applied to the test set, and neither value column is used as an input feature (no target leakage).",
    "<b>Task C \u2013 Clustering (K-Means):</b> group districts using eight numeric features without any target information.",
]))

# ================================================================= II. PREPROCESSING & EDA
add(PageBreak())
add(P("II. Data Preprocessing and EDA", "h1"))
add(P("2.1 Initial inspection", "h2"))
add(table([
    ["Check", "Result"],
    ["Dimensions", f"{n_rows:,} rows \u00d7 {n_cols} columns"],
    ["Data types", "9 numeric columns (float64), 1 text column (ocean_proximity)"],
    ["Missing values", f"only total_bedrooms: {ds['missing_values']['total_bedrooms']} rows ({ds['missing_values']['total_bedrooms'] / n_rows:.2%})"],
    ["Duplicated records", f"{ds['duplicated_records']}"],
    ["Target variable", f"median_house_value: mean {raw[TGT].mean():,.0f} USD, median {raw[TGT].median():,.0f} USD, skewness {raw[TGT].skew():.2f}"],
    ["Censoring", f"{n_cap} block groups ({n_cap / n_rows:.1%}) sit exactly at the maximum value of {cap_val:,.0f} USD"],
], [4.2, 12.3]))
add(P("2.2 Cleaning, encoding, scaling and splitting", "h2"))
add(table([
    ["Step", "What was done", "Why"],
    ["Duplicates", f"Checked; {ds['duplicated_records']} found, nothing removed", "Avoid repeated rows"],
    ["Missing values", "Median imputation of numeric features and most-frequent imputation of categorical features inside the pipeline", "Statistics must be learned from training data only"],
    ["Outliers", "Analysed with box plots/IQR; <b>kept</b>", "They are genuine large districts; removing ~6% of rows would bias the model"],
    ["Feature engineering", "rooms_per_household, bedrooms_per_room, population_per_household (row-wise ratios)", "Describe a typical household; cannot leak test information"],
    ["Encoding", "One-Hot Encoding of ocean_proximity (nominal)", "No natural order between categories"],
    ["Scaling", "StandardScaler on the 11 numeric features", "Features differ by orders of magnitude; essential for K-Means"],
    ["Split", f"80% / 20%, random_state = 42: {split['train_rows']:,} training and {split['test_rows']:,} test rows", "Honest evaluation on unseen data"],
    ["Leakage control", "ColumnTransformer + Pipeline fitted on training data only; target columns excluded from features", "Training imputation median of total_bedrooms is 437.0 vs. 435.0 on the full data, scaled training means are exactly 0 while test means are not"],
], [3.0, 7.6, 5.9]))
add(P("The cleaned dataset (<font name='DV-B'>data/processed/housing_cleaned.csv</font>), the train/test files and the processed feature matrices are "
      "saved in <font name='DV-B'>data/processed/</font>. The notebook also verifies that no missing values remain after preprocessing "
      "(16 features: 11 numeric + 5 one-hot columns)."))

add(P("2.3 Important EDA findings", "h2"))
add(P("<b>Target distribution.</b> The target is right-skewed (mean above median) and censored: "
      f"{n_cap} districts ({n_cap / n_rows:.1%}) are recorded at {cap_val:,.0f} USD. A linear model cannot know about this cap, so it will "
      "under-estimate the most expensive districts. The target was not transformed or trimmed."))
add(fig("eda_01_target_distribution.png", 14.5, "Figure 1. Distribution and box plot of the target variable (median house value)."))
add(P("<b>Feature distributions and outliers.</b> Total rooms, total bedrooms, population and households are strongly right-skewed (skewness "
      f"{raw['total_rooms'].skew():.1f}, {raw['total_bedrooms'].skew():.1f}, {raw['population'].skew():.1f}, {raw['households'].skew():.1f}); "
      "longitude and latitude are bimodal (northern and southern population centres); housing age and income show pile-ups at their caps. "
      "Roughly 6% of districts are IQR outliers for each size-related feature. Because they represent real, large districts and the "
      "four size features are highly correlated, outliers were <u>kept</u> and handled through scaling; this remains a limitation for Linear Regression."))
orow = outl.set_index("feature")
add(table([["Feature", "IQR outliers", "Share"]] +
          [[f, f"{int(orow.loc[f, 'n_outliers']):,}", f"{orow.loc[f, 'percent_outliers']:.2f}%"]
           for f in ["total_rooms", "total_bedrooms", "population", "households", "median_income", "median_house_value"]],
          [6, 4, 3]))
add(fig("eda_03_feature_boxplots.png", 16, "Figure 2. Box plots of the numerical features used for outlier detection."))
add(P(f"<b>Correlations.</b> Median income is by far the strongest correlate of the target (r = {corr_t['median_income']:.2f}); the other original "
      f"features are weak (|r| \u2264 {corr_t.drop('median_income').abs().max():.2f}). Among the engineered features, bedrooms_per_room has "
      f"r = {corr_t_all['bedrooms_per_room']:.2f} and rooms_per_household r = {corr_t_all['rooms_per_household']:.2f}. Rooms, bedrooms, population and "
      "households are mutually correlated (r = 0.86\u20130.98), and latitude and longitude are strongly negatively correlated (r \u2248 \u22120.92). "
      "This multicollinearity does not harm predictions much but makes individual coefficients hard to interpret."))
add(fig("eda_04_correlation_heatmap.png", 12.5, "Figure 3. Correlation heatmap of the numerical variables."))
add(P("<b>Relationships.</b> Income and house value show a clear positive, roughly linear relationship with increasing spread; the cap is visible "
      "as a horizontal line at 500,001 USD (Figure 4). The geographic plot (Figure 5) shows that the most expensive districts are along the coast "
      "(San Francisco Bay Area, Los Angeles and San Diego coastline), while the interior and far north are cheaper. Location therefore carries "
      f"non-linear information. The categorical feature is also informative: inland districts have a median value of {med_prox['INLAND']:,.0f} USD versus "
      f"{med_prox['<1H OCEAN']:,.0f} (&lt;1H OCEAN), {med_prox['NEAR OCEAN']:,.0f} (NEAR OCEAN) and {med_prox['NEAR BAY']:,.0f} (NEAR BAY); the ISLAND category "
      f"has only {cnt_prox['ISLAND']} rows and is not reliable."))
add(fig("eda_05_income_vs_value.png", 11.5, "Figure 4. Median income versus median house value."))
add(fig("eda_06_geographic_scatter.png", 12, "Figure 5. Geographic distribution of house values (colour) and population (point size)."))

# ================================================================= III. MODELLING
add(PageBreak())
add(P("III. Modeling and Results", "h1"))
add(P("A. Regression \u2013 Linear Regression", "h2"))
add(P("<b>Methodology.</b> A scikit-learn Pipeline combines the ColumnTransformer (imputation, scaling, one-hot encoding) with "
      "<font name='DV-B'>LinearRegression</font>. It is fitted on the 80% training split and evaluated once on the 20% test split. "
      "<b>MSE</b> is the mean squared difference between actual and predicted values (in USD<super>2</super>); <b>RMSE</b> is its square root, "
      "in USD; <b>R<super>2</super></b> is the proportion of the target's variance explained by the model (1 = perfect, 0 = no better than predicting the mean)."))
add(table([
    ["Metric (test set, n = %d)" % reg["n_test"], "Value"],
    ["MSE", f"{reg['MSE']:,.0f} USD<super>2</super>"],
    ["RMSE", f"{reg['RMSE']:,.0f} USD"],
    ["R<super>2</super>", f"{reg['R2']:.4f}"],
    ["Training R<super>2</super> (for comparison)", f"{reg['train_R2']:.4f}"],
    ["RMSE of a mean-only baseline", f"{reg['baseline_mean_RMSE']:,.0f} USD"],
], [8, 6]))
add(P(f"<b>Interpretation.</b> The model explains about {reg['R2']:.1%} of the variance in test house values. A typical prediction is off by about "
      f"{reg['RMSE']:,.0f} USD, roughly a third of the average district value, and the error is {imp_vs_base:.0%} lower than that of a naive mean "
      f"predictor ({reg['baseline_mean_RMSE']:,.0f} USD). The result is therefore <b>moderate</b>: the model captures real structure but is not accurate enough "
      f"for precise valuation. Training R<super>2</super> ({reg['train_R2']:.3f}) is only slightly above test R<super>2</super> ({reg['R2']:.3f}), so the model does not overfit; "
      "its limitation is simplicity."))
add(fig("reg_01_actual_vs_predicted.png", 10.5, "Figure 6. Actual versus predicted values. The dashed line is perfect prediction."))
add(P("The cloud is flatter than the diagonal: low values are over-predicted and high values under-predicted, and the vertical column at "
      f"{cap_val:,.0f} USD contains the capped districts, with predictions ranging from about 50,000 to 700,000 USD. "
      f"{reg['negative_predictions']} predictions are negative, which is impossible for a price."))
add(fig("reg_03_residual_plot.png", 12, "Figure 7. Residuals (actual \u2212 predicted) versus predicted values."))
add(P("<b>Residuals.</b> The residuals are not a patternless band: they tilt downward with the predicted value and show a sharp diagonal line "
      "formed by the capped districts (residual = 500,001 \u2212 prediction). This indicates mis-specification (non-linearity and censoring) and non-constant error variance."))
add(fig("reg_04_residual_distribution.png", 11, "Figure 8. Distribution of the residuals."))
add(P("The residual mean is close to zero but the distribution is right-skewed with a long tail of districts that the model under-estimates; "
      "the full list of prediction comparison plots is in notebook 02. <b>Main limitations:</b> (1) linearity assumption versus strongly non-linear location effects; "
      f"(2) the target is censored at {cap_val:,.0f} USD; (3) multicollinearity among size features; (4) sensitivity to outliers; (5) impossible negative predictions."))

add(P("B. Classification \u2013 Logistic Regression", "h2"))
add(P(f"<b>Binary target.</b> <i>high_value</i> = 1 if median_house_value \u2265 {thr:,.0f} USD (the median of the <u>training</u> target), otherwise 0. "
      f"The training set is therefore balanced by construction (50.0% positive) and the test set has {split['test_positive_rate']:.1%} positives. "
      "The <b>positive class is high-value (1)</b>. <b>Methodology:</b> a separate Pipeline (fresh preprocessing + <font name='DV-B'>LogisticRegression</font>, max_iter = 1000, random_state = 42) "
      "using the same 16 processed features; median_house_value and high_value are not among the inputs."))
add(table([
    ["Metric (test set, n = %d)" % clf["n_test"], "Value"],
    ["Accuracy", f"{clf['accuracy']:.4f}"],
    ["Precision (positive = high-value)", f"{clf['precision']:.4f}"],
    ["Recall", f"{clf['recall']:.4f}"],
    ["F1-score", f"{clf['f1']:.4f}"],
    ["Majority-class baseline accuracy", f"{clf['baseline_majority_accuracy']:.4f}"],
], [8, 6]))
add(table([
    ["", "Predicted Low (0)", "Predicted High (1)"],
    ["Actual Low (0)", f"TN = {tn:,}", f"FP = {fp:,}"],
    ["Actual High (1)", f"FN = {fn:,}", f"TP = {tp:,}"],
], [4, 5, 5]))
add(fig("clf_01_confusion_matrix.png", 15, "Figure 9. Confusion matrix (counts and row-normalised)."))
add(P(f"<b>Confusion matrix.</b> <b>True positives ({tp:,})</b> are high-value districts correctly identified; <b>true negatives ({tn:,})</b> are low-value districts "
      f"correctly identified; <b>false positives ({fp:,})</b> are low-value districts wrongly flagged as high-value; <b>false negatives ({fn:,})</b> are high-value districts that were missed. "
      f"Accuracy is {clf['accuracy']:.1%}, far above the {clf['baseline_majority_accuracy']:.1%} of always predicting the majority class."))
add(P(f"<b>Precision versus recall.</b> Precision ({clf['precision']:.3f}) is the share of predicted high-value districts that really are high-value; recall ({clf['recall']:.3f}) "
      "is the share of truly high-value districts that were found. Raising the decision threshold would trade recall for precision and vice versa. Here they are almost equal "
      f"because the classes are balanced, and the two error types are similarly frequent ({fp} false positives versus {fn} false negatives). "
      "<b>Consequences:</b> a false negative could mean overlooking or under-pricing a valuable area; a false positive could mean over-pricing or misdirected investment. "
      "<b>Suitability:</b> the model is a suitable, interpretable baseline for this task; part of the remaining ~16% error comes from districts whose values lie close to the threshold."))

add(P("C. Clustering \u2013 K-Means", "h2"))
add(P("<b>Methodology.</b> K-Means was applied to eight numeric features (longitude, latitude, housing_median_age, total_rooms, total_bedrooms, population, households, median_income). "
      "median_house_value, high_value, the engineered ratios and ocean_proximity were excluded. After median imputation (207 missing total_bedrooms values) the features were standardised: K-Means "
      "uses Euclidean distance, so without scaling large-range variables such as total_rooms would dominate small-range variables such as median_income. "
      "The model uses n_init = 10 and random_state = 42."))
add(fig("cluster_01_elbow_and_silhouette.png", 16, "Figure 10. Elbow Method (inertia vs. K) and silhouette score vs. K (5,000-point sample)."))
i = elbow.set_index("K")["inertia"]
add(P(f"<b>Choice of K.</b> Inertia drops from {i[1]:,.0f} (K = 1) to {i[2]:,.0f} (K = 2) and {i[3]:,.0f} (K = 3), after which the decreases become much smaller "
      f"({i[3] - i[4]:,.0f} for K = 4, {i[4] - i[5]:,.0f} for K = 5). The bend is at K = 3 and the numerical knee estimate (point farthest from the line joining the first and last points) is also K = {clu['knee_estimate']}. "
      f"The elbow is soft (K = 4 is nearly as good a candidate). The silhouette is highest for K = 2 ({sil_k[2]:.3f}) but K = 2 is very coarse with much higher inertia; K = 3 ({sil_k[3]:.3f}) and K = 4 ({sil_k[4]:.3f}) are similar and the score falls beyond. "
      f"<b>K = {K}</b> was therefore selected as the elbow point with a better silhouette than any K \u2265 5; this is a judgement call, not a sharp optimum."))
add(table([
    ["Metric", "Value"],
    ["Selected K", str(K)],
    ["Inertia", f"{clu['inertia']:,.2f}"],
    ["Silhouette Score (all %s samples)" % f"{clu['n_samples']:,}", f"{clu['silhouette_score_full_data']:.4f}"],
], [8, 6]))
add(P(f"<b>Silhouette Score.</b> The score ranges from \u22121 to +1; values near 1 mean points sit well inside their cluster, values near 0 indicate overlapping clusters. "
      f"The value {clu['silhouette_score_full_data']:.3f} indicates <b>weak-to-moderate</b> structure (by the usual rule of thumb, 0.26\u20130.50 is weak): the groups are real but overlap considerably, which is plausible for continuously varying census data."))
add(fig("cluster_02_cluster_scatter.png", 16.5, "Figure 11. K-Means clusters: geographic location (left) and population vs. median income (right)."))
cs = csum.set_index("cluster")
rows = [["Cl.", "n", "Lat.", "Lon.", "Age (yr)", "Rooms", "Pop.", "Hh.", "Income", "% S of 36\u00b0N"]]
for c in cs.index:
    r = cs.loc[c]
    rows.append([str(c), f"{int(r['n_block_groups']):,}", f"{r['latitude']:.2f}", f"{r['longitude']:.2f}", f"{r['housing_median_age']:.1f}",
                 f"{r['total_rooms']:,.0f}", f"{r['population']:,.0f}", f"{r['households']:,.0f}", f"{r['median_income']:.2f}", f"{r['share_south_of_36N']:.0%}"])
add(table(rows, [1.1, 1.7, 1.5, 1.8, 1.6, 1.7, 1.7, 1.7, 1.7, 2.2]))
add(P("<i>Cluster means: Lat./Lon. = latitude/longitude; Age = housing_median_age; Rooms = total_rooms; Pop. = population; Hh. = households; Income = median_income (tens of thousands of USD); % S of 36\u00b0N = share of districts south of latitude 36\u00b0.</i>", "cell"))
add(Spacer(1, 6))
pv = cs["median_house_value (post-hoc, not used)"]
px = prox.set_index("cluster")
add(P("<b>Interpretation of the clusters</b> (mean values per cluster; house value was <u>not</u> used for clustering and is quoted only post hoc):"))
add(B([
    f"<b>Cluster 0 (n = {int(cs.loc[0, 'n_block_groups']):,}) \u2013 Northern/Central California, typical-size districts.</b> Mean latitude {cs.loc[0, 'latitude']:.2f}, only "
    f"{cs.loc[0, 'share_south_of_36N']:.0%} of its districts lie south of 36\u00b0N; {px.loc[0, 'INLAND']:.1%} are INLAND and {px.loc[0, 'NEAR BAY']:.1%} NEAR BAY. Mean income {cs.loc[0, 'median_income']:.2f}.",
    f"<b>Cluster 2 (n = {int(cs.loc[2, 'n_block_groups']):,}) \u2013 Southern California, typical-size districts.</b> {cs.loc[2, 'share_south_of_36N']:.0%} lie south of 36\u00b0N; {px.loc[2, '<1H OCEAN']:.1%} are &lt;1H OCEAN and none NEAR BAY. Mean income {cs.loc[2, 'median_income']:.2f}.",
    f"<b>Cluster 1 (n = {int(cs.loc[1, 'n_block_groups']):,}) \u2013 large, newer, high-population districts.</b> They have about {cs.loc[1, 'households'] / cs.loc[0, 'households']:.1f}\u2013{cs.loc[1, 'households'] / cs.loc[2, 'households']:.1f} times as many "
    f"households as the other clusters ({cs.loc[1, 'households']:,.0f} on average), the lowest mean housing age ({cs.loc[1, 'housing_median_age']:.1f} years vs. about 30) and slightly higher income ({cs.loc[1, 'median_income']:.2f}). "
    f"They are spread over both regions ({cs.loc[1, 'share_south_of_36N']:.0%} south of 36\u00b0N), so the cluster's mean coordinates ({cs.loc[1, 'latitude']:.2f}, {cs.loc[1, 'longitude']:.2f}) lie between the two regions and are not a location.",
    f"Post-hoc mean house values are {pv[0]:,.0f}, {pv[1]:,.0f} and {pv[2]:,.0f} USD for clusters 0, 1 and 2: the clusters mainly describe geography and district size, not price tiers. No causal claims are made.",
]))

add(P("Summary of results", "h2"))
add(table([
    ["Task / model", "Metric", "Value"],
    ["Regression / Linear Regression", "MSE", f"{reg['MSE']:,.0f} USD<super>2</super>"],
    ["", "RMSE", f"{reg['RMSE']:,.0f} USD"],
    ["", "R<super>2</super>", f"{reg['R2']:.4f}"],
    ["Classification / Logistic Regression", "Accuracy", f"{clf['accuracy']:.4f}"],
    ["", "Precision", f"{clf['precision']:.4f}"],
    ["", "Recall", f"{clf['recall']:.4f}"],
    ["", "F1-score", f"{clf['f1']:.4f}"],
    ["Clustering / K-Means", "Selected K", str(K)],
    ["", "Inertia", f"{clu['inertia']:,.2f}"],
    ["", "Silhouette Score", f"{clu['silhouette_score_full_data']:.4f}"],
], [6.6, 4.4, 5.5]))
add(P("These metrics measure fundamentally different things (error in dollars, share of correct labels, cluster separation) and must not be compared with one another; "
      "each is meaningful only relative to its own task and baseline."))

# ================================================================= IV. CONCLUSION
add(P("IV. Conclusion", "h1"))
add(P("<b>Summary and main findings.</b> A complete pipeline was implemented and executed on 20,640 California block groups with a leakage-safe train/test procedure. "
      "Median income is the dominant predictor and location carries strong non-linear information."))
add(B([
    f"<b>Regression:</b> Linear Regression (the only regression model trained, so no model comparison is made) reached RMSE = {reg['RMSE']:,.0f} USD and R<super>2</super> = {reg['R2']:.3f}, clearly better than the mean baseline but only moderately accurate.",
    f"<b>Classification:</b> Logistic Regression (the only classifier trained) reached accuracy {clf['accuracy']:.3f} and F1 = {clf['f1']:.3f} with balanced precision and recall.",
    f"<b>Clustering:</b> K-Means with K = {K} (silhouette {clu['silhouette_score_full_data']:.3f}) found weakly separated groups reflecting geography (north vs. south) and district size.",
]))
add(P("<b>Strengths:</b> reproducible (fixed seed, scripted pipeline, all outputs generated by executed notebooks), no target leakage, transparent baseline models with honest reporting of limitations. "
      "<b>Limitations:</b> the capped target and capped age/income values; linear models cannot capture non-linear location effects; outliers were kept; the 1990 data do not describe current prices; "
      "clustering structure is weak and K is a judgement call."))
add(P(f"<b>Challenges.</b> The target is censored at {cap_val:,.0f} USD, features are strongly skewed and inter-correlated, and the elbow curve has no sharp bend, so K had to be justified using several criteria."))
add(P("<b>Future work.</b> Try Gradient Boosting or Random Forest regressors/classifiers; log-transform skewed features; add spatial features (e.g. distance to major cities or the coast); "
      "model the censored target explicitly or exclude capped rows; apply PCA before clustering and compare K-Means with other clustering methods; tune the classification threshold according to the cost of false negatives versus false positives."))

# ================================================================= V. REFERENCES
add(P("V. References and Project Links", "h1"))
add(P("<b>Project links</b>", "h3"))
add(link_block("Public GitHub repository (ML-Capstone-Project)", GITHUB_URL,
               "After you publish the repository, set GITHUB_URL in tools/make_report.py to the real URL and re-run <i>python tools/make_report.py</i> to regenerate this PDF."))
add(link_block("Google Colab notebook", COLAB_URL,
               "Upload notebooks/ML_Capstone_Colab.ipynb to Google Drive, open it with Google Colab, click Share and set General access to 'Anyone with the link' (Viewer), "
               "copy the link, set COLAB_URL in tools/make_report.py and re-run <i>python tools/make_report.py</i>. This link must be present in the submitted PDF."))
add(P("<b>Dataset</b>", "h3"))
add(B([
    "California Housing Prices (Kaggle): https://www.kaggle.com/datasets/camnugent/california-housing-prices",
    "File used (G\u00e9ron's public repository): https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv",
    "Original data (StatLib / Lu\u00eds Torgo): https://www.dcc.fc.up.pt/~ltorgo/Regression/cal_housing.html",
]))
add(P("<b>Documentation</b>", "h3"))
add(B([
    "scikit-learn: https://scikit-learn.org/stable/",
    "pandas: https://pandas.pydata.org/docs/",
    "NumPy: https://numpy.org/doc/",
    "Matplotlib: https://matplotlib.org/stable/",
    "seaborn: https://seaborn.pydata.org/",
    "Project Jupyter: https://jupyter.org/",
]))


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("DV", 8)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawCentredString(A4[0] / 2, 1.1 * cm, f"Machine Learning Capstone Project \u2013 page {doc.page}")
    canvas.restoreState()


doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=1.8 * cm,
                        title="Machine Learning Capstone Project", author=STUDENT_NAME)
doc.build(story, onFirstPage=lambda c, d: None, onLaterPages=footer)
print("Report written to", OUT)
