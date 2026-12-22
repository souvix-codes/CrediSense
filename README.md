 <div align="center">
<p>
  <strong><font size="6">CrediSense</font></strong>
  <br>
  <strong><font size="3">CrediWise Loan Approval System</font></strong>
</p>
<p>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=" alt="Python"/>
  <img src="https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?logo=scikitlearn&logoColor" alt="Scikit-learn"/>
  <img src="https://img.shields.io/badge/Pandas-3.1.1-150458?logo=pandas&logoColor=red" alt="Pandas"/>
  <img src="https://img.shields.io/badge/NumPy-2.5.5-013243?logo=numpy&logoColor=green" alt="NumPy"/>
  <img src="https://img.shields.io/badge/Matplotlib-3.11.2-11557C" alt="Matplotlib"/>
  <img src="https://img.shields.io/badge/Seaborn-0.13.2-4C72B0" alt="Seaborn"/>
  <img src="https://img.shields.io/badge/Status-In%20Progress-green" alt="Project Status"/>
</p>
</div>

## Overview
Reviewing loan applications manually is slow and inconsistent when dozens of financial and personal factors interact. CrediSense explores how applicant attributes such as credit score, debt-to-income ratio, income, loan amount, and employment profile relate to loan approval (`Loan_Approved`). The end goal is a supervised binary classifier; the repository currently implements the data preparation, exploratory analysis, encoding, and correlation stages.

| Item | Details |
|---|---|
| **Problem** | Predict whether a loan application should be approved (`Loan_Approved`: `Yes` / `No`) from applicant financial and demographic attributes. |
| **Solution** | Reproducible Jupyter pipeline for missing-value imputation, EDA, categorical encoding, and correlation analysis. Model training and evaluation are **in progress**. |
| **Input** | Tabular loan application dataset (`data/raw/loan_approval_data.csv`, 1,000 rows, 20 columns including `Applicant_ID` and target `Loan_Approved`). |
| **Output** | Cleaned dataset (`data/processed/cleaned_df.csv`, 1,000 rows, 19 columns) and an encoded 28-column feature table (`main_df` in memory inside `notebooks/feature.ipynb`). Predictions: **in progress**. |
---

## ✨ Features

- **Processed Dataset:** Exports a cleaned dataset with 1,000 records and 19 columns.
- **Visual Data Exploration:** Provides plots for loan approval distribution, applicant demographics, income patterns, and financial attributes.
- **Encoded Feature Matrix:** Generates 27 numerical input features and one target column for further modelling.
- **Feature Relationship Analysis:** Provides a Pearson correlation heatmap and feature-wise correlation analysis against the loan approval target.
- **Reproducible Notebooks:** Organises data analysis and feature engineering into separate Jupyter notebooks.

## 🛠️ Tech Stack

Derived directly from notebook imports and the local `.venv` environment:

| Category | Package | Version | Where Used |
|---|---|---|---|
| Language | Python | `3.12.10` | Runtime |
| Data Handling | `pandas` | `3.1.1` | CSV I/O, DataFrame operations (`Data_analysis.ipynb`, `feature.ipynb`) |
| Numerical | `numpy` | `2.5.5` | Imported in both notebooks |
| Preprocessing | `scikit-learn` | `1.9.1` | `SimpleImputer`, `LabelEncoder`, `OneHotEncoder` (`train_test_split` imported, not yet used) |
| Visualization | `matplotlib`, `seaborn` | `3.11.2`, `0.13.2` | Plotting figures, subplots, histograms, bar plots, boxplots, and correlation heatmaps.|
| Notebook Kernel | `ipykernel` | `7.4.0` | Executing Jupyter notebooks |

---

## ⚙️ Project Workflow

CrediSense follows a structured machine learning workflow, from raw data inspection and preprocessing to feature analysis and model development.

### System Architecture

```mermaid
flowchart TD
    A["Raw Loan Dataset<br/>1,000 × 20"] --> B["Data Inspection<br/>Data_analysis.ipynb"]
    B --> C["Data Cleaning & Validation"]
    C --> D["Exploratory Data Analysis"]
    D --> E["Cleaned Dataset"]
    E --> F["Feature Engineering<br/>feature.ipynb"]
    F --> G["Categorical Encoding"]
    G --> H["Correlation Analysis"]
    H --> I["Train-Test Split"]
    I --> J["Preprocessing Pipeline"]
    J --> K["Model Training & Cross-Validation"]
    K --> L["Model Evaluation"]
    L --> M["Model Interpretation & Finalization"]
```

### 1. Data Collection and Inspection
- Loaded the dataset containing **1,000 records and 20 columns**.
- Inspected data types, missing values, duplicate records, and target distribution.
- Identified 50 missing values (5%) in each column, with 649 records containing missing values.

### 2. Data Cleaning and Preprocessing
Implemented in `notebooks/Data_analysis.ipynb`.

- Identified numerical and categorical columns using Pandas `select_dtypes()`.
- Applied `SimpleImputer` with `mean` and `most_frequent` strategies.
- Removed the non-predictive `Applicant_ID` column.
- Saved the cleaned dataset as `data/processed/cleaned_df.csv` (**1,000 × 19**).

### 3. Exploratory Data Analysis (EDA)
- Analysed loan approval distribution and applicant demographics.
- Visualised income distributions and investigated potential outliers.
- Compared financial attributes such as `Credit_Score`, `DTI_Ratio`, and `Savings` across loan approval classes.

### 4. Feature Engineering and Encoding
Implemented in `notebooks/feature.ipynb`.

- Retained 11 numerical features in their original numeric format.
- Applied `LabelEncoder` to `Education_Level` and `Loan_Approved`.
- Applied `OneHotEncoder` with `drop="first"` to six categorical features.
- Generated **27 input features and 1 target column**, resulting in 28 numeric columns.

### 5. Correlation Analysis
- Computed the Pearson correlation matrix across all 28 numeric columns.
- Visualised feature relationships using an annotated correlation heatmap.
- Observed the strongest correlations with loan approval for `Credit_Score` (+0.451) and `DTI_Ratio` (-0.445).
- Feature selection has not yet been implemented.


## 📊 Results

**In progress** — no baseline or machine learning model has been trained yet.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Majority-class baseline (`No`) | In progress | In progress | In progress | In progress | In progress |
| Candidate classifiers (Logistic Regression, Random Forest, Gradient Boosting) | In progress | In progress | In progress | In progress | In progress |

*Reference class balance in `cleaned_df.csv`: `70.2% No` (702) / `29.8% Yes` (298).*

---

## 📁 Project Structure

Actual directory layout on disk (excluding `.git/` and `.venv/`):

```text
CrediSense/
├── data/
│   ├── raw/
│   │   └── loan_approval_data.csv    # Raw dataset (1,000 rows, 20 cols)
│   └── processed/
│       └── cleaned_df.csv            # Cleaned dataset (1,000 rows, 19 cols)
├── notebooks/
│   ├── Data_analysis.ipynb           # Missing-value imputation, EDA, drop Applicant_ID, save cleaned_df.csv
│   └── feature.ipynb                 # Label & one-hot encoding, correlation heatmap & target correlations
├── src/                              # Planned for reusable Python modules
├── .gitignore
└── README.md
```

---

## 💻 Run Locally (Windows)

`requirements.txt` and an interactive web app do **not** exist in this repository yet. Install the packages used by the notebooks directly in a virtual environment.

1. **Clone the repository**
   ```powershell
   git clone https://github.com/souvix-codes/CrediSense.git
   cd CrediSense
   ```

2. **Create and activate a virtual environment**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies used in the notebooks**
   ```powershell
   pip install numpy==2.5.5 pandas==3.1.1 matplotlib==3.11.2 seaborn==0.13.2 scikit-learn==1.9.1 ipykernel==7.4.0
   ```

4. **Verify data placement and path caveat**
   - Ensure `data/raw/loan_approval_data.csv` is present locally (datasets are excluded by the current `.gitignore`).
   - Update the hardcoded absolute paths before running outside the original machine:
     - `notebooks/Data_analysis.ipynb` (cells 20–21): `D:\AI ML projects\CrediSense\data\processed\cleaned_df.csv` → `../data/processed/cleaned_df.csv`
     - `notebooks/feature.ipynb` (cell 2): `D:\AI ML projects\CrediSense\data\processed\cleaned_df.csv` → `../data/processed/cleaned_df.csv`

5. **Run notebooks in order** (in VS Code or Jupyter, with working directory set to `notebooks/`):
   1. `notebooks/Data_analysis.ipynb`
   2. `notebooks/feature.ipynb`


##  Future Improvements

- **Modelling & baseline:** Implement stratified k-fold cross-validation comparing a majority-class baseline against Logistic Regression, Random Forest, and Gradient Boosting.
- **Class imbalance handling:** Evaluate `class_weight="balanced"`, threshold tuning, or resampling given the ~70/30 approval split.
- **Hyperparameter tuning:** Tune selected models with nested or cross-validated search (`GridSearchCV` / `RandomizedSearchCV`).
- **Explainability (SHAP):** Add feature-level and global explanations for loan approval decisions.
- **Fairness audit:** Check error rates and approval parity across `Gender`, `Marital_Status`, `Age`, and other sensitive attributes before any real-world consideration.
- **Deployment with Docker:** Containerize a reusable inference pipeline and demo UI.
- **Tests and CI:** Add unit tests for preprocessing/encoding and a GitHub Actions workflow.

---

>>>>>>> Stashed changes
