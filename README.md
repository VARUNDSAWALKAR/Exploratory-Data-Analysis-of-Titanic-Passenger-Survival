# Exploratory Data Analysis of Titanic Passenger Survival

A complete, end-to-end Exploratory Data Analysis (EDA) project analyzing the **Titanic – Machine Learning from Disaster** dataset (`train.csv`, 891 passenger records) using Python (`pandas`, `numpy`, `matplotlib`, and `seaborn`).

| Project Detail | Information |
| :--- | :--- |
| **Project Title** | Exploratory Data Analysis of Titanic Passenger Survival |
| **Student Name** | VARUN D SAWALKAR |
| **Mentor** | Sruthi Tarimana |
| **Dataset Name** | Titanic – Machine Learning from Disaster |
| **Kaggle Dataset Link** | [Kaggle Titanic Data](https://www.kaggle.com/competitions/titanic/data?select=train.csv) |
| **Raw Dataset File** | `train.csv` (891 rows × 12 columns) |
| **Cleaned Dataset File** | `df_clean.csv` (891 rows × 14 columns, 0 missing values) |
| **Notebook File** | `VARUN_D_SAWALKAR_EDA_Project.ipynb` |
| **Tech Stack** | Python 3, Pandas, NumPy, Matplotlib, Seaborn, Jupyter Notebook / Google Colab |

## Repository Structure

```text
.
├── VARUN_D_SAWALKAR_EDA_Project.ipynb   # Complete executed EDA notebook (Sections 1–14)
├── df_clean.csv                         # Final cleaned and feature-engineered dataset
├── train.csv                            # Raw Kaggle Titanic training dataset (auto-downloaded if absent)
└── README.md                            # Complete GitHub project report
```

## How to Run the Notebook

1. **Google Colab (Recommended):** Upload `VARUN_D_SAWALKAR_EDA_Project.ipynb` to Google Colab and click **Runtime → Run all**. If `train.csv` is not uploaded, Section 2 automatically downloads the canonical 891-row Titanic dataset and saves it locally as `train.csv`.
2. **Local Jupyter Notebook / VS Code:**

   ```bash
   pip install pandas numpy matplotlib seaborn jupyter
   jupyter notebook VARUN_D_SAWALKAR_EDA_Project.ipynb
   ```

## 1. Project Introduction & Objective

The RMS Titanic dataset records 891 passengers from the April 1912 voyage, including demographic, socioeconomic, ticket, cabin, family, and embarkation details along with whether each passenger survived.

**Objective:** Inspect the raw dataset thoroughly, resolve all data-quality issues (duplicates, missing values, inconsistent labels, and extreme skewness/outliers), perform univariate, bivariate, and multivariate analyses, answer 10 core survival questions with real calculations and visualizations, and export a clean, ML-ready dataset (`df_clean.csv`).

### Raw Dataset Schema (`train.csv`)

| Column | Data Type | Unique Values | Description |
| :--- | :--- | ---: | :--- |
| `PassengerId` | `int64` | 891 | Unique passenger identifier |
| `Survived` | `int64` | 2 | Target variable (`0` = Did Not Survive, `1` = Survived) |
| `Pclass` | `int64` | 3 | Ticket / socioeconomic class (`1` = 1st, `2` = 2nd, `3` = 3rd) |
| `Name` | `object` | 891 | Passenger full name |
| `Sex` | `object` | 2 | Passenger gender (`male`, `female`) |
| `Age` | `float64` | 88 | Age in years (fractional for infants under 1 year) |
| `SibSp` | `int64` | 7 | Number of siblings / spouses aboard |
| `Parch` | `int64` | 7 | Number of parents / children aboard |
| `Ticket` | `object` | 681 | Ticket number string |
| `Fare` | `float64` | 248 | Passenger fare in British Pounds (£) |
| `Cabin` | `object` | 147 | Cabin number |
| `Embarked` | `object` | 3 | Port of embarkation (`S` = Southampton, `C` = Cherbourg, `Q` = Queenstown) |

## 2. Data Loading & Initial Inspection

* Loaded `train.csv` with a fixed random seed (`np.random.seed(42)`) and preserved the untouched original DataFrame as `df_raw` for before-and-after comparisons.
* Inspected the first 5 (`df.head()`) and last 5 (`df.tail()`) records, immediately spotting missing values (`NaN`) in `Age` and `Cabin`, mixed alphanumeric codes in `Ticket`, and single-letter embarkation codes (`S`, `C`, `Q`).

## 3. Understanding the Dataset

* **Shape:** 891 rows × 12 columns (5 integer, 2 float, 5 object columns).
* **Identifiers:** `PassengerId` and `Name` each have 891 unique entries, confirming one row per individual passenger.
* **Target Balance:** Mean of `Survived` is `0.38` (**38.38%** survived vs. **61.62%** did not survive), indicating moderate class imbalance.
* **Early Skewness Check:** Raw `Fare` spans £0.00 to £512.33, with a mean (£32.20) more than double its median (£14.45), indicating strong positive skewness.

### Raw Numerical Summary (`df.describe()`)

| Metric | Survived | Pclass | Age | SibSp | Parch | Fare |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Count** | 891.00 | 891.00 | 714.00 | 891.00 | 891.00 | 891.00 |
| **Mean** | 0.38 | 2.31 | 29.70 | 0.52 | 0.38 | 32.20 |
| **Std Dev** | 0.49 | 0.84 | 14.53 | 1.10 | 0.81 | 49.69 |
| **Min** | 0.00 | 1.00 | 0.42 | 0.00 | 0.00 | 0.00 |
| **25%** | 0.00 | 2.00 | 20.12 | 0.00 | 0.00 | 7.91 |
| **50% (Median)** | 0.00 | 3.00 | 28.00 | 0.00 | 0.00 | 14.45 |
| **75%** | 1.00 | 3.00 | 38.00 | 1.00 | 0.00 | 31.00 |
| **Max** | 1.00 | 3.00 | 80.00 | 8.00 | 6.00 | 512.33 |

## 4. Duplicate Records Check

* Checked both exact duplicate rows (`df.duplicated().sum()`) and content duplicates excluding `PassengerId`.
* **Result:** **0 duplicates** found in either check.
* **Before vs. After Dimensions:** `891 rows × 12 columns` → `891 rows × 12 columns`.

## 5. Missing Values Analysis & Treatment

Only 3 of the 12 columns contained missing values:

| Column | Missing Count | Missing (%) | Treatment Method | Reasoning |
| :--- | ---: | ---: | :--- | :--- |
| **`Cabin`** | 687 | 77.10% | Extract `Has_Cabin` (`0`/`1`) and `Deck` (first letter / `'Unknown'`), then drop `Cabin` | Too sparse to impute specific rooms, but cabin presence strongly signals socioeconomic class and survival. |
| **`Age`** | 177 | 19.87% | Group median imputation by `(Pclass, Sex)` | Preserves real age differences across classes and genders while resisting skewness better than global mean imputation. |
| **`Embarked`** | 2 | 0.22% | Mode imputation (`'S'` / Southampton) | Only 2 rows missing; Southampton represents 72.4% of known ports, adding minimal bias without dropping rows. |

### Group Median Ages Used for Imputation (`Pclass × Sex`)

| Pclass | Female Median Age | Male Median Age |
| :--- | ---: | ---: |
| **1st Class** | 35.0 | 40.0 |
| **2nd Class** | 28.0 | 30.0 |
| **3rd Class** | 21.5 | 25.0 |

**Verification:** After treatment, `df_clean.isnull().sum().sum() == 0` (**0 missing cells remaining**).

## 6. Data Cleaning, Standardization & Feature Engineering

1. **Whitespace Cleanup:** Stripped leading/trailing and repeated spaces across all string columns.
2. **Category Standardization:** Standardized `Sex` (`male`/`female` → `Male`/`Female`) and expanded `Embarked` (`S` → `Southampton`, `C` → `Cherbourg`, `Q` → `Queenstown`) using idempotent `.replace()` mapping.
3. **Unusual Value Audit:**
   * **15 passengers with `Fare == 0`:** Retained as valid historical records (likely shipping-line staff or complimentary tickets).
   * **7 infants with `Age < 1` (0.42–0.92 years):** Retained as valid fractional infant ages.
   * **0 negative ages or negative fares.**
4. **Feature Engineering:**
   * `FamilySize = SibSp + Parch + 1`
   * `IsAlone = 1 if FamilySize == 1 else 0`
   * `AgeGroup`: `Child (0-12)`, `Teen (13-18)`, `Young Adult (19-35)`, `Adult (36-60)`, `Senior (60+)`
   * `Has_Cabin` and `Deck` (from Section 5)
5. **Justified Column Removal:** Dropped `PassengerId` (arbitrary index), `Name` (891 unique text strings), and `Ticket` (681 unstructured alphanumeric codes).
6. **Final Cleaned Schema (`df_clean`):** **891 rows × 14 columns** (`Survived`, `Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, `Embarked`, `Has_Cabin`, `Deck`, `FamilySize`, `IsAlone`, `AgeGroup`, `Fare_Capped`).

## 7. Categorical Column Analysis

| Feature | Category Breakdown (Count & Share) |
| :--- | :--- |
| **`Survived`** | Did Not Survive (`0`): **549 (61.62%)** \| Survived (`1`): **342 (38.38%)** |
| **`Pclass`** | 3rd Class: **491 (55.11%)** \| 1st Class: **216 (24.24%)** \| 2nd Class: **184 (20.65%)** |
| **`Sex`** | Male: **577 (64.76%)** \| Female: **314 (35.24%)** |
| **`Embarked`** | Southampton: **646 (72.50%)** \| Cherbourg: **168 (18.86%)** \| Queenstown: **77 (8.64%)** |
| **`AgeGroup`** | Young Adult (19–35): **514 (57.69%)** \| Adult (36–60): **216 (24.24%)** \| Teen (13–18): **70 (7.86%)** \| Child (0–12): **69 (7.74%)** \| Senior (60+): **22 (2.47%)** |
| **`IsAlone`** | Alone (`1`): **537 (60.27%)** \| With Family (`0`): **354 (39.73%)** |
| **`Has_Cabin`** | No Cabin Recorded (`0`): **687 (77.10%)** \| Cabin Recorded (`1`): **204 (22.90%)** |

## 8. Numerical Column Analysis

| Column | Mean | Median | Min | Max | Std Dev | Skewness |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Age`** | 29.11 | 26.00 | 0.42 | 80.00 | 13.30 | 0.53 |
| **`Fare`** | 32.20 | 14.45 | 0.00 | 512.33 | 49.69 | 4.79 |
| **`SibSp`** | 0.52 | 0.00 | 0.00 | 8.00 | 1.10 | 3.70 |
| **`Parch`** | 0.38 | 0.00 | 0.00 | 6.00 | 0.81 | 2.75 |
| **`FamilySize`** | 1.90 | 1.00 | 1.00 | 11.00 | 1.61 | 2.73 |

* **`Age`** is mildly right-skewed (`0.53`), concentrated among young adults in their 20s and 30s.
* **`Fare`** is heavily right-skewed (`4.79`), with luxury 1st-class tickets pulling the mean (£32.20) far above the median (£14.45).

## 9. Outlier Detection & Handling

### IQR Outlier Audit

| Column | Q1 | Q3 | IQR | Lower Bound | Upper Bound | Outlier Count | Outlier (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Age`** | 21.50 | 36.00 | 14.50 | \-0.25 | 57.75 | 33 | 3.70% |
| **`Fare`** | 7.91 | 31.00 | 23.09 | \-26.72 | 65.63 | 116 | 13.02% |
| **`SibSp`** | 0.00 | 1.00 | 1.00 | \-1.50 | 2.50 | 46 | 5.16% |
| **`Parch`** | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 213 | 23.91% |
| **`FamilySize`** | 1.00 | 2.00 | 1.00 | \-0.50 | 3.50 | 91 | 10.21% |

### Decision & Before/After Comparison

* **Why rows were NOT deleted:** High fares (up to £512.33), elderly passengers (up to 80 years), and large families (up to 11 members) are authentic historical records, not data errors. Deleting 116 `Fare` outliers would wipe out over half of all 1st-class passengers and distort survival findings.
* **Non-destructive treatment:** Applied **99th-percentile Winsorization** (`£249.01`, capping only the top 9 extreme fares) into a separate column `Fare_Capped`, keeping all 891 rows and the original `Fare` intact.

| Metric | Original `Fare` (Before) | `Fare_Capped` at 99th Pct (After) |
| :--- | ---: | ---: |
| **Count** | 891 | 891 |
| **Mean** | £32.20 | £31.22 |
| **Median** | £14.45 | £14.45 |
| **Std Dev** | £49.69 | £42.52 |
| **Min** | £0.00 | £0.00 |
| **Max** | £512.33 | £249.01 |
| **Skewness** | 4.79 | 3.11 |

## 10. Univariate Analysis

Single-variable profiling confirmed that the "typical" Titanic passenger was a **solo (`60.27%`), 3rd-class (`55.11%`), male (`64.76%`), young adult (`57.69%`)** who boarded at **Southampton (`72.50%`)** without a recorded cabin (`77.10%`).

## 11. Bivariate Analysis

### Survival by Passenger Class, Gender, Solo Status, and Embarkation Port

| Variable | Category | Total | Survived | Survival Rate (%) |
| :--- | :--- | ---: | ---: | ---: |
| **`Pclass`** | 1st Class | 216 | 136 | **62.96%** |
| **`Pclass`** | 2nd Class | 184 | 87 | **47.28%** |
| **`Pclass`** | 3rd Class | 491 | 119 | **24.24%** |
| **`Sex`** | Female | 314 | 233 | **74.20%** |
| **`Sex`** | Male | 577 | 109 | **18.89%** |
| **`IsAlone`** | With Family (`0`) | 354 | 179 | **50.56%** |
| **`IsAlone`** | Travelling Alone (`1`) | 537 | 163 | **30.35%** |
| **`Embarked`** | Cherbourg | 168 | 93 | **55.36%** |
| **`Embarked`** | Queenstown | 77 | 30 | **38.96%** |
| **`Embarked`** | Southampton | 646 | 219 | **33.90%** |

### Survival by Age Group & Family Size

* **Age Group Survival:** Children (0–12): **57.97%** | Teens (13–18): **42.86%** | Adults (36–60): **38.43%** | Young Adults (19–35): **35.80%** | Seniors (60+): **22.73%**.
* **Family Size Survival (Non-Linear Pattern):** Solo (`1`): **30.35%** | Size `2`: **55.28%** | Size `3`: **57.84%** | Size `4`: **72.41%** | Size `5`: **20.00%** | Size `6`: **13.64%** | Size `7`: **33.33%** | Size `8` & `11`: **0.00%**.

### Numerical Comparisons (`Age`, `Fare`, and `Pclass`)

* **Age by Survival:** Survivors mean **28.11** (median **27.00**) vs. Non-survivors mean **29.74** (median **25.00**).
* **Fare by Survival:** Survivors paid more than double—median **£26.00** (mean **£48.40**) vs. Non-survivors median **£10.50** (mean **£22.12**).
* **Fare by Passenger Class:** 1st Class mean **£84.15** (median **£60.29**) | 2nd Class mean **£20.66** (median **£14.25**) | 3rd Class mean **£13.68** (median **£8.05**).
* **Age vs. Fare (Numerical-to-Numerical):** Weak positive correlation (**Pearson r = 0.123**), showing ticket price depended on class rather than age.

## 12. Multivariate Analysis

### Feature Correlations with `Survived`

| Feature | Correlation with `Survived` | Interpretation |
| :--- | ---: | :--- |
| **`Sex_Female`** | **+0.543** | Strongest positive predictor |
| **`Has_Cabin`** | **+0.317** | Strong socioeconomic / deck-access proxy |
| **`Fare`** | **+0.257** | Higher fares linked to higher survival |
| **`Parch`** | +0.082 | Weak positive association |
| **`FamilySize`** | +0.017 | Non-linear (linear `r` near zero despite strong peak at sizes 2–4) |
| **`SibSp`** | \-0.035 | Weak linear association |
| **`Age`** | \-0.060 | Weak overall linear link (children survived more, seniors less) |
| **`IsAlone`** | **-0.203** | Solo travellers had lower survival odds |
| **`Pclass`** | **-0.338** | Strongest negative predictor (higher class number = lower survival) |

### Interaction: Survival Rate (%) by Passenger Class & Gender

| Passenger Class | Female Survival (%) | Male Survival (%) |
| :--- | ---: | ---: |
| **1st Class** | **96.81%** | **36.89%** |
| **2nd Class** | **92.11%** | **15.74%** |
| **3rd Class** | **50.00%** | **13.54%** |

### Confounding Check: Passenger Class Share (%) by Embarkation Port

| Embarkation Port | 1st Class (%) | 2nd Class (%) | 3rd Class (%) |
| :--- | ---: | ---: | ---: |
| **Cherbourg** | **50.60%** | 10.12% | 39.29% |
| **Southampton** | 19.97% | 25.39% | 54.64% |
| **Queenstown** | 2.60% | 3.90% | **93.51%** |

Cherbourg's 55.36% survival rate is explained by passenger class composition: over half of Cherbourg passengers were in 1st Class, compared to just 2.60% at Queenstown.

## 13. Key Insights & Direct Answers to the 10 Titanic Questions

 1. **Overall Survival (Q1):** **38.38%** survived (342) and **61.62%** did not survive (549).
 2. **Class Effect (Q2):** 1st Class survived at **62.96%**, 2nd Class at **47.28%**, and 3rd Class at **24.24%**—nearly a 2.6× gap between 1st and 3rd class.
 3. **Gender Effect (Q3):** Women had a much higher survival rate (**74.20%**) than men (**18.89%**), reflecting the *"women and children first"* evacuation protocol.
 4. **Age Relationship (Q4):** Children (0–12) had the highest survival rate (**57.97%**), while Seniors (60+) had the lowest (**22.73%**).
 5. **Ticket Fare Relationship (Q5):** Survivors paid over double the median fare (**£26.00** vs. **£10.50**).
 6. **Family Travel (Q6):** Travelling with family improved survival (**50.56%** vs. **30.35%** alone), peaking for small families of 2–4 (**55.28%–72.41%**) and dropping sharply for families of 5+ (**0%–33.33%**).
 7. **Embarkation Port (Q7):** **Cherbourg** had the highest survival rate (**55.36%**), driven by its 50.60% 1st-class share.
 8. **Highest Average Fare by Class (Q8):** **1st Class** at **£84.15** (vs. £20.66 in 2nd and £13.68 in 3rd).
 9. **Age × Gender × Class Patterns (Q9):** 1st- and 2nd-class women almost all survived (**96.81%** and **92.11%**), 3rd-class men had the lowest survival (**13.54%**), and surviving males in 2nd/3rd class skewed noticeably younger (young boys).
10. **Most Important Survival Factors (Q10):** **Gender (`Sex_Female`: +0.543)**, **Passenger Class (`Pclass`: -0.338)**, **Cabin Presence (`Has_Cabin`: +0.317)**, **Ticket Fare (`Fare`: +0.257)**, and **Solo vs. Family Status (`IsAlone`: -0.203)**.

## 14. Final Conclusion & Machine Learning Readiness

Survival on the Titanic was strongly structured by gender, socioeconomic class, age, and family size rather than chance. After resolving heavy missingness in `Cabin` (77.10%), moderate missingness in `Age` (19.87%), minor missingness in `Embarked` (0.22%), extreme right-skewness in `Fare`, and unstructured text identifiers, `df_clean.csv` is ready for supervised binary classification:

* **Recommended Models:** Logistic Regression (interpretable baseline), Decision Trees, Random Forest, and Gradient Boosting / XGBoost (strong at non-linear interactions like `Pclass × Sex` and `FamilySize`).
* **Next Steps:** One-hot encode categorical columns (`Sex`, `Embarked`, `Deck`, `AgeGroup`), scale numerical features (`Age`, `Fare_Capped`) for linear/distance models, and evaluate with **Accuracy, Precision, Recall, F1-Score, and ROC-AUC** using stratified k-fold cross-validation.
