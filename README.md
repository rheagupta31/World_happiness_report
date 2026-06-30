# World Happiness Report — Happiness Score Prediction

A machine learning project that predicts national happiness scores using socioeconomic indicators from the World Happiness Report dataset. Six regression models are trained, evaluated, and compared, with **Extra Trees Regressor** delivering the best performance.

---

## Dataset

Data sourced from the World Happiness Report on Kaggle:

- **Primary dataset:** [World Happiness Report (UNSDSN)](https://www.kaggle.com/datasets/unsdsn/world-happiness)
- **Extended multi-year dataset:** [World Happiness Report 2024 (Yearly Updated)](https://www.kaggle.com/datasets/jainaru/world-happiness-report-2024-yearly-updated)

Download `train.csv` and `test.csv` and place them in the project root before running the notebook.

### Features

| Column | Description |
|--------|-------------|
| `country` | Country name |
| `year` | Year of report |
| `log_gdp_per_capita` | Log GDP per capita |
| `social_support` | Social support score |
| `life_expectancy` | Healthy life expectancy at birth |
| `freedom_choices` | Freedom to make life choices |
| `generosity` | Generosity score |
| `corruption` | Perceptions of corruption |
| `positive_affect` | Positive affect score |
| `negative_affect` | Negative affect score |
| `happiness` | **Target** — happiness/life ladder score |

---

## Project Structure

```
world-happiness-report/
├── World_Happiness_Report.ipynb   # Main notebook
├── train.csv                      # Training data (download from Kaggle)
├── test.csv                       # Test data (download from Kaggle)
├── Y_extra_trees_reg_predict.csv  # Sample predictions output
└── README.md
```

---

## Workflow

1. **Data Loading** — Load `train.csv` and `test.csv`
2. **Exploratory Data Analysis**
   - Distribution plots for all features (GDP, social support, life expectancy, freedom, generosity, corruption, affect scores)
   - Scatter plots of each feature vs. happiness score
   - Correlation heatmap
3. **Preprocessing**
   - Median imputation for missing values
   - One-hot encoding of the `country` column
   - Feature/target split; drop `ID` and `year` before modeling
4. **Model Training & Evaluation** — MSE compared on train and test splits
5. **Prediction** — Best model applied to held-out test set; results saved to CSV

---

## Models Compared

| Model | Notes |
|-------|-------|
| Linear Regression | Baseline |
| Ridge Regression | L2 regularization (α = 1.0) |
| Lasso Regression | L1 regularization (α = 1.0) |
| Random Forest | 100 estimators |
| **Extra Trees** ✅ | 100 estimators — **best performer** |
| XGBoost | 100 estimators |

The **Extra Trees Regressor** achieved the lowest test MSE and was used for final predictions.

---

## Requirements

```
pandas
numpy
scikit-learn
xgboost
seaborn
matplotlib
```

Install with:

```bash
pip install pandas numpy scikit-learn xgboost seaborn matplotlib
```

---

## Usage

1. Clone the repo and download the dataset from the Kaggle links above.
2. Place `train.csv` and `test.csv` in the project root.
3. Open and run `World_Happiness_Report.ipynb` top to bottom.
4. Predictions are saved to `Y_extra_trees_reg_predict.csv`.

---

## Key Findings

- **GDP per capita** and **social support** are the strongest predictors of happiness.
- **Extra Trees Regressor** outperformed all other models including XGBoost.
- Countries encode meaningful variance — one-hot encoding them improved model performance.

---

## Acknowledgements

Data originally published by the [Sustainable Development Solutions Network (SDSN)](https://www.unsdsn.org/) as part of the annual World Happiness Report.
