# Credit Risk Modeling Project

This project implements a complete credit‑risk modeling pipeline using machine learning.  It is intended to mirror a real‑world data science workflow: from generating or acquiring the data, through feature engineering and class‑imbalance handling, to modelling, evaluation, calibration and visualisation.  A synthetic dataset of 100 000 borrower records is created because public credit‑risk datasets large enough for this demonstration are difficult to obtain without licensing restrictions.  The synthetic data emulates common borrower characteristics such as age, income, loan amount, interest rate, debt‑to‑income ratio, credit history and inquiries, and categories such as home ownership and loan grade.

## Dataset

The dataset simulates 100 000 loan applications.  Each record contains demographic and financial features such as:

* **Age** (years) – uniformly sampled from 21 to 74.
* **Annual Income** – Gamma distributed to approximate a skewed income distribution.
* **Loan Amount** – Gamma distributed between roughly \$1 000 and \$50 000.
* **Interest Rate** (decimal) – uniformly sampled between 5 % and 30 %.
* **Loan Term** – discrete values of 12, 24, 36, 48 or 60 months.
* **Years of Employment** – integer from 0 to 20.
* **Home Ownership** – categorical: rent, own, mortgage or other.
* **Credit History Length** (years) – integer from 1 to 30.
* **Debt‑to‑Income Ratio (DTI)** – truncated normal distribution between 0 % and 60 %.
* **Number of Open Credit Lines** – Poisson distributed.
* **Number of Total Credit Lines** – derived from open credit lines.
* **Number of Delinquencies in Past 2 Years**, **Number of Derogatory Records** and **Number of Inquiries in Past 6 Months** – Poisson distributed counts.
* **Revolving Balance** – Gamma distributed to simulate outstanding credit balances.
* **Revolving Utilisation Rate** – Beta distributed between 0 and 1.
* **Grade** – categorical loan grade from A to G.

The target variable (**default**) is created by combining risk drivers (high loan‑to‑income ratio, high DTI, high delinquency counts, high utilisation, long term) with a logistic transformation.  A global intercept ensures that roughly 20 % of loans default.  Although synthetic, the feature distributions and relations mirror those seen in real credit‑risk data: high interest rates and DTI ratios drive up default probabilities while long employment histories and longer credit histories lower them.  The features and rationale behind them follow common credit‑risk practices described in industry guidelines【672718560072461†L72-L82】.

The dataset is saved as `credit_risk_dataset.csv` in the `data` directory.

## Modelling pipeline

The modelling workflow follows best‑practice steps for credit‑risk modelling:

1. **Feature Engineering** – The raw features are pre‑processed: categorical variables are one‑hot encoded; a derived feature `loan_income_ratio` is computed by dividing loan amount by annual income; numerical features are scaled for the logistic regression.

2. **Class Imbalance Handling** – Defaults comprise roughly two‑thirds of the synthetic data.  To prevent models from being overly biased toward the majority class (non‑defaults), the script manually up‑samples the minority class in the training set using a simple resampling approach.  For each model, class weights or the `scale_pos_weight` parameter further address imbalance.

3. **Models** – Three types of classifiers are trained and compared:
   * **Logistic Regression** – a linear model commonly used for credit scoring because it produces interpretable coefficients and log‑odds scores【672718560072461†L72-L82】.
   * **Random Forest** – an ensemble of decision trees that captures nonlinear interactions and generally performs well on tabular data【672718560072461†L170-L182】.
   * **Gradient Boosted Trees** – implemented via XGBoost, a powerful boosting technique for tabular datasets【672718560072461†L90-L97】.  Gradient boosting sequentially fits shallow trees to residuals, improving accuracy without overfitting.

4. **Cross‑Validation and Evaluation** – The data is split into stratified training and test sets.  Within the training data, three‑fold stratified cross‑validation assesses generalisation performance and tunes the models’ hyper‑parameters.  After cross‑validation, each model is fit on the balanced training data and evaluated on the original test set.  Performance metrics include accuracy, recall, precision, F1‑score and ROC‑AUC.  Confusion matrices and calibration curves help assess discrimination and probability calibration.  High recall for the default class is emphasised because missed defaults carry high cost.

5. **Calibration** – CalibratedClassifierCV wraps the random forest and XGBoost models to improve probability estimates.  Reliability plots (calibration curves) illustrate how well predicted probabilities align with observed default rates.

6. **Visualisations** – The project produces several plots: a correlation heatmap of numeric features; ROC curves for each model; confusion matrices; feature importance charts for tree‑based models; and calibration (reliability) plots.

## Results

The models’ test‑set performance on the synthetic data is summarised below.  The cross‑validated accuracies reported here are the mean ± standard deviation across three folds on the balanced training set, while the test metrics are computed on the original, imbalanced test set.

| Model (pipeline)          | Cross‑val accuracy | Test accuracy | Recall (default) | Precision (default) | F1‑score | ROC‑AUC |
|---------------------------|-------------------:|-------------:|-----------------:|--------------------:|---------:|--------:|
| **Logistic Regression**   | 0.9315 ± 0.0004    | 0.9305       | 0.926           | 0.971              | 0.948    | 0.984   |
| **Random Forest**         | 0.9593 ± 0.0002    | 0.93135      | 0.948           | 0.952              | 0.950    | 0.980   |
| **XGBoost (Grad Boost)** | 0.9297 ± 0.0003    | 0.9112       | 0.886           | 0.982              | 0.932    | 0.983   |

The random forest achieves the highest cross‑validated accuracy, while logistic regression and XGBoost perform slightly lower.  On the held‑out test set, the models deliver accuracies between 91 % and 93 % with strong recall and precision for the default class.  Logistic regression remains an interpretable baseline, whereas tree‑based models capture nonlinear interactions and yield comparable or better recall.  Calibration curves show that probability estimates are reasonably calibrated, particularly after applying `CalibratedClassifierCV`.

## Directory structure

```
credit_risk_project/
├── data/
│   └── credit_risk_dataset.csv        # synthetic dataset
├── results/
│   ├── correlation_heatmap.png        # heatmap of numerical feature correlations
│   ├── confusion_matrix_logisticregression.png # confusion matrix for logistic regression
│   ├── confusion_matrix_randomforest.png        # confusion matrix for random forest
│   ├── confusion_matrix_xgboost.png       # confusion matrix for XGBoost
│   ├── roc_curves.png                 # ROC curves for all models
│   ├── calibration_curves.png         # calibration curves for all models
│   ├── feature_importances_rf.png     # feature importances from random forest
│   └── feature_importances_xgb.png    # feature importances from XGBoost
├── src/
│   └── credit_risk_modeling.py        # script to generate data, train models, evaluate and save plots
└── README.md                          # project description (this file)
```

The code is organised so that running `src/credit_risk_modeling.py` will regenerate the dataset and all outputs in the `results` folder.  The script contains extensive comments explaining each step of the pipeline.

## How to run

1. Install dependencies listed in `requirements.txt` using `pip install -r requirements.txt`.
2. Navigate to the `credit_risk_project` directory.
3. Run `python src/credit_risk_modeling.py`.

The results and visualisations will appear in the `results` directory.  You can adjust the random seed and feature distributions in the script to explore different scenarios.

## References

* Risk Practitioner Handbook: *2. Models* section.  It notes that logistic regression is a common baseline for credit scoring and describes how tree‑based methods like random forest and gradient boosting offer improved performance on tabular credit‑risk data【672718560072461†L72-L82】【672718560072461†L170-L182】【672718560072461†L90-L97】.
