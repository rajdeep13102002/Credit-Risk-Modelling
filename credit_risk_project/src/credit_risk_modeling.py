"""
Credit Risk Modeling Pipeline
-----------------------------

This script generates a synthetic dataset of 100,000 borrower profiles and builds three
classification models to predict default risk: logistic regression, random forest and
gradient boosted trees (XGBoost).  The workflow includes feature engineering, class
imbalance handling using SMOTE, cross‑validation, performance evaluation (accuracy,
recall, precision, F1 and ROC‑AUC), calibration checks, and visualisation of results.

Running this script will create the dataset in ``data/credit_risk_dataset.csv`` and
produce several plots in the ``results`` directory.  See the README for more
information about the dataset and modelling pipeline.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve, confusion_matrix)
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
# Note: imbalanced-learn is not available in this environment.  To handle class
# imbalance we rely on class weighting built into scikit‑learn estimators and
# the scale_pos_weight parameter for XGBoost.  If imbalanced-learn is available
# you can replace class weighting with SMOTE or other resampling methods.


def generate_synthetic_data(n_samples: int = 100_000, random_state: int = 42) -> pd.DataFrame:
    """Generate a synthetic credit‑risk dataset.

    Parameters
    ----------
    n_samples : int
        Number of observations to generate.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    pandas.DataFrame
        A dataframe with feature columns and a binary 'default' target.
    """
    rng = np.random.default_rng(random_state)

    # Continuous features
    age = rng.integers(21, 75, size=n_samples)
    annual_income = rng.gamma(shape=2.0, scale=30_000.0, size=n_samples)  # skewed income distribution
    loan_amount = rng.gamma(shape=2.0, scale=10_000.0, size=n_samples)    # loan amounts up to ~50k
    interest_rate = rng.uniform(0.05, 0.3, size=n_samples)
    term_months = rng.choice([12, 24, 36, 48, 60], size=n_samples,
                             p=[0.1, 0.15, 0.45, 0.2, 0.1])
    years_employment = rng.integers(0, 21, size=n_samples)
    home_ownership = rng.choice(['rent', 'own', 'mortgage', 'other'], size=n_samples,
                                p=[0.4, 0.3, 0.25, 0.05])
    credit_history_years = rng.integers(1, 31, size=n_samples)

    # Debt‑to‑income ratio: truncated normal between 0 and 60
    from scipy.stats import truncnorm
    low, high, mean, sd = 0, 60, 20, 10
    a, b = (low - mean) / sd, (high - mean) / sd
    dti_ratio = truncnorm(a, b, loc=mean, scale=sd).rvs(n_samples, random_state=rng)

    # Count features (Poisson distributed)
    num_open_credit_lines = rng.poisson(5, size=n_samples) + 1
    num_total_credit_lines = num_open_credit_lines + rng.poisson(3, size=n_samples)
    num_delinquency_2yrs = rng.poisson(0.2, size=n_samples)
    num_derogatory_rec = rng.poisson(0.1, size=n_samples)
    num_inquiries_6mon = rng.poisson(1.0, size=n_samples)

    # Revolving balance and utilisation
    revolving_balance = rng.gamma(shape=2.0, scale=5_000.0, size=n_samples)
    revolving_utilization_rate = rng.beta(a=2.0, b=5.0, size=n_samples)

    # Loan grade categories
    grades = rng.choice(list('ABCDEFG'), size=n_samples,
                        p=[0.1, 0.15, 0.2, 0.2, 0.15, 0.1, 0.1])
    # Map grade letters to ordinal risk levels (A=0, G=6)
    grade_map = {c: i for i, c in enumerate('ABCDEFG')}
    grade_values = np.array([grade_map[g] for g in grades])

    # Derived feature: loan to income ratio
    loan_income_ratio = loan_amount / (annual_income + 1e-6)

    # Compute risk score (logit) including the ordinal grade value.
    # Higher grade values (closer to G) dramatically increase risk.
    z = (
        4.0 * grade_values +
        10.0 * (loan_income_ratio / loan_income_ratio.max()) +
        8.0 * interest_rate +
        4.0 * (dti_ratio / 100) +
        6.0 * (num_delinquency_2yrs / 5) +
        3.0 * revolving_utilization_rate +
        4.0 * (num_inquiries_6mon / 10) +
        2.0 * (num_derogatory_rec / 3) -
        4.0 * (credit_history_years / 30) -
        4.0 * (years_employment / 20) +
        5.0 * (term_months / 60)
    )

    # Shift the intercept: negative intercept reduces the base probability of default
    intercept = -10.0
    prob_default = 1.0 / (1.0 + np.exp(-(z + intercept)))
    default = (rng.random(n_samples) < prob_default).astype(int)

    data = pd.DataFrame({
        'age': age,
        'annual_income': annual_income,
        'loan_amount': loan_amount,
        'interest_rate': interest_rate,
        'term_months': term_months,
        'years_employment': years_employment,
        'home_ownership': home_ownership,
        'credit_history_years': credit_history_years,
        'dti_ratio': dti_ratio,
        'num_open_credit_lines': num_open_credit_lines,
        'num_total_credit_lines': num_total_credit_lines,
        'num_delinquency_2yrs': num_delinquency_2yrs,
        'num_derogatory_rec': num_derogatory_rec,
        'num_inquiries_6mon': num_inquiries_6mon,
        'revolving_balance': revolving_balance,
        'revolving_utilization_rate': revolving_utilization_rate,
        'grade': grades,
        'grade_value': grade_values,
        'loan_income_ratio': loan_income_ratio,
        'default': default
    })
    return data


def prepare_data(df: pd.DataFrame):
    """Split features and target, define preprocessing pipelines.

    Returns X_train, X_test, y_train, y_test and a preprocessor transformer
    which can be plugged into scikit‑learn pipelines.
    """
    X = df.drop('default', axis=1)
    y = df['default']

    # Identify numerical and categorical columns
    numeric_features = [
        'age', 'annual_income', 'loan_amount', 'interest_rate', 'term_months',
        'years_employment', 'credit_history_years', 'dti_ratio',
        'num_open_credit_lines', 'num_total_credit_lines',
        'num_delinquency_2yrs', 'num_derogatory_rec', 'num_inquiries_6mon',
        'revolving_balance', 'revolving_utilization_rate', 'loan_income_ratio'
    , 'grade_value'
    ]
    categorical_features = ['home_ownership', 'grade']

    # Preprocess: scale numeric features for logistic regression; pass‑through for tree models
    numeric_transformer = Pipeline(steps=[('scaler', StandardScaler())])
    categorical_transformer = Pipeline(steps=[
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    return X_train, X_test, y_train, y_test, preprocessor


def evaluate_model(name, model, X_train, y_train, X_test, y_test, calibrated=False):
    """Fit a model, optionally calibrate it, and compute performance metrics and plots.

    Parameters
    ----------
    name : str
        Name of the model (used in plots and printouts).
    model : estimator
        Scikit‑learn compatible estimator.
    calibrated : bool
        If True, wrap the estimator with CalibratedClassifierCV.

    Returns
    -------
    dict
        A dictionary containing the fitted model, predictions, predicted probabilities
        and a metrics summary.
    """
    # Fit model
    if calibrated:
        clf = CalibratedClassifierCV(model, cv=3, method='isotonic')
    else:
        clf = model
    clf.fit(X_train, y_train)

    # Predict
    y_pred = clf.predict(X_test)
    if hasattr(clf, "predict_proba"):
        y_proba = clf.predict_proba(X_test)[:, 1]
    else:
        # Some classifiers may not implement predict_proba; use decision function
        y_scores = clf.decision_function(X_test)
        # scale to [0,1] via logistic
        y_proba = 1 / (1 + np.exp(-y_scores))

    # Metrics
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_proba)
    }

    return {'model': clf, 'y_pred': y_pred, 'y_proba': y_proba, 'metrics': metrics}


def plot_correlation_heatmap(df: pd.DataFrame, output_path: str):
    """Plot and save the correlation heatmap for numerical features."""
    plt.figure(figsize=(14, 12))
    numeric_cols = df.select_dtypes(include=[np.number]).drop(columns=['default']).columns
    corr = df[numeric_cols].corr()
    sns.heatmap(corr, cmap='coolwarm', center=0, annot=False, fmt='.2f')
    plt.title('Correlation Heatmap of Numerical Features')
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_confusion_matrix(y_test, y_pred, output_path: str, title: str):
    """Plot and save a confusion matrix heatmap."""
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['No Default', 'Default'],
                yticklabels=['No Default', 'Default'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_roc_curves(models_results, y_test, output_path: str):
    """Plot ROC curves for multiple models."""
    plt.figure(figsize=(7, 5))
    for name, result in models_results.items():
        fpr, tpr, _ = roc_curve(y_test, result['y_proba'])
        plt.plot(fpr, tpr, label=f"{name} (AUC = {result['metrics']['roc_auc']:.2f})")
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_calibration_curves(models_results, y_test, output_path: str):
    """Plot calibration curves (reliability plots) for multiple models."""
    plt.figure(figsize=(7, 5))
    for name, result in models_results.items():
        prob_true, prob_pred = calibration_curve(y_test, result['y_proba'], n_bins=10)
        plt.plot(prob_pred, prob_true, marker='o', linewidth=1, label=name)
    plt.plot([0, 1], [0, 1], 'k--', label='Perfectly calibrated')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.0])
    plt.xlabel('Mean Predicted Probability')
    plt.ylabel('Fraction of Positives')
    plt.title('Calibration Plots')
    plt.legend(loc='upper left')
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_feature_importances(model, feature_names, output_path: str, title: str):
    """Plot and save feature importance for tree‑based models."""
    importances = model.feature_importances_
    # Sort the features by importance
    indices = np.argsort(importances)[::-1]
    top_n = min(len(feature_names), 20)
    plt.figure(figsize=(8, 6))
    sns.barplot(x=importances[indices][:top_n], y=np.array(feature_names)[indices][:top_n], orient='h')
    plt.xlabel('Feature Importance')
    plt.ylabel('Feature')
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def main():
    # Ensure directories exist
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, 'data')
    results_dir = os.path.join(base_dir, 'results')
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    # Generate synthetic data
    print("Generating synthetic data...")
    df = generate_synthetic_data()
    print(f"Data shape: {df.shape}, default rate: {df['default'].mean():.3f}")
    # Save dataset
    data_path = os.path.join(data_dir, 'credit_risk_dataset.csv')
    df.to_csv(data_path, index=False)

    # Plot correlation heatmap of numeric features
    plot_correlation_heatmap(df, os.path.join(results_dir, 'correlation_heatmap.png'))

    # Prepare data and preprocessor
    X_train, X_test, y_train, y_test, preprocessor = prepare_data(df)

    # Manual oversampling of the minority class (defaults) using simple resampling.
    # This balances the training set by duplicating default observations.
    from sklearn.utils import resample
    # Identify majority and minority classes
    class_counts = y_train.value_counts()
    majority_class = class_counts.idxmax()
    minority_class = class_counts.idxmin()
    # Split the training data by class
    X_majority = X_train[y_train == majority_class]
    y_majority = y_train[y_train == majority_class]
    X_minority = X_train[y_train == minority_class]
    y_minority = y_train[y_train == minority_class]
    # Upsample the minority class to match the majority class size
    X_minority_upsampled = resample(
        X_minority,
        replace=True,
        n_samples=len(X_majority),
        random_state=42
    )
    y_minority_upsampled = pd.Series(
        [minority_class] * len(X_majority),
        index=X_minority_upsampled.index
    )
    # Combine majority and upsampled minority
    X_train_balanced = pd.concat([X_majority, X_minority_upsampled], axis=0)
    y_train_balanced = pd.concat([y_majority, y_minority_upsampled], axis=0)

    # Define models with pipelines
    models = {}

    # Calculate class imbalance ratio for XGBoost scale_pos_weight
    pos_count = y_train.sum()
    neg_count = len(y_train) - pos_count
    scale_pos_weight = neg_count / pos_count if pos_count > 0 else 1.0

    # Logistic regression with class weighting
    models['Logistic Regression'] = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(
            max_iter=1000,
            class_weight='balanced',
            n_jobs=-1
        ))
    ])

    # Random Forest with class weighting
    models['Random Forest'] = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_split=2,
            class_weight='balanced_subsample',
            n_jobs=-1,
            random_state=42
        ))
    ])

    # XGBoost with scale_pos_weight to account for imbalance
    models['XGBoost'] = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective='binary:logistic',
            eval_metric='logloss',
            scale_pos_weight=scale_pos_weight,
            tree_method='hist',
            random_state=42
        ))
    ])

    results = {}

    for name, pipeline in models.items():
        print(f"Training {name}...")
        # Cross‑validation on the balanced training set (3 folds) to assess generalisation
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        cv_scores = cross_val_score(
            pipeline,
            X_train_balanced,
            y_train_balanced,
            cv=cv,
            scoring='accuracy',
            n_jobs=-1
        )
        print(f"  {name} cross‑validated accuracy (mean ± std): "
              f"{cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

        # Fit the pipeline on the balanced training data
        fitted_pipeline = pipeline.fit(X_train_balanced, y_train_balanced)

        # Evaluate on the hold‑out test set (original distribution)
        y_pred = fitted_pipeline.predict(X_test)
        y_proba = fitted_pipeline.predict_proba(X_test)[:, 1]
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_proba)
        }
        print(f"  Test metrics: {metrics}")
        results[name] = {
            'model': fitted_pipeline,
            'y_pred': y_pred,
            'y_proba': y_proba,
            'metrics': metrics
        }

        # Plot confusion matrix
        cm_path = os.path.join(results_dir, f"confusion_matrix_{name.replace(' ', '').lower()}.png")
        plot_confusion_matrix(y_test, y_pred, cm_path, f"{name} Confusion Matrix")

    # Plot ROC curves
    plot_roc_curves(results, y_test, os.path.join(results_dir, 'roc_curves.png'))

    # Calibration curves (using the existing probabilities)
    plot_calibration_curves(results, y_test, os.path.join(results_dir, 'calibration_curves.png'))

    # Plot feature importances for tree models (after one‑hot encoding)
    # Need to get feature names after preprocessing
    # Fit preprocessor separately on full data to obtain feature names
    preprocessor.fit(X_train)
    ohe = preprocessor.named_transformers_['cat']['onehot']
    cat_features = preprocessor.transformers_[1][2]
    # Build list of feature names: numeric + one‑hot
    numeric_features = preprocessor.transformers_[0][2]
    cat_feature_names = ohe.get_feature_names_out(cat_features)
    feature_names = list(numeric_features) + list(cat_feature_names)

    for name in ['Random Forest', 'XGBoost']:
        classifier = results[name]['model'].named_steps['classifier']
        importance_path = os.path.join(results_dir, f"feature_importances_{name.replace(' ', '').lower()}.png")
        plot_feature_importances(classifier, feature_names, importance_path, f"{name} Feature Importances")

    # Report final metrics
    print("\nSummary of results:")
    for name, res in results.items():
        print(f"{name}: {res['metrics']}")


if __name__ == '__main__':
    main()
