import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except Exception as e:
    print(f"Warning: XGBoost could not be imported due to: {e}. Skipping XGBoost.")
    XGBOOST_AVAILABLE = False
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix
)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

import warnings
warnings.filterwarnings('ignore')

def load_and_validate_data(filepath='creditcard.csv'):
    print("Loading dataset...")
    if not os.path.exists(filepath):
        print(f"Error: '{filepath}' not found. Please download it from Kaggle and place it in the project root.")
        return None
    df = pd.read_csv(filepath)
    print("Dataset loaded successfully.")
    print(f"Total Transactions: {len(df)}")
    num_fraud = df['Class'].sum()
    print(f"Fraudulent Transactions: {num_fraud} ({(num_fraud / len(df)) * 100:.3f}%)")
    return df

def generate_eda_plots(df):
    print("Generating EDA plots...")
    plt.figure(figsize=(14, 6))
    
    # Class Distribution
    plt.subplot(1, 2, 1)
    ax = sns.countplot(x='Class', data=df, palette='viridis')
    plt.title('Class Distribution (0: Legit, 1: Fraud)')
    plt.yscale('log')
    for p in ax.patches:
        ax.annotate(f"{p.get_height()}", (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='bottom', fontsize=12)
    
    # Amount by class
    plt.subplot(1, 2, 2)
    sns.boxplot(x='Class', y='Amount', data=df, palette='viridis')
    plt.title('Transaction Amount by Class')
    plt.ylim(0, 1000) # Capping outliers for better visual representation
    
    plt.tight_layout()
    plt.savefig('eda_plots.png')
    plt.close()
    print("EDA plots saved to 'eda_plots.png'")

def preprocess_data(df):
    print("Preprocessing data...")
    df_processed = df.copy()
    
    scaler = StandardScaler()
    df_processed['Amount'] = scaler.fit_transform(df_processed[['Amount']])
    df_processed['Time'] = scaler.fit_transform(df_processed[['Time']])
    
    X = df_processed.drop('Class', axis=1)
    y = df_processed['Class']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    print(f"Train set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    return X_train, X_test, y_train, y_test, X.columns

def build_models():
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, C=1.0, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=None, random_state=42, n_jobs=-1)
    }
    if XGBOOST_AVAILABLE:
        models['XGBoost'] = XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=6, random_state=42, use_label_encoder=False, eval_metric='logloss')
    return models

def train_and_evaluate(X_train, X_test, y_train, y_test, models):
    results = {}
    
    # Prepare figure for evaluation plots (ROC, PR, and Confusion Matrices)
    # Using a 2x3 grid: Top row for ROC and PR curves, Bottom row for Confusion Matrices
    fig = plt.figure(figsize=(18, 12))
    ax_roc = plt.subplot2grid((2, 3), (0, 0), colspan=1)
    ax_pr = plt.subplot2grid((2, 3), (0, 1), colspan=2)
    ax_cm = [
        plt.subplot2grid((2, 3), (1, 0)),
        plt.subplot2grid((2, 3), (1, 1)),
        plt.subplot2grid((2, 3), (1, 2))
    ]
    
    for idx, (name, clf) in enumerate(models.items()):
        print(f"\n--- Training {name} ---")
        pipeline = ImbPipeline([
            ('smote', SMOTE(random_state=42)),
            ('classifier', clf)
        ])
        
        pipeline.fit(X_train, y_train)
        
        y_pred = pipeline.predict(X_test)
        
        # Use predict_proba for probabilities
        if hasattr(clf, "predict_proba"):
            y_proba = pipeline.predict_proba(X_test)[:, 1]
        else:
            y_proba = pipeline.decision_function(X_test)
            
        roc_auc = roc_auc_score(y_test, y_proba)
        pr_auc = average_precision_score(y_test, y_proba)
        
        results[name] = {
            'model': pipeline.named_steps['classifier'],
            'roc_auc': roc_auc,
            'pr_auc': pr_auc
        }
        
        print(f"{name} Results:")
        print(f"ROC-AUC: {roc_auc:.4f}")
        print(f"PR-AUC: {pr_auc:.4f}")
        print(classification_report(y_test, y_pred))
        
        # Plot ROC curve
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        ax_roc.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.4f})')
        
        # Plot PR curve
        precision, recall, _ = precision_recall_curve(y_test, y_proba)
        ax_pr.plot(recall, precision, label=f'{name} (AUC = {pr_auc:.4f})')
        
        # Plot Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm[idx], cbar=False)
        ax_cm[idx].set_title(f'{name} CF Matrix')
        ax_cm[idx].set_xlabel('Predicted Label')
        ax_cm[idx].set_ylabel('True Label')
        
    ax_roc.plot([0, 1], [0, 1], color='navy', linestyle='--')
    ax_roc.set_title('ROC Curves')
    ax_roc.set_xlabel('False Positive Rate')
    ax_roc.set_ylabel('True Positive Rate')
    ax_roc.legend(loc="lower right")
    
    ax_pr.set_title('Precision-Recall Curves')
    ax_pr.set_xlabel('Recall')
    ax_pr.set_ylabel('Precision')
    ax_pr.legend(loc="lower left")
    
    plt.tight_layout()
    plt.savefig('model_evaluation.png')
    plt.close()
    print("\nModel evaluation metrics plotted and saved to 'model_evaluation.png'")
    
    return results

def plot_feature_importance(rf_model, columns):
    print("Plotting top 15 Random Forest feature importances...")
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1][:15]
    top_features = [columns[i] for i in indices]
    top_importances = importances[indices]
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x=top_importances, y=top_features, palette='viridis')
    plt.title('Top 15 Feature Importances - Random Forest')
    plt.xlabel('Importance')
    plt.ylabel('Feature')
    plt.tight_layout()
    plt.savefig('feature_importance.png')
    plt.close()
    print("Feature importance plot saved to 'feature_importance.png'")

def main():
    df = load_and_validate_data()
    if df is None:
        return
    
    generate_eda_plots(df)
    X_train, X_test, y_train, y_test, columns = preprocess_data(df)
    
    models = build_models()
    results = train_and_evaluate(X_train, X_test, y_train, y_test, models)
    
    plot_feature_importance(results['Random Forest']['model'], columns)
    
    # Identify the best model based on PR-AUC
    best_model_name = max(results, key=lambda x: results[x]['pr_auc'])
    best_results = results[best_model_name]
    
    print("\n" + "="*50)
    print(f"Best Performing Model: {best_model_name}")
    print(f"Test PR-AUC:  {best_results['pr_auc']:.4f}")
    print(f"Test ROC-AUC: {best_results['roc_auc']:.4f}")
    print("="*50 + "\n")

if __name__ == "__main__":
    main()
