"""
Model Training Module for Uranium Prospectivity Prediction

Trains and evaluates machine learning models for predicting uranium deposit locations.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
from datetime import datetime

# Machine Learning
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (classification_report, confusion_matrix,
                            roc_auc_score, roc_curve, precision_recall_curve,
                            f1_score, accuracy_score)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')


class UraniumProspectivityModel:
    """
    Manages training and evaluation of uranium prospectivity models.
    """

    def __init__(self, output_dir: str = 'models/uranium'):
        """
        Initialize the model trainer.

        Args:
            output_dir: Directory to save trained models
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None

    def prepare_data(self, X: pd.DataFrame, y: pd.Series,
                    test_size: float = 0.25, random_state: int = 42):
        """
        Split data into training and testing sets.

        Args:
            X: Feature matrix
            y: Target vector
            test_size: Proportion of data for testing
            random_state: Random state for reproducibility

        Returns:
            Split datasets
        """
        print(f"\n📊 Splitting data (test size: {test_size})...")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        print(f"   Training set: {len(X_train)} samples")
        print(f"   Testing set: {len(X_test)} samples")
        print(f"   Positive class distribution:")
        print(f"      Train: {y_train.sum()}/{len(y_train)} ({y_train.mean():.1%})")
        print(f"      Test: {y_test.sum()}/{len(y_test)} ({y_test.mean():.1%})")

        return X_train, X_test, y_train, y_test

    def handle_class_imbalance(self, X_train: pd.DataFrame, y_train: pd.Series,
                              method: str = 'smote') -> tuple:
        """
        Handle class imbalance in training data.

        Args:
            X_train: Training features
            y_train: Training labels
            method: Method to handle imbalance ('smote', 'undersample', 'none')

        Returns:
            Balanced training data
        """
        print(f"\n⚖️  Handling class imbalance (method: {method})...")

        if method == 'smote':
            # SMOTE oversampling
            smote = SMOTE(random_state=42)
            X_balanced, y_balanced = smote.fit_resample(X_train, y_train)

        elif method == 'undersample':
            # Random undersampling
            rus = RandomUnderSampler(random_state=42)
            X_balanced, y_balanced = rus.fit_resample(X_train, y_train)

        else:
            # No balancing
            X_balanced, y_balanced = X_train, y_train

        print(f"   Original: {len(X_train)} samples ({y_train.sum()} positive)")
        print(f"   Balanced: {len(X_balanced)} samples ({y_balanced.sum()} positive)")

        return X_balanced, y_balanced

    def train_random_forest(self, X_train: pd.DataFrame, y_train: pd.Series,
                           n_estimators: int = 100, random_state: int = 42):
        """Train Random Forest model."""
        print(f"\n🌳 Training Random Forest (n_estimators={n_estimators})...")

        model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            class_weight='balanced',
            n_jobs=-1
        )

        model.fit(X_train, y_train)
        self.models['RandomForest'] = model

        print(f"   ✅ Random Forest trained successfully")

        return model

    def train_xgboost(self, X_train: pd.DataFrame, y_train: pd.Series,
                     n_estimators: int = 100, random_state: int = 42):
        """Train XGBoost model."""
        print(f"\n🚀 Training XGBoost (n_estimators={n_estimators})...")

        model = XGBClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            scale_pos_weight=len(y_train) / y_train.sum(),  # Handle class imbalance
            n_jobs=-1
        )

        model.fit(X_train, y_train)
        self.models['XGBoost'] = model

        print(f"   ✅ XGBoost trained successfully")

        return model

    def train_lightgbm(self, X_train: pd.DataFrame, y_train: pd.Series,
                      n_estimators: int = 100, random_state: int = 42):
        """Train LightGBM model."""
        print(f"\n💡 Training LightGBM (n_estimators={n_estimators})...")

        model = LGBMClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            class_weight='balanced',
            n_jobs=-1,
            verbose=-1  # Suppress output
        )

        model.fit(X_train, y_train)
        self.models['LightGBM'] = model

        print(f"   ✅ LightGBM trained successfully")

        return model

    def evaluate_model(self, model, model_name: str,
                      X_test: pd.DataFrame, y_test: pd.Series):
        """
        Evaluate a trained model.

        Args:
            model: Trained model
            model_name: Name of the model
            X_test: Test features
            y_test: Test labels
        """
        print(f"\n📈 Evaluating {model_name}...")

        # Predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]

        # Metrics
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba)

        # Store results
        self.results[model_name] = {
            'accuracy': accuracy,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'y_true': y_test,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }

        print(f"   Accuracy: {accuracy:.4f}")
        print(f"   F1 Score: {f1:.4f}")
        print(f"   ROC-AUC: {roc_auc:.4f}")

        # Classification report
        print("\n   Classification Report:")
        report = classification_report(y_test, y_pred, target_names=['No Uranium', 'Uranium'])
        print(report)

        return self.results[model_name]

    def compare_models(self, save_path: str = None):
        """
        Compare all trained models.

        Args:
            save_path: Path to save comparison plot
        """
        if not self.results:
            print("❌ No models to compare")
            return

        print("\n" + "="*60)
        print("MODEL COMPARISON")
        print("="*60)

        # Create comparison DataFrame
        comparison_data = []
        for model_name, results in self.results.items():
            comparison_data.append({
                'Model': model_name,
                'Accuracy': results['accuracy'],
                'F1 Score': results['f1_score'],
                'ROC-AUC': results['roc_auc']
            })

        comparison_df = pd.DataFrame(comparison_data)
        print(comparison_df.to_string(index=False))

        # Find best model
        self.best_model_name = comparison_df.loc[comparison_df['F1 Score'].idxmax(), 'Model']
        self.best_model = self.models[self.best_model_name]

        print(f"\n🏆 Best Model: {self.best_model_name} (F1: {comparison_df.loc[comparison_df['Model'] == self.best_model_name, 'F1 Score'].values[0]:.4f})")

        # Create comparison plot
        if save_path:
            plt.figure(figsize=(12, 6))

            # Bar plot
            x = np.arange(len(comparison_df))
            width = 0.25

            plt.bar(x - width, comparison_df['Accuracy'], width, label='Accuracy', alpha=0.8)
            plt.bar(x, comparison_df['F1 Score'], width, label='F1 Score', alpha=0.8)
            plt.bar(x + width, comparison_df['ROC-AUC'], width, label='ROC-AUC', alpha=0.8)

            plt.xlabel('Model')
            plt.ylabel('Score')
            plt.title('Uranium Prospectivity Model Comparison')
            plt.xticks(x, comparison_df['Model'])
            plt.legend()
            plt.ylim(0, 1)
            plt.grid(True, alpha=0.3)

            plt.tight_layout()
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"   📊 Comparison plot saved to {save_path}")

        plt.close('all')
        return comparison_df

    def plot_roc_curves(self, X_test: pd.DataFrame, y_test: pd.Series,
                       save_path: str = None):
        """
        Plot ROC curves for all models.

        Args:
            X_test: Test features
            y_test: Test labels
            save_path: Path to save plot
        """
        if not self.results:
            print("❌ No models to plot ROC curves for")
            return

        plt.figure(figsize=(10, 8))

        for model_name, results in self.results.items():
            fpr, tpr, _ = roc_curve(results['y_true'], results['y_pred_proba'])
            plt.plot(fpr, tpr, label=f'{model_name} (AUC = {results["roc_auc"]:.3f})')

        plt.plot([0, 1], [0, 1], 'k--', label='Random')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves - Uranium Prospectivity Models')
        plt.legend()
        plt.grid(True, alpha=0.3)

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"   📈 ROC curves saved to {save_path}")

        plt.close('all')

    def plot_feature_importance(self, model, feature_names: list,
                               model_name: str, top_n: int = 15,
                               save_path: str = None):
        """
        Plot feature importance for tree-based models.

        Args:
            model: Trained model
            feature_names: List of feature names
            model_name: Name of the model
            top_n: Number of top features to show
            save_path: Path to save plot
        """
        if not hasattr(model, 'feature_importances_'):
            print(f"❌ {model_name} doesn't support feature importance")
            return

        print(f"\n🔍 Analyzing {model_name} feature importance...")

        # Get feature importance
        importance = model.feature_importances_

        # Create DataFrame
        feat_imp_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)

        # Plot top features
        plt.figure(figsize=(12, 8))
        top_features = feat_imp_df.head(top_n)

        sns.barplot(data=top_features, x='importance', y='feature')
        plt.title(f'Top {top_n} Feature Importance - {model_name} (Uranium Prospectivity)')
        plt.xlabel('Importance')
        plt.ylabel('Feature')
        plt.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"   📊 Feature importance saved to {save_path}")

        plt.close('all')

        # Print top features
        print("   Top uranium-relevant features:")
        uranium_features = [f for f in top_features['feature'].values
                           if any(x in f for x in ['uranium', 'dyke', 'calcrete', 'granite', 'favorability', 'U_', 'Th_'])]
        for i, feat in enumerate(uranium_features[:5], 1):
            imp = top_features[top_features['feature'] == feat]['importance'].values[0]
            print(f"      {i}. {feat}: {imp:.4f}")

    def save_model(self, model_name: str = None) -> Path:
        """
        Save the best model to disk.

        Args:
            model_name: Name of model to save (default: best model)

        Returns:
            Path to saved model
        """
        if model_name is None:
            model_name = self.best_model_name
            model = self.best_model
        else:
            model = self.models[model_name]

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"uranium_prospectivity_{model_name}_{timestamp}.joblib"
        model_path = self.output_dir / filename

        joblib.dump(model, model_path)

        print(f"\n💾 Model saved: {model_path}")

        return model_path

    def cross_validate(self, model, X: pd.DataFrame, y: pd.Series,
                      cv: int = 5, scoring: str = 'f1'):
        """
        Perform cross-validation on a model.

        Args:
            model: Model to cross-validate
            X: Feature matrix
            y: Target vector
            cv: Number of cross-validation folds
            scoring: Scoring metric

        Returns:
            Cross-validation scores
        """
        print(f"\n🔄 Cross-validating model (CV={cv}, scoring={scoring})...")

        cv_scores = cross_val_score(
            model, X, y,
            cv=StratifiedKFold(n_splits=cv, shuffle=True, random_state=42),
            scoring=scoring,
            n_jobs=-1
        )

        print(f"   CV Scores: {cv_scores}")
        print(f"   Mean {scoring}: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

        return cv_scores


if __name__ == '__main__':
    print("Uranium prospectivity model training module ready!")