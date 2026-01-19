"""
Main Execution Script for Uranium Prospectivity Prediction

This script runs the complete pipeline for uranium prediction using geological data:
1. Load uranium deposits and all geological features
2. Engineer features from geological data
3. Train models to predict uranium locations
4. Generate predictions and visualizations
"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

from uranium_data_loader import UraniumDataLoader
from uranium_feature_engineering import UraniumFeatureEngineer
from uranium_model_training import UraniumProspectivityModel
from uranium_prediction import UraniumProspectivityMapper

import pandas as pd
import geopandas as gpd
import warnings
warnings.filterwarnings('ignore')


def main():
    """
    Main execution pipeline for uranium prospectivity modeling.
    """

    print("="*70)
    print("URANIUM PROSPECTIVITY PREDICTION - NAMIBIA")
    print("="*70)

    # -------------------------------------------------------------------------
    # STEP 1: DATA LOADING AND PROCESSING
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("STEP 1: DATA LOADING AND PROCESSING")
    print("="*70)

    loader = UraniumDataLoader(data_dir='data')

    # Load uranium deposits (positive labels)
    uranium_deposits = loader.load_uranium_deposits()

    # Load all geological features
    geological_data = loader.load_all_geological_data()

    # Get study area bounds based on uranium deposits
    bounds = loader.get_study_area_bounds()

    # Create training grid
    grid_gdf = loader.create_training_grid(bounds, resolution=0.05)

    # Label training data (positive where uranium found, negative elsewhere)
    grid_gdf = loader.label_training_data(grid_gdf, uranium_deposits, buffer_distance=1000)

    print(f"\nTraining grid created: {len(grid_gdf)} cells")
    print(f"Uranium deposits: {len(uranium_deposits)}")
    print(f"Positive training cells: {grid_gdf['uranium_present'].sum()}")
    print(".1f")

    # -------------------------------------------------------------------------
    # STEP 2: FEATURE ENGINEERING
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("STEP 2: FEATURE ENGINEERING")
    print("="*70)

    engineer = UraniumFeatureEngineer()

    # Create features from all geological data
    grid_gdf, feature_names = engineer.create_all_features(
        grid_gdf,
        geological_data,
        uranium_deposits
    )

    # Save processed grid with features
    grid_gdf.to_csv('data/processed/uranium_grid_with_features.csv', index=False)
    print(f"\nFeatures saved to data/processed/uranium_grid_with_features.csv")
    print(f"Feature columns: {', '.join(feature_names[:5])}... ({len(feature_names)} total)")

    # -------------------------------------------------------------------------
    # STEP 3: MODEL TRAINING
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("STEP 3: MODEL TRAINING")
    print("="*70)

    # Prepare features and target
    X = grid_gdf[feature_names]
    y = grid_gdf['uranium_present']

    # Initialize trainer
    trainer = UraniumProspectivityModel(output_dir='models/uranium')

    # Split data
    X_train, X_test, y_train, y_test = trainer.prepare_data(X, y, test_size=0.25)

    # Handle class imbalance (uranium deposits are rare)
    X_train_balanced, y_train_balanced = trainer.handle_class_imbalance(
        X_train, y_train, method='smote'
    )

    # Train multiple models
    print("\nTraining models...")
    trainer.train_random_forest(X_train_balanced, y_train_balanced, n_estimators=100)
    trainer.train_xgboost(X_train_balanced, y_train_balanced, n_estimators=100)
    trainer.train_lightgbm(X_train_balanced, y_train_balanced, n_estimators=100)

    # Evaluate models
    print("\n" + "="*70)
    print("MODEL EVALUATION")
    print("="*70)

    for model_name, model in trainer.models.items():
        trainer.evaluate_model(model, model_name, X_test, y_test)

    # Compare models
    comparison = trainer.compare_models(save_path='outputs/reports/uranium_model_comparison.png')

    # Plot ROC curves
    trainer.plot_roc_curves(X_test, y_test, save_path='outputs/reports/uranium_roc_curves.png')

    # Plot feature importance for best model
    if trainer.best_model_name in ['RandomForest', 'XGBoost', 'LightGBM']:
        trainer.plot_feature_importance(
            trainer.best_model,
            feature_names,
            trainer.best_model_name,
            top_n=15,
            save_path=f'outputs/reports/uranium_feature_importance_{trainer.best_model_name}.png'
        )

    # Save best model
    model_path = trainer.save_model()

    # -------------------------------------------------------------------------
    # STEP 4: PREDICTION AND VISUALIZATION
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("STEP 4: PREDICTION AND VISUALIZATION")
    print("="*70)

    mapper = UraniumProspectivityMapper(model_path=str(model_path), output_dir='outputs/uranium')

    # Predict prospectivity for entire grid
    prospectivity_scores = mapper.predict_prospectivity(grid_gdf, feature_names)

    # Classify prospectivity
    prospectivity_classes = mapper.classify_prospectivity(prospectivity_scores)

    # Add to grid
    grid_gdf['prospectivity_score'] = prospectivity_scores
    grid_gdf['prospectivity_class'] = prospectivity_classes

    # Create static prospectivity map
    mapper.create_prospectivity_map(
        grid_gdf,
        prospectivity_scores,
        uranium_deposits,
        save_path='outputs/maps/uranium_prospectivity_map.png'
    )

    # Create interactive map
    mapper.create_interactive_map(
        grid_gdf,
        prospectivity_scores,
        prospectivity_classes,
        uranium_deposits,
        save_path='outputs/maps/interactive_uranium_prospectivity_map.html'
    )

    # Identify target areas
    targets = mapper.identify_target_areas(
        grid_gdf,
        prospectivity_scores,
        top_n=10,
        min_score=0.5
    )

    # Create target map
    mapper.create_target_map(
        grid_gdf,
        targets,
        uranium_deposits,
        save_path='outputs/maps/uranium_exploration_targets.png'
    )

    # Generate report
    mapper.generate_report(
        grid_gdf,
        prospectivity_scores,
        targets,
        save_path='outputs/reports/uranium_prospectivity_report.csv'
    )

    # Save predictions
    mapper.save_predictions(
        grid_gdf,
        prospectivity_scores,
        prospectivity_classes,
        filename='uranium_prospectivity_predictions.csv'
    )

    # Save targets
    targets.to_csv('outputs/predictions/uranium_exploration_targets.csv', index=False)
    print("\nExploration targets saved to outputs/predictions/uranium_exploration_targets.csv")

    # -------------------------------------------------------------------------
    # SUMMARY
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("PIPELINE COMPLETE!")
    print("="*70)
    print("\nOutputs generated:")
    print("  📊 Model comparison: outputs/reports/uranium_model_comparison.png")
    print("  📈 ROC curves: outputs/reports/uranium_roc_curves.png")
    print("  🗺️  Prospectivity map: outputs/maps/uranium_prospectivity_map.png")
    print("  🌐 Interactive map: outputs/maps/interactive_uranium_prospectivity_map.html")
    print("  🎯 Exploration targets: outputs/maps/uranium_exploration_targets.png")
    print("  📄 Predictions: outputs/predictions/uranium_prospectivity_predictions.csv")
    print("  📋 Report: outputs/reports/uranium_prospectivity_report.csv")
    print(f"  💾 Best model ({trainer.best_model_name}): {model_path}")
    print("\n" + "="*70)
    print(f"Best model: {trainer.best_model_name}")
    print(f"ROC-AUC Score: {trainer.results[trainer.best_model_name]['roc_auc']:.4f}")
    print(f"F1 Score: {trainer.results[trainer.best_model_name]['f1_score']:.4f}")
    print("="*70)

    print("\n✅ All steps completed successfully!")
    print("\nNext steps:")
    print("  1. Review the interactive map: outputs/maps/interactive_uranium_prospectivity_map.html")
    print("  2. Examine exploration targets: outputs/predictions/uranium_exploration_targets.csv")
    print("  3. Validate predictions with additional geological data")
    print("  4. Conduct field verification of high-priority targets")


if __name__ == '__main__':
    main()