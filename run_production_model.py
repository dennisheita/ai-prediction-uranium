"""
PRODUCTION Gold Prospectivity Model for Namibia
Uses ALL available GeoJSON geological data

This is the complete, production-ready system.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent / 'src'))

from geojson_loader import NamibiaGeoJSONLoader
from enhanced_feature_engineering import EnhancedFeatureEngineer
from data_processing import DataProcessor
from model_training import GoldProspectivityModel
from prediction import ProspectivityMapper

import geopandas as gpd
import warnings
warnings.filterwarnings('ignore')


def main():
    """
    Complete production pipeline with all geological data.
    """
    
    print("="*80)
    print(" "*20 + "NAMIBIA GOLD PROSPECTIVITY MODEL")
    print(" "*25 + "Production Version 1.0")
    print("="*80)
    
    # ========================================================================
    # PHASE 1: LOAD ALL GEOLOGICAL DATA
    # ========================================================================
    print("\n" + "="*80)
    print("PHASE 1: LOADING GEOLOGICAL DATA")
    print("="*80)
    
    loader = NamibiaGeoJSONLoader(data_dir='data/raw')
    data = loader.load_all_data()
    
    # Get study area bounds
    bounds = loader.get_study_area_bounds(buffer_deg=1.0)
    
    # Check if we have the critical datasets
    if data['gold_deposits'] is None:
        print("\n❌ ERROR: Gold deposits file is required!")
        print("   Place 'gold_deposits.geojson' in data/raw/")
        return
    
    deposits_gdf = data['gold_deposits']
    
    # ========================================================================
    # PHASE 2: CREATE TRAINING GRID
    # ========================================================================
    print("\n" + "="*80)
    print("PHASE 2: CREATING TRAINING GRID")
    print("="*80)
    
    processor = DataProcessor(data_dir='data')
    
    # Create grid with appropriate resolution
    # Higher resolution = more detailed but slower
    resolution = 0.05  # degrees (~5km)
    print(f"\nCreating grid with {resolution}° resolution...")
    grid_gdf = processor.create_training_grid(bounds, resolution=resolution)
    print(f"✅ Created grid with {len(grid_gdf):,} points")
    
    # Label training data (areas near deposits = positive)
    buffer_distance = 2000  # 2km buffer around deposits
    print(f"\nLabeling training data ({buffer_distance}m buffer around deposits)...")
    grid_gdf = processor.label_training_data(grid_gdf, deposits_gdf, buffer_distance)
    
    # ========================================================================
    # PHASE 3: FEATURE ENGINEERING
    # ========================================================================
    print("\n" + "="*80)
    print("PHASE 3: COMPREHENSIVE FEATURE ENGINEERING")
    print("="*80)
    
    engineer = EnhancedFeatureEngineer()
    
    # Create ALL features from ALL available data
    grid_gdf, feature_names = engineer.create_all_features(grid_gdf, data)
    
    # Save grid with features
    output_path = 'data/processed/grid_with_all_features.csv'
    grid_gdf[['latitude', 'longitude', 'gold_present'] + feature_names].to_csv(
        output_path, index=False
    )
    print(f"\n💾 Features saved to: {output_path}")
    
    # ========================================================================
    # PHASE 4: MODEL TRAINING
    # ========================================================================
    print("\n" + "="*80)
    print("PHASE 4: MACHINE LEARNING MODEL TRAINING")
    print("="*80)
    
    # Prepare features and target
    X = grid_gdf[feature_names]
    y = grid_gdf['gold_present']
    
    # Initialize trainer
    trainer = GoldProspectivityModel(output_dir='models')
    
    # Split data
    print("\nSplitting data...")
    X_train, X_test, y_train, y_test = trainer.prepare_data(X, y, test_size=0.25)
    
    # Handle class imbalance with SMOTE
    print("\nHandling class imbalance...")
    X_train_balanced, y_train_balanced = trainer.handle_class_imbalance(
        X_train, y_train, method='smote'
    )
    
    # Train multiple models
    print("\n" + "-"*80)
    print("Training machine learning models...")
    print("-"*80)
    
    trainer.train_random_forest(X_train_balanced, y_train_balanced, n_estimators=200)
    trainer.train_xgboost(X_train_balanced, y_train_balanced, n_estimators=200)
    trainer.train_lightgbm(X_train_balanced, y_train_balanced, n_estimators=200)
    
    # ========================================================================
    # PHASE 5: MODEL EVALUATION
    # ========================================================================
    print("\n" + "="*80)
    print("PHASE 5: MODEL EVALUATION")
    print("="*80)
    
    # Evaluate all models
    for model_name, model in trainer.models.items():
        trainer.evaluate_model(model, model_name, X_test, y_test)
    
    # Compare models
    print("\n" + "-"*80)
    comparison = trainer.compare_models(
        save_path='outputs/reports/namibia_model_comparison.png'
    )
    
    # Plot ROC curves
    trainer.plot_roc_curves(
        X_test, y_test, 
        save_path='outputs/reports/namibia_roc_curves.png'
    )
    
    # Plot feature importance for best model
    if trainer.best_model_name in ['RandomForest', 'XGBoost', 'LightGBM']:
        trainer.plot_feature_importance(
            trainer.best_model,
            feature_names,
            trainer.best_model_name,
            top_n=20,
            save_path=f'outputs/reports/namibia_feature_importance.png'
        )
    
    # Save best model
    model_path = trainer.save_model()
    
    # ========================================================================
    # PHASE 6: PROSPECTIVITY PREDICTION
    # ========================================================================
    print("\n" + "="*80)
    print("PHASE 6: GENERATING PROSPECTIVITY PREDICTIONS")
    print("="*80)
    
    mapper = ProspectivityMapper(model_path=str(model_path), output_dir='outputs')
    
    # Predict prospectivity for entire grid
    print("\nGenerating prospectivity scores...")
    prospectivity_scores = mapper.predict_prospectivity(grid_gdf, feature_names)
    
    # Classify prospectivity
    prospectivity_classes = mapper.classify_prospectivity(prospectivity_scores)
    
    # Add to grid
    grid_gdf['prospectivity_score'] = prospectivity_scores
    grid_gdf['prospectivity_class'] = prospectivity_classes
    
    # ========================================================================
    # PHASE 7: VISUALIZATION & OUTPUTS
    # ========================================================================
    print("\n" + "="*80)
    print("PHASE 7: CREATING VISUALIZATIONS")
    print("="*80)
    
    # Static prospectivity map
    print("\nCreating static prospectivity map...")
    mapper.create_prospectivity_map(
        grid_gdf,
        prospectivity_scores,
        deposits_gdf,
        save_path='outputs/maps/namibia_gold_prospectivity.png'
    )
    
    # Interactive map
    print("\nCreating interactive map...")
    mapper.create_interactive_map(
        grid_gdf,
        prospectivity_scores,
        prospectivity_classes,
        deposits_gdf,
        save_path='outputs/maps/namibia_interactive_prospectivity.html'
    )
    
    # Identify high-priority exploration targets
    print("\nIdentifying exploration targets...")
    targets = mapper.identify_target_areas(
        grid_gdf,
        prospectivity_scores,
        top_n=20,
        min_score=0.6
    )
    
    # Create target map
    mapper.create_target_map(
        grid_gdf,
        targets,
        deposits_gdf,
        save_path='outputs/maps/namibia_exploration_targets.png'
    )
    
    # Generate comprehensive report
    report_df = mapper.generate_report(
        grid_gdf,
        prospectivity_scores,
        targets,
        save_path='outputs/reports/namibia_prospectivity_report.csv'
    )
    
    # Save all predictions
    mapper.save_predictions(
        grid_gdf,
        prospectivity_scores,
        prospectivity_classes,
        filename='namibia_prospectivity_predictions.csv'
    )
    
    # Save exploration targets
    targets[['rank', 'latitude', 'longitude', 'prospectivity_score']].to_csv(
        'outputs/predictions/namibia_exploration_targets.csv', 
        index=False
    )
    
    # ========================================================================
    # FINAL SUMMARY
    # ========================================================================
    print("\n" + "="*80)
    print("🎉 NAMIBIA GOLD PROSPECTIVITY MODEL - COMPLETE!")
    print("="*80)
    
    print("\n📊 DATA SUMMARY:")
    print(f"   Gold Deposits: {len(deposits_gdf)}")
    print(f"   Faults: {len(data['faults']) if data['faults'] is not None else 0}")
    print(f"   Dykes: {len(data['dykes']) if data['dykes'] is not None else 0}")
    print(f"   Geological Units: {len(data['geology']) if data['geology'] is not None else 0}")
    print(f"   Grid Points Analyzed: {len(grid_gdf):,}")
    print(f"   Features Created: {len(feature_names)}")
    
    print("\n🎯 MODEL PERFORMANCE:")
    best_results = trainer.results[trainer.best_model_name]
    print(f"   Best Model: {trainer.best_model_name}")
    print(f"   ROC-AUC Score: {best_results['roc_auc']:.4f}")
    print(f"   F1 Score: {best_results['f1_score']:.4f}")
    print(f"   Accuracy: {best_results['accuracy']:.4f}")
    
    print("\n🗺️  PROSPECTIVITY ZONES:")
    class_counts = grid_gdf['prospectivity_class'].value_counts()
    for pclass, count in class_counts.items():
        pct = (count / len(grid_gdf)) * 100
        print(f"   {pclass}: {count:,} points ({pct:.1f}%)")
    
    print(f"\n🎯 EXPLORATION TARGETS:")
    print(f"   High-Priority Targets Identified: {len(targets)}")
    print(f"   \n   Top 5 Targets:")
    print(f"   {'Rank':<6} {'Latitude':<12} {'Longitude':<12} {'Score':<8}")
    print(f"   {'-'*42}")
    for idx, row in targets.head(5).iterrows():
        print(f"   {int(row['rank']):<6} {row['latitude']:<12.4f} {row['longitude']:<12.4f} {row['prospectivity_score']:<8.4f}")
    
    print("\n📁 OUTPUT FILES:")
    print("   📊 Model Comparison: outputs/reports/namibia_model_comparison.png")
    print("   📈 ROC Curves: outputs/reports/namibia_roc_curves.png")
    print("   🔬 Feature Importance: outputs/reports/namibia_feature_importance.png")
    print("   🗺️  Prospectivity Map: outputs/maps/namibia_gold_prospectivity.png")
    print("   🌐 Interactive Map: outputs/maps/namibia_interactive_prospectivity.html")
    print("   🎯 Target Map: outputs/maps/namibia_exploration_targets.png")
    print("   📋 Full Predictions: outputs/predictions/namibia_prospectivity_predictions.csv")
    print("   🎯 Target List: outputs/predictions/namibia_exploration_targets.csv")
    print("   📊 Summary Report: outputs/reports/namibia_prospectivity_report.csv")
    print(f"   💾 Trained Model: {model_path}")
    
    print("\n" + "="*80)
    print("✅ ANALYSIS COMPLETE - Ready for Field Exploration!")
    print("="*80)
    
    print("\n💡 NEXT STEPS:")
    print("   1. Open interactive map: outputs/maps/namibia_interactive_prospectivity.html")
    print("   2. Review exploration targets: outputs/predictions/namibia_exploration_targets.csv")
    print("   3. Validate high-priority areas with field reconnaissance")
    print("   4. Collect samples from top targets for verification")
    print("   5. Update model with real geochemical data when available")
    
    print("\n🌟 Key Features Used:")
    key_features = [f for f in feature_names if any(x in f for x in ['fault', 'dyke', 'deposit'])]
    for feat in key_features[:5]:
        print(f"   ✓ {feat}")
    
    print("\n" + "="*80)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        print("\n💡 TIP: Make sure all GeoJSON files are in data/raw/ folder")
