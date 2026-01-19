"""
Prediction and Visualization Module for Uranium Prospectivity

Generates prospectivity maps and visualizations of uranium model predictions.
"""

import pandas as pd
import numpy as np
import geopandas as gpd
import matplotlib.pyplot as plt
import seaborn as sns
import folium
from folium import plugins
import joblib
from pathlib import Path
from typing import Optional, Tuple
import warnings
warnings.filterwarnings('ignore')


class UraniumProspectivityMapper:
    """
    Creates prospectivity maps and visualizations for uranium exploration.
    """

    def __init__(self, model_path: str = None, output_dir: str = 'outputs/uranium'):
        """
        Initialize the uranium prospectivity mapper.

        Args:
            model_path: Path to trained model file
            output_dir: Directory for outputs
        """
        self.model = None
        if model_path:
            self.load_model(model_path)

        self.output_dir = Path(output_dir)
        self.maps_dir = self.output_dir / 'maps'
        self.predictions_dir = self.output_dir / 'predictions'
        self.reports_dir = self.output_dir / 'reports'

        # Create directories
        for dir in [self.maps_dir, self.predictions_dir, self.reports_dir]:
            dir.mkdir(parents=True, exist_ok=True)

    def load_model(self, model_path: str):
        """Load a trained model."""
        self.model = joblib.load(model_path)
        print(f"🔋 Uranium model loaded from {model_path}")

    def predict_prospectivity(self, grid: gpd.GeoDataFrame,
                             feature_names: list) -> np.ndarray:
        """
        Predict prospectivity scores for the entire grid.

        Args:
            grid: Grid with features
            feature_names: List of feature column names

        Returns:
            Prospectivity scores (probabilities)
        """
        print("\n🔮 Predicting uranium prospectivity scores...")

        # Prepare features
        X = grid[feature_names]

        # Handle any missing values
        X = X.fillna(X.median())

        # Predict probabilities
        prospectivity_scores = self.model.predict_proba(X)[:, 1]

        print("   ✅ Predictions completed")
        print(".4f")
        print(f"   📍 High prospectivity cells (>0.5): {(prospectivity_scores > 0.5).sum()}")

        return prospectivity_scores

    def classify_prospectivity(self, scores: np.ndarray,
                              thresholds: list = [0.2, 0.4, 0.6, 0.8]) -> np.ndarray:
        """
        Classify prospectivity into categories.

        Args:
            scores: Prospectivity scores
            thresholds: Thresholds for classification

        Returns:
            Prospectivity classes
        """
        print("\n📊 Classifying prospectivity...")

        classes = np.zeros_like(scores, dtype=int)

        for i, threshold in enumerate(thresholds, 1):
            classes[scores > threshold] = i

        class_labels = ['Very Low', 'Low', 'Medium', 'High', 'Very High']
        unique_classes, counts = np.unique(classes, return_counts=True)

        print("   Prospectivity classes:")
        for cls, count in zip(unique_classes, counts):
            percentage = count / len(scores) * 100
            print(".1f")

        return classes

    def create_prospectivity_map(self, grid: gpd.GeoDataFrame,
                                prospectivity_scores: np.ndarray,
                                uranium_deposits: gpd.GeoDataFrame,
                                save_path: str = None) -> plt.Figure:
        """
        Create a static prospectivity map.

        Args:
            grid: Grid with predictions
            prospectivity_scores: Predicted prospectivity scores
            uranium_deposits: Known uranium deposits
            save_path: Path to save the map
        """
        print("\n🗺️  Creating prospectivity map...")

        # Create figure
        fig, ax = plt.subplots(1, 1, figsize=(12, 10))

        # Plot prospectivity
        grid_copy = grid.copy()
        grid_copy['prospectivity'] = prospectivity_scores

        # Create choropleth map
        grid_copy.plot(column='prospectivity', cmap='YlOrRd', ax=ax,
                      legend=True, alpha=0.8,
                      legend_kwds={'label': 'Uranium Prospectivity',
                                 'orientation': 'horizontal',
                                 'shrink': 0.8})

        # Plot known uranium deposits
        if uranium_deposits is not None and len(uranium_deposits) > 0:
            uranium_deposits.plot(ax=ax, color='black', markersize=50,
                                 marker='^', label='Known Uranium Deposits')

        # Styling
        ax.set_title('Uranium Prospectivity Map - Namibia', fontsize=16, fontweight='bold')
        ax.set_xlabel('Longitude (°E)')
        ax.set_ylabel('Latitude (°N)')
        ax.grid(True, alpha=0.3)
        ax.legend()

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"   ✅ Map saved to {save_path}")

        return fig

    def create_interactive_map(self, grid: gpd.GeoDataFrame,
                              prospectivity_scores: np.ndarray,
                              prospectivity_classes: np.ndarray,
                              uranium_deposits: gpd.GeoDataFrame,
                              save_path: str = None) -> folium.Map:
        """
        Create an interactive prospectivity map.

        Args:
            grid: Grid with predictions
            prospectivity_scores: Predicted prospectivity scores
            prospectivity_classes: Prospectivity classes
            uranium_deposits: Known uranium deposits
            save_path: Path to save the interactive map
        """
        print("\n🌐 Creating interactive prospectivity map...")

        # Calculate center of the study area
        center_lat = grid['latitude'].mean()
        center_lon = grid['longitude'].mean()

        # Create map
        m = folium.Map(location=[center_lat, center_lon], zoom_start=8,
                      tiles='OpenStreetMap')

        # Add prospectivity layer
        grid_copy = grid.copy()
        grid_copy['prospectivity_score'] = prospectivity_scores
        grid_copy['prospectivity_class'] = prospectivity_classes

        # Convert to GeoJSON for Folium
        geojson_data = grid_copy.__geo_interface__

        # Add choropleth layer
        folium.Choropleth(
            geo_data=geojson_data,
            name='Uranium Prospectivity',
            data=grid_copy,
            columns=['grid_id', 'prospectivity_score'],
            key_on='feature.properties.grid_id',
            fill_color='YlOrRd',
            fill_opacity=0.7,
            line_opacity=0.2,
            legend_name='Uranium Prospectivity Score'
        ).add_to(m)

        # Add known deposits
        if uranium_deposits is not None and len(uranium_deposits) > 0:
            for idx, deposit in uranium_deposits.iterrows():
                folium.Marker(
                    location=[deposit['latitude'], deposit['longitude']],
                    popup=f"Uranium Deposit: {deposit.get('name', f'Deposit {idx}')}",
                    icon=folium.Icon(color='black', icon='tint', prefix='fa')
                ).add_to(m)

        # Add layer control
        folium.LayerControl().add_to(m)

        if save_path:
            m.save(save_path)
            print(f"   ✅ Interactive map saved to {save_path}")

        return m

    def identify_target_areas(self, grid: gpd.GeoDataFrame,
                             prospectivity_scores: np.ndarray,
                             top_n: int = 10,
                             min_score: float = 0.5) -> gpd.GeoDataFrame:
        """
        Identify high-priority exploration target areas.

        Args:
            grid: Grid with predictions
            prospectivity_scores: Prospectivity scores
            top_n: Number of top targets to identify
            min_score: Minimum prospectivity score for targets

        Returns:
            Target areas as GeoDataFrame
        """
        print(f"\n🎯 Identifying exploration targets (top {top_n}, min score: {min_score})...")

        # Filter high prospectivity areas
        high_prospectivity = grid[prospectivity_scores > min_score].copy()
        high_prospectivity['prospectivity_score'] = prospectivity_scores[prospectivity_scores > min_score]

        if len(high_prospectivity) == 0:
            print("   ⚠️  No areas meet the minimum prospectivity threshold")
            return gpd.GeoDataFrame()

        # Sort by prospectivity score and get top targets
        targets = high_prospectivity.nlargest(top_n, 'prospectivity_score')

        # Add target ranking
        targets = targets.reset_index(drop=True)
        targets['target_rank'] = range(1, len(targets) + 1)
        targets['target_priority'] = pd.cut(
            targets['prospectivity_score'],
            bins=[0, 0.6, 0.7, 0.8, 0.9, 1.0],
            labels=['Low', 'Medium', 'High', 'Very High', 'Excellent']
        )

        print(f"   ✅ Identified {len(targets)} exploration targets")
        print("   📊 Target summary:")
        priority_counts = targets['target_priority'].value_counts()
        for priority, count in priority_counts.items():
            print(f"      - {priority}: {count} targets")

        return targets

    def create_target_map(self, grid: gpd.GeoDataFrame,
                         targets: gpd.GeoDataFrame,
                         uranium_deposits: gpd.GeoDataFrame,
                         save_path: str = None) -> plt.Figure:
        """
        Create a map showing exploration targets.

        Args:
            grid: Full grid
            targets: Identified target areas
            uranium_deposits: Known uranium deposits
            save_path: Path to save the map
        """
        print("\n📍 Creating exploration targets map...")

        fig, ax = plt.subplots(1, 1, figsize=(12, 10))

        # Plot full prospectivity as background
        grid.plot(column='prospectivity_score', cmap='YlOrRd', ax=ax,
                 alpha=0.6, legend=True,
                 legend_kwds={'label': 'Uranium Prospectivity',
                            'orientation': 'horizontal',
                            'shrink': 0.8})

        # Plot known deposits
        if uranium_deposits is not None and len(uranium_deposits) > 0:
            uranium_deposits.plot(ax=ax, color='black', markersize=100,
                                 marker='^', label='Known Uranium Deposits')

        # Plot targets with different sizes based on priority
        if len(targets) > 0:
            # Color map for priorities
            priority_colors = {
                'Low': 'blue',
                'Medium': 'green',
                'High': 'orange',
                'Very High': 'red',
                'Excellent': 'purple'
            }

            for priority in targets['target_priority'].unique():
                priority_targets = targets[targets['target_priority'] == priority]
                priority_targets.plot(ax=ax,
                                    color=priority_colors.get(priority, 'gray'),
                                    markersize=200,
                                    marker='o',
                                    alpha=0.8,
                                    label=f'Targets: {priority} Priority')

        # Styling
        ax.set_title('Uranium Exploration Targets - Namibia', fontsize=16, fontweight='bold')
        ax.set_xlabel('Longitude (°E)')
        ax.set_ylabel('Latitude (°N)')
        ax.grid(True, alpha=0.3)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"   ✅ Targets map saved to {save_path}")

        return fig

    def generate_report(self, grid: gpd.GeoDataFrame,
                       prospectivity_scores: np.ndarray,
                       targets: gpd.GeoDataFrame,
                       save_path: str = None) -> pd.DataFrame:
        """
        Generate a prospectivity report.

        Args:
            grid: Grid with predictions
            prospectivity_scores: Prospectivity scores
            targets: Identified targets
            save_path: Path to save report
        """
        print("\n📄 Generating prospectivity report...")

        # Overall statistics
        report_data = {
            'total_grid_cells': len(grid),
            'mean_prospectivity': prospectivity_scores.mean(),
            'median_prospectivity': np.median(prospectivity_scores),
            'max_prospectivity': prospectivity_scores.max(),
            'high_prospectivity_cells': (prospectivity_scores > 0.7).sum(),
            'very_high_prospectivity_cells': (prospectivity_scores > 0.8).sum(),
            'targets_identified': len(targets) if targets is not None else 0
        }

        # Prospectivity distribution
        bins = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
        labels = ['Very Low (0-0.2)', 'Low (0.2-0.4)', 'Medium (0.4-0.6)',
                 'High (0.6-0.8)', 'Very High (0.8-1.0)']
        prospectivity_classes = pd.cut(prospectivity_scores, bins=bins, labels=labels)
        class_distribution = prospectivity_classes.value_counts().sort_index()

        # Create detailed report
        report_df = pd.DataFrame([report_data])

        # Add class distribution
        for label in labels:
            report_df[f'cells_{label.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_")}'] = \
                class_distribution.get(label, 0)

        # Add target details if available
        if targets is not None and len(targets) > 0:
            for i, target in targets.iterrows():
                target_info = {
                    f'target_{i+1}_rank': target.get('target_rank', i+1),
                    f'target_{i+1}_score': target.get('prospectivity_score', 0),
                    f'target_{i+1}_priority': target.get('target_priority', 'Unknown'),
                    f'target_{i+1}_longitude': target.get('longitude', 0),
                    f'target_{i+1}_latitude': target.get('latitude', 0)
                }
                report_df = pd.concat([report_df, pd.DataFrame([target_info])], axis=1)

        if save_path:
            report_df.to_csv(save_path, index=False)
            print(f"   ✅ Report saved to {save_path}")

        # Print summary
        print("   📊 Prospectivity Summary:")
        print(".4f")
        print(".4f")
        print(f"      High prospectivity cells (>0.7): {report_data['high_prospectivity_cells']}")
        print(f"      Targets identified: {report_data['targets_identified']}")

        return report_df

    def save_predictions(self, grid: gpd.GeoDataFrame,
                        prospectivity_scores: np.ndarray,
                        prospectivity_classes: np.ndarray,
                        filename: str = 'uranium_prospectivity_predictions.csv'):
        """
        Save predictions to file.

        Args:
            grid: Grid with predictions
            prospectivity_scores: Prospectivity scores
            prospectivity_classes: Prospectivity classes
            filename: Output filename
        """
        print(f"\n💾 Saving predictions to {filename}...")

        # Create predictions DataFrame
        predictions_df = grid[['longitude', 'latitude']].copy()
        predictions_df['prospectivity_score'] = prospectivity_scores
        predictions_df['prospectivity_class'] = prospectivity_classes

        # Class labels
        class_labels = ['Very Low', 'Low', 'Medium', 'High', 'Very High']
        predictions_df['prospectivity_label'] = predictions_df['prospectivity_class'].map(
            {i: label for i, label in enumerate(class_labels)}
        )

        # Save to file
        output_path = self.predictions_dir / filename
        predictions_df.to_csv(output_path, index=False)

        print(f"   ✅ Predictions saved ({len(predictions_df)} records)")

        return predictions_df


if __name__ == '__main__':
    print("Uranium prospectivity mapper ready!")