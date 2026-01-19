"""
Enhanced Feature Engineering for Uranium Prospectivity

Uses faults, dykes, geology, topography, and all available geological data
to create features for uranium deposit prediction.
"""

import pandas as pd
import numpy as np
import geopandas as gpd
from scipy.spatial import cKDTree
from typing import List, Dict, Tuple
import warnings
warnings.filterwarnings('ignore')


class UraniumFeatureEngineer:
    """
    Creates comprehensive features from all geological data sources for uranium prospectivity.
    """

    def __init__(self):
        """Initialize the feature engineer."""
        self.feature_names = []

    def calculate_distance_to_features(self,
                                       grid: gpd.GeoDataFrame,
                                       features: gpd.GeoDataFrame,
                                       feature_name: str) -> gpd.GeoDataFrame:
        """
        Calculate distance from grid points to nearest geological feature.

        Args:
            grid: Grid points
            features: Geological features (lines or polygons)
            feature_name: Name for the feature column

        Returns:
            Grid with distance feature added
        """
        print(f"   Calculating distance to {feature_name}...")

        if features is None or len(features) == 0:
            print(f"      ⚠️  No {feature_name} data available")
            return grid

        # Ensure same CRS
        if grid.crs != features.crs:
            features = features.to_crs(grid.crs)

        # Calculate distances
        distances = []

        for idx, grid_point in grid.iterrows():
            # Find nearest feature
            nearest_dist = features.distance(grid_point.geometry).min()
            distances.append(nearest_dist)

        grid[f'dist_to_{feature_name}'] = distances

        # Convert to meters (approximately)
        grid[f'dist_to_{feature_name}_m'] = grid[f'dist_to_{feature_name}'] * 111000

        # Create inverse distance weight (closer = higher value)
        max_dist = grid[f'dist_to_{feature_name}'].max()
        if max_dist > 0:
            grid[f'inv_dist_to_{feature_name}'] = 1 / (1 + grid[f'dist_to_{feature_name}'] / max_dist)

        print(f"      ✅ Distance range: {grid[f'dist_to_{feature_name}_m'].min():.0f} - {grid[f'dist_to_{feature_name}_m'].max():.0f} m")

        return grid

    def create_structural_features(self,
                                   grid: gpd.GeoDataFrame,
                                   faults: gpd.GeoDataFrame,
                                   dykes: gpd.GeoDataFrame,
                                   etendeka_dykes: gpd.GeoDataFrame = None) -> gpd.GeoDataFrame:
        """
        Create features related to structural geology (faults and dykes).
        """
        print("\n🏗️  Creating Structural Features...")

        # Distance to faults
        if faults is not None:
            grid = self.calculate_distance_to_features(grid, faults, 'faults')

        # Distance to dykes
        if dykes is not None:
            grid = self.calculate_distance_to_features(grid, dykes, 'dykes')

        # Distance to Etendeka dykes (important for uranium in Namibia)
        if etendeka_dykes is not None:
            grid = self.calculate_distance_to_features(grid, etendeka_dykes, 'etendeka_dykes')

        # Create combined structural features
        structural_features = [col for col in grid.columns if 'dist_to_' in col and ('fault' in col or 'dyke' in col)]

        if len(structural_features) > 1:
            # Average distance to all structural features
            grid['avg_dist_to_structural'] = grid[structural_features].mean(axis=1)
            grid['min_dist_to_structural'] = grid[structural_features].min(axis=1)

            print(f"      ✅ Combined {len(structural_features)} structural features")

        return grid

    def create_deposit_proximity_features(self,
                                          grid: gpd.GeoDataFrame,
                                          known_deposits: gpd.GeoDataFrame,
                                          target_deposits: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Create features based on proximity to known deposits.
        """
        print("\n📍 Creating Deposit Proximity Features...")

        # Distance to known uranium deposits
        if target_deposits is not None:
            grid = self.calculate_distance_to_features(grid, target_deposits, 'uranium_deposits')

        # Distance to other mineral deposits (context)
        if known_deposits is not None:
            grid = self.calculate_distance_to_features(grid, known_deposits, 'other_deposits')

        return grid

    def extract_lithology_features(self,
                                   grid: gpd.GeoDataFrame,
                                   geology: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Extract lithological features from geological map data.
        """
        print("\n🪨 Extracting Lithology Features...")

        if geology is None or len(geology) == 0:
            print("      ⚠️  No geology data available")
            return grid

        # Ensure same CRS
        if grid.crs != geology.crs:
            geology = geology.to_crs(grid.crs)

        # Spatial join to get lithology at each grid point
        joined = gpd.sjoin(grid, geology, how='left', predicate='within')

        # Extract key lithological properties
        lithology_cols = []
        if 'LITHOSIMP' in joined.columns:
            grid['lithology'] = joined['LITHOSIMP']
            lithology_cols.append('lithology')

        if 'ROCKTYPE' in joined.columns:
            grid['rock_type'] = joined['ROCKTYPE']
            lithology_cols.append('rock_type')

        # Create dummy variables for key lithologies favorable for uranium
        uranium_favorable_lithologies = [
            'granite', 'pegmatite', 'schist', 'gneiss', 'quartzite',
            'sandstone', 'conglomerate', 'calcrete', 'gypcrete'
        ]

        for litho in uranium_favorable_lithologies:
            if 'lithology' in grid.columns:
                grid[f'litho_{litho}'] = grid['lithology'].str.lower().str.contains(litho, na=False).astype(int)

        print(f"      ✅ Added {len([col for col in grid.columns if 'litho_' in col])} lithology features")

        return grid

    def extract_elevation_features(self,
                                   grid: gpd.GeoDataFrame,
                                   topology: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Extract topographic and elevation features.
        """
        print("\n⛰️  Extracting Elevation Features...")

        if topology is None or len(topology) == 0:
            print("      ⚠️  No topology data available")
            return grid

        # Ensure same CRS
        if grid.crs != topology.crs:
            topology = topology.to_crs(grid.crs)

        # Spatial join to get elevation data
        joined = gpd.sjoin(grid, topology, how='left', predicate='within')

        elevation_cols = []
        if 'RANGE' in joined.columns:
            grid['elevation_range'] = joined['RANGE']
            elevation_cols.append('elevation_range')

        if 'ELEVATION' in joined.columns:
            grid['elevation_m'] = joined['ELEVATION']
            elevation_cols.append('elevation_m')

        # Create features for uranium-favorable elevations (typically lower elevations in Namibia)
        if 'elevation_m' in grid.columns:
            # Low elevation areas (common for surficial uranium deposits)
            grid['low_elevation'] = (grid['elevation_m'] < 1000).astype(int)

            # Very low elevation (calcrete/gypcrete hosted deposits)
            grid['very_low_elevation'] = (grid['elevation_m'] < 500).astype(int)

            print(f"      ✅ Elevation range: {grid['elevation_m'].min():.0f} - {grid['elevation_m'].max():.0f} m")

        return grid

    def create_synthetic_geochemistry(self,
                                      grid: gpd.GeoDataFrame,
                                      known_deposits: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Create synthetic geochemical features (for demonstration).
        In production, use real geochemical data.
        """
        print("\n🧪 Creating Synthetic Geochemical Features...")

        # Elements associated with uranium deposits
        uranium_pathfinder_elements = {
            'U_ppm': (0.1, 10, 0.5),      # Uranium
            'Th_ppm': (1, 50, 5),         # Thorium (often associated)
            'Mo_ppm': (0.1, 5, 0.5),      # Molybdenum
            'V_ppm': (10, 200, 20),       # Vanadium
            'Cu_ppm': (5, 100, 15),       # Copper
            'Pb_ppm': (1, 50, 5),         # Lead
            'Zn_ppm': (10, 200, 25),      # Zinc
            'As_ppm': (0.5, 20, 2),       # Arsenic
            'Co_ppm': (1, 30, 3),         # Cobalt
            'Ni_ppm': (5, 100, 10),       # Nickel
        }

        # Create synthetic geochemical signatures
        for element, (min_val, max_val, anomaly_val) in uranium_pathfinder_elements.items():
            # Base values
            base_values = np.random.uniform(min_val, max_val, len(grid))

            # Add anomalies near known deposits
            if known_deposits is not None and len(known_deposits) > 0:
                # Add higher values near deposits
                for idx, row in grid.iterrows():
                    dist_to_deposit = known_deposits.distance(row.geometry).min()
                    if dist_to_deposit < 0.01:  # Within ~1km
                        base_values[idx] *= np.random.uniform(2, 10)  # 2-10x enrichment

            grid[element] = base_values

        print(f"      ✅ Created {len(uranium_pathfinder_elements)} geochemical features")

        return grid

    def create_uranium_specific_features(self, grid: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Create features specifically relevant to uranium mineralization.
        """
        print("\n🔋 Creating Uranium-Specific Features...")

        # Calcrete/gypcrete indicator (major uranium host in Namibia)
        if 'lithology' in grid.columns:
            grid['calcrete_host'] = grid['lithology'].str.lower().str.contains('calcrete|gypcrete', na=False).astype(int)

        # Granite association (for intrusive-hosted deposits)
        if 'lithology' in grid.columns:
            grid['granite_host'] = grid['lithology'].str.lower().str.contains('granite|pegmatite', na=False).astype(int)

        # Sedimentary host rocks
        if 'lithology' in grid.columns:
            grid['sedimentary_host'] = grid['lithology'].str.lower().str.contains('sandstone|conglomerate|shale', na=False).astype(int)

        # Distance-based uranium favorability scores
        if 'dist_to_etendeka_dykes_m' in grid.columns:
            # Closer to dykes is more favorable (structural controls)
            max_dist = grid['dist_to_etendeka_dykes_m'].max()
            grid['dyke_favorability'] = 1 - (grid['dist_to_etendeka_dykes_m'] / max_dist)

        if 'dist_to_faults_m' in grid.columns:
            # Moderate distance to faults is favorable
            grid['fault_favorability'] = np.exp(-((grid['dist_to_faults_m'] - 5000)**2) / (2 * 3000**2))

        # Combined favorability score
        favorability_cols = [col for col in grid.columns if 'favorability' in col]
        if favorability_cols:
            grid['combined_favorability'] = grid[favorability_cols].mean(axis=1)

        print(f"      ✅ Created {len([col for col in grid.columns if 'favorability' in col or 'host' in col])} uranium-specific features")

        return grid

    def create_all_features(self,
                           grid: gpd.GeoDataFrame,
                           geological_data: Dict[str, gpd.GeoDataFrame],
                           uranium_deposits: gpd.GeoDataFrame) -> Tuple[gpd.GeoDataFrame, List[str]]:
        """
        Create all features from geological data.

        Args:
            grid: Training grid
            geological_data: Dictionary of geological datasets
            uranium_deposits: Known uranium deposit locations

        Returns:
            Grid with features and list of feature names
        """
        print("\n" + "="*70)
        print("CREATING FEATURES FOR URANIUM PROSPECTIVITY MODEL")
        print("="*70)

        # 1. Structural features (faults and dykes)
        grid = self.create_structural_features(
            grid,
            geological_data.get('faults'),
            geological_data.get('dykes'),
            geological_data.get('etendeka_dykes')
        )

        # 2. Deposit proximity features
        grid = self.create_deposit_proximity_features(
            grid,
            geological_data.get('gold_deposits'),  # Context from other deposits
            uranium_deposits  # Target deposits
        )

        # 3. Lithology/geology features
        if geological_data.get('ministry_mines') is not None:
            print("\n🗺️  Adding Geological Features...")
            grid = self.extract_lithology_features(grid, geological_data['ministry_mines'])

        # 4. Elevation/topography features
        if geological_data.get('topology') is not None:
            print("\n⛰️  Adding Topographic Features...")
            grid = self.extract_elevation_features(grid, geological_data['topology'])

        # 5. Geochemical features (synthetic for now)
        grid = self.create_synthetic_geochemistry(grid, uranium_deposits)

        # 6. Uranium-specific features
        grid = self.create_uranium_specific_features(grid)

        # 7. Derived features
        print("\n🔬 Creating Derived Features...")

        # Terrain features if we have elevation
        if 'elevation_m' in grid.columns:
            # Synthetic slope and aspect based on elevation variation
            grid['slope_deg'] = np.abs(np.random.normal(8, 4, len(grid)))
            grid['aspect_deg'] = np.random.uniform(0, 360, len(grid))
            print("   ✅ Terrain features created")

        # Get feature names (exclude geometry, lat/lon, labels)
        exclude_cols = ['geometry', 'latitude', 'longitude', 'uranium_present',
                       'index_right', 'lithology', 'rock_type', 'elevation_range',
                       'grid_id']

        feature_names = [col for col in grid.columns
                        if col not in exclude_cols and grid[col].dtype in [np.float64, np.int64, np.int32, np.float32, np.int32]]

        self.feature_names = feature_names

        # Handle any NaN values
        for col in feature_names:
            if grid[col].isna().any():
                median_val = grid[col].median()
                if pd.isna(median_val):
                    median_val = 0
                grid[col].fillna(median_val, inplace=True)

        print("\n" + "="*70)
        print("✅ FEATURE ENGINEERING COMPLETE")
        print(f"   Total features created: {len(feature_names)}")
        print("   Key uranium-relevant features:")
        uranium_features = [f for f in feature_names if any(x in f for x in ['uranium', 'dyke', 'calcrete', 'granite', 'favorability', 'U_', 'Th_'])]
        for feat in uranium_features[:10]:
            print(f"      - {feat}")
        if len(uranium_features) > 10:
            print(f"      ... and {len(uranium_features) - 10} more")
        print("="*70)

        return grid, feature_names


if __name__ == '__main__':
    print("Uranium feature engineering module ready!")