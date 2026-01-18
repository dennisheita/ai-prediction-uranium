"""
Enhanced Feature Engineering for Gold Prospectivity
Uses faults, dykes, geology, and all available geological data
"""

import pandas as pd
import numpy as np
import geopandas as gpd
from scipy.spatial import cKDTree
from typing import List, Dict, Tuple
import warnings
warnings.filterwarnings('ignore')


class EnhancedFeatureEngineer:
    """
    Creates comprehensive features from all geological data sources.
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
        for idx, point in grid.iterrows():
            min_dist = features.geometry.distance(point.geometry).min()
            # Convert to meters (approximate for lat/lon)
            min_dist_m = min_dist * 111000  # degrees to meters
            distances.append(min_dist_m)
        
        col_name = f'dist_to_{feature_name}_m'
        grid[col_name] = distances
        
        # Also create inverse distance (higher value = closer)
        grid[f'inv_dist_{feature_name}'] = 1 / (np.array(distances) + 1)
        
        print(f"      ✅ Range: {min(distances):.0f} - {max(distances):.0f} m")
        
        return grid
    
    def calculate_density_features(self,
                                   grid: gpd.GeoDataFrame,
                                   features: gpd.GeoDataFrame,
                                   feature_name: str,
                                   radius_m: float = 5000) -> gpd.GeoDataFrame:
        """
        Calculate spatial density of features around each grid point.
        
        Args:
            grid: Grid points
            features: Geological features
            feature_name: Name for the feature
            radius_m: Search radius in meters
            
        Returns:
            Grid with density feature
        """
        print(f"   Calculating {feature_name} density (radius={radius_m/1000:.1f}km)...")
        
        if features is None or len(features) == 0:
            return grid
        
        # Convert radius from meters to degrees (approximate)
        radius_deg = radius_m / 111000
        
        densities = []
        for idx, point in grid.iterrows():
            # Count features within radius
            distances = features.geometry.distance(point.geometry)
            count = (distances <= radius_deg).sum()
            
            # Normalize by area
            area_km2 = np.pi * (radius_m / 1000) ** 2
            density = count / area_km2
            densities.append(density)
        
        grid[f'{feature_name}_density'] = densities
        
        print(f"      ✅ Density range: {min(densities):.3f} - {max(densities):.3f} per km²")
        
        return grid
    
    def extract_lithology_features(self,
                                   grid: gpd.GeoDataFrame,
                                   geology: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Extract lithology/rock type at each grid point.
        
        Args:
            grid: Grid points
            geology: Geological polygons
            
        Returns:
            Grid with lithology features
        """
        print(f"   Extracting lithology features...")
        
        if geology is None or len(geology) == 0:
            print(f"      ⚠️  No geology data available")
            return grid
        
        # Ensure same CRS
        if grid.crs != geology.crs:
            geology = geology.to_crs(grid.crs)
        
        # Spatial join to find which geological unit each point falls in
        grid_with_geology = gpd.sjoin(grid, geology, how='left', predicate='within')
        
        # Extract lithology if available
        if 'LITHOSIMP' in grid_with_geology.columns:
            grid['lithology'] = grid_with_geology['LITHOSIMP']
            
            # Create binary features for important lithologies
            favorable_lithos = ['granitic rocks', 'mafic to ulltramafic intrusive rocks', 
                              'gneiss', 'metasedimentary rocks']
            
            for litho in favorable_lithos:
                col_name = f'litho_{litho.replace(" ", "_")}'
                grid[col_name] = (grid['lithology'] == litho).astype(int)
        
        # Extract rock type if available
        if 'DOM_ROCKT' in grid_with_geology.columns:
            grid['rock_type'] = grid_with_geology['DOM_ROCKT']
        
        print(f"      ✅ Lithology features extracted")
        
        return grid
    
    def extract_elevation_features(self,
                                   grid: gpd.GeoDataFrame,
                                   topology: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Extract elevation zone features.
        
        Args:
            grid: Grid points
            topology: Topographic polygons
            
        Returns:
            Grid with elevation features
        """
        print(f"   Extracting elevation features...")
        
        if topology is None or len(topology) == 0:
            # Create synthetic elevation based on latitude
            grid['elevation_m'] = 500 + (grid['latitude'] + 25) * 50
            grid['elev_zone'] = pd.cut(grid['elevation_m'], 
                                      bins=[0, 500, 700, 900, 1200], 
                                      labels=['low', 'medium', 'high', 'very_high'])
            print(f"      ⚠️  Using synthetic elevation")
            return grid
        
        # Ensure same CRS
        if grid.crs != topology.crs:
            topology = topology.to_crs(grid.crs)
        
        # Spatial join
        grid_with_topo = gpd.sjoin(grid, topology, how='left', predicate='within')
        
        # Extract elevation range
        if 'RANGE' in grid_with_topo.columns:
            grid['elevation_range'] = grid_with_topo['RANGE']
            
            # Extract numeric elevation (midpoint of range)
            def extract_elevation(range_str):
                if pd.isna(range_str):
                    return 600  # default
                try:
                    parts = range_str.split('-')
                    if len(parts) == 2:
                        return (float(parts[0]) + float(parts[1])) / 2
                except:
                    return 600
                return 600
            
            grid['elevation_m'] = grid['elevation_range'].apply(extract_elevation)
        
        if 'GRIDCODE' in grid_with_topo.columns:
            grid['elevation_code'] = grid_with_topo['GRIDCODE']
        
        print(f"      ✅ Elevation features extracted")
        
        return grid
    
    def create_structural_features(self,
                                   grid: gpd.GeoDataFrame,
                                   faults: gpd.GeoDataFrame,
                                   dykes: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Create structural geology features.
        
        Args:
            grid: Grid points
            faults: Fault lines
            dykes: Dyke lines
            
        Returns:
            Grid with structural features
        """
        print("\n🔧 Creating Structural Features...")
        
        # Distance to faults (CRITICAL feature!)
        if faults is not None:
            grid = self.calculate_distance_to_features(grid, faults, 'faults')
            grid = self.calculate_density_features(grid, faults, 'fault', radius_m=10000)
        
        # Distance to dykes (CRITICAL feature!)
        if dykes is not None:
            grid = self.calculate_distance_to_features(grid, dykes, 'dykes')
            grid = self.calculate_density_features(grid, dykes, 'dyke', radius_m=5000)
        
        # Structural corridor feature (close to both faults AND dykes)
        if 'dist_to_faults_m' in grid.columns and 'dist_to_dykes_m' in grid.columns:
            grid['structural_corridor'] = (
                (1 / (grid['dist_to_faults_m'] + 1)) * 
                (1 / (grid['dist_to_dykes_m'] + 1))
            )
            print(f"   ✅ Created structural corridor feature")
        
        return grid
    
    def create_deposit_proximity_features(self,
                                          grid: gpd.GeoDataFrame,
                                          deposits: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Create features related to known deposits.
        
        Args:
            grid: Grid points
            deposits: Known gold deposits
            
        Returns:
            Grid with deposit proximity features
        """
        print("\n📍 Creating Deposit Proximity Features...")
        
        if deposits is None or len(deposits) == 0:
            return grid
        
        grid = self.calculate_distance_to_features(grid, deposits, 'deposits')
        grid = self.calculate_density_features(grid, deposits, 'deposit', radius_m=20000)
        
        return grid
    
    def create_synthetic_geochemistry(self,
                                     grid: gpd.GeoDataFrame,
                                     deposits: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Create synthetic geochemistry based on proximity to deposits and structures.
        
        Args:
            grid: Grid points
            deposits: Known deposits
            
        Returns:
            Grid with geochemical features
        """
        print("\n🧪 Creating Synthetic Geochemistry...")
        print("   ⚠️  Note: Replace with real geochemical data when available")
        
        np.random.seed(42)
        
        # Base random values
        n = len(grid)
        
        # Gold values influenced by proximity to deposits and structures
        base_au = np.random.lognormal(1, 1, n)
        
        # Enhance gold near deposits
        if 'dist_to_deposits_m' in grid.columns:
            deposit_factor = 1 + 10 * np.exp(-grid['dist_to_deposits_m'] / 5000)
            base_au = base_au * deposit_factor
        
        # Enhance gold near faults (structural control)
        if 'dist_to_faults_m' in grid.columns:
            fault_factor = 1 + 5 * np.exp(-grid['dist_to_faults_m'] / 3000)
            base_au = base_au * fault_factor
        
        # Enhance gold near dykes (intrusion-related)
        if 'dist_to_dykes_m' in grid.columns:
            dyke_factor = 1 + 3 * np.exp(-grid['dist_to_dykes_m'] / 2000)
            base_au = base_au * dyke_factor
        
        grid['Au_ppb'] = base_au
        
        # Pathfinder elements (correlated with gold)
        grid['As_ppm'] = np.random.lognormal(1, 1, n) * (base_au / base_au.mean())
        grid['Cu_ppm'] = np.random.lognormal(3, 0.8, n) * (base_au / base_au.mean()) ** 0.5
        grid['Ag_ppm'] = np.random.lognormal(0, 0.5, n) * (base_au / base_au.mean()) ** 0.3
        
        # Log-transformed versions
        for element in ['Au_ppb', 'As_ppm', 'Cu_ppm', 'Ag_ppm']:
            grid[f'log_{element}'] = np.log10(grid[element] + 0.1)
        
        # Anomaly scores
        for element in ['Au_ppb', 'As_ppm']:
            mean = grid[element].mean()
            std = grid[element].std()
            grid[f'{element}_anomaly'] = (grid[element] - mean) / std
        
        print(f"   ✅ Created geochemical features")
        print(f"      Au range: {grid['Au_ppb'].min():.1f} - {grid['Au_ppb'].max():.1f} ppb")
        
        return grid
    
    def create_all_features(self,
                           grid: gpd.GeoDataFrame,
                           data: Dict[str, gpd.GeoDataFrame]) -> Tuple[gpd.GeoDataFrame, List[str]]:
        """
        Create all features from available data.
        
        Args:
            grid: Grid points
            data: Dictionary of all geological datasets
            
        Returns:
            Tuple of (grid with features, feature names list)
        """
        print("\n" + "="*70)
        print("COMPREHENSIVE FEATURE ENGINEERING")
        print("="*70)
        
        # 1. Structural features (faults, dykes) - MOST IMPORTANT!
        grid = self.create_structural_features(
            grid, 
            data.get('faults'), 
            data.get('dykes')
        )
        
        # Add Etendeka dykes if available
        if data.get('etendeka_dykes') is not None:
            print("\n🌋 Adding Etendeka Dyke Features...")
            grid = self.calculate_distance_to_features(
                grid, data['etendeka_dykes'], 'etendeka_dykes'
            )
        
        # 2. Deposit proximity
        grid = self.create_deposit_proximity_features(
            grid,
            data.get('gold_deposits')
        )
        
        # 3. Lithology/geology
        if data.get('geology') is not None:
            print("\n🗺️  Adding Geological Features...")
            grid = self.extract_lithology_features(grid, data['geology'])
        
        # 4. Elevation/topography
        if data.get('topology') is not None:
            print("\n⛰️  Adding Topographic Features...")
            grid = self.extract_elevation_features(grid, data['topology'])
        
        # 5. Geochemistry (synthetic for now)
        grid = self.create_synthetic_geochemistry(grid, data.get('gold_deposits'))
        
        # 6. Derived features
        print("\n🔬 Creating Derived Features...")
        
        # Terrain features if we have elevation
        if 'elevation_m' in grid.columns:
            # Synthetic slope based on elevation variation
            grid['slope_deg'] = np.abs(np.random.normal(10, 5, len(grid)))
            grid['aspect_deg'] = np.random.uniform(0, 360, len(grid))
            print("   ✅ Terrain features created")
        
        # Get feature names (exclude geometry, lat/lon, labels)
        exclude_cols = ['geometry', 'latitude', 'longitude', 'gold_present', 
                       'index_right', 'lithology', 'rock_type', 'elevation_range']
        
        feature_names = [col for col in grid.columns 
                        if col not in exclude_cols and grid[col].dtype in [np.float64, np.int64, np.int32]]
        
        self.feature_names = feature_names
        
        # Handle any NaN values
        for col in feature_names:
            if grid[col].isna().any():
                grid[col].fillna(grid[col].median(), inplace=True)
        
        print("\n" + "="*70)
        print(f"✅ FEATURE ENGINEERING COMPLETE")
        print(f"   Total features created: {len(feature_names)}")
        print(f"   Key features:")
        priority_features = [f for f in feature_names if any(x in f for x in ['fault', 'dyke', 'deposit', 'Au'])]
        for feat in priority_features[:10]:
            print(f"      - {feat}")
        if len(priority_features) > 10:
            print(f"      ... and {len(feature_names) - 10} more")
        print("="*70)
        
        return grid, feature_names


if __name__ == '__main__':
    print("Enhanced feature engineering module ready!")
