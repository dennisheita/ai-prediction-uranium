"""
Enhanced Data Loader for Real Namibia Geological Data

Integrates faults, dykes, elevation, geology, and other geological features.
"""

import pandas as pd
import geopandas as gpd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class EnhancedNamibiaDataLoader:
    """
    Loads and processes all available Namibia geological data.
    """
    
    def __init__(self, data_dir: str = 'data/raw'):
        """Initialize the enhanced data loader."""
        self.data_dir = Path(data_dir)
        self.available_data = self._check_available_files()
        
    def _check_available_files(self) -> dict:
        """Check which data files are available."""
        files = {
            'gold_deposits': 'gold_deposits.geojson',
            'faults': 'Copy of faults_.csv',
            'dykes': 'Copy of dykes_250k.csv',
            'elevation': 'Copy of elevation profile.csv',
            'geology': 'Copy of Ministryofmines.csv',
            'dunes': 'Copy of dunes.csv'
        }
        
        available = {}
        print("Checking available data files...")
        for key, filename in files.items():
            filepath = self.data_dir / filename
            if filepath.exists():
                available[key] = filepath
                print(f"  ✅ {key}: {filename}")
            else:
                print(f"  ❌ {key}: Not found")
        
        return available
    
    def load_gold_deposits(self) -> gpd.GeoDataFrame:
        """Load gold deposits from GeoJSON."""
        if 'gold_deposits' not in self.available_data:
            raise FileNotFoundError("Gold deposits file not found!")
        
        print("\n📍 Loading gold deposits...")
        gdf = gpd.read_file(self.available_data['gold_deposits'])
        
        # Extract coordinates
        gdf['longitude'] = gdf.geometry.x
        gdf['latitude'] = gdf.geometry.y
        
        # Classify deposit types
        if 'type' in gdf.columns:
            gdf['deposit_type'] = gdf['type']
        
        print(f"  ✅ Loaded {len(gdf)} gold deposits")
        print(f"  📍 Spatial extent: {gdf['latitude'].min():.2f}° to {gdf['latitude'].max():.2f}°N")
        print(f"                    {gdf['longitude'].min():.2f}° to {gdf['longitude'].max():.2f}°E")
        
        return gdf
    
    def load_elevation_data(self) -> pd.DataFrame:
        """
        Load elevation profile data with coordinates.
        This has rich terrain information!
        """
        if 'elevation' not in self.available_data:
            print("  ⚠️  Elevation data not available")
            return None
        
        print("\n⛰️  Loading elevation profile data...")
        df = pd.read_csv(self.available_data['elevation'])
        
        # Extract coordinates (taking average of min/max)
        if 'MIN_ELEV_X' in df.columns and 'MIN_ELEV_Y' in df.columns:
            df['longitude'] = (df['MIN_ELEV_X'] + df['MAX_ELEV_X']) / 2
            df['latitude'] = (df['MIN_ELEV_Y'] + df['MAX_ELEV_Y']) / 2
            df['elevation_m'] = df['ELEVATION']
            
            # Terrain features
            if 'MAX_SLOPE_' in df.columns:
                df['slope_deg'] = df['MAX_SLOPE_']
            if 'AVG_SLOPE_' in df.columns:
                df['avg_slope_deg'] = df['AVG_SLOPE_']
            if 'BEARING' in df.columns:
                df['aspect_deg'] = df['BEARING']
            
            print(f"  ✅ Loaded {len(df)} elevation profiles")
            print(f"  📊 Elevation range: {df['elevation_m'].min():.1f}m to {df['elevation_m'].max():.1f}m")
            print(f"  📐 Slope range: {df.get('slope_deg', pd.Series([0])).max():.1f}°")
            
            return df
        else:
            print("  ⚠️  No coordinate columns found in elevation data")
            return None
    
    def load_geology_data(self) -> pd.DataFrame:
        """
        Load Ministry of Mines geological data.
        Contains lithology, rock types, formations.
        """
        if 'geology' not in self.available_data:
            print("  ⚠️  Geology data not available")
            return None
        
        print("\n🗺️  Loading geological data (Ministry of Mines)...")
        df = pd.read_csv(self.available_data['geology'])
        
        print(f"  ✅ Loaded {len(df)} geological units")
        
        # Show rock type distribution
        if 'DOM_ROCKT' in df.columns:
            print(f"\n  📊 Rock types present:")
            rock_counts = df['DOM_ROCKT'].value_counts().head(5)
            for rock, count in rock_counts.items():
                print(f"     - {rock}: {count}")
        
        # Show lithology
        if 'LITHOSIMP' in df.columns:
            print(f"\n  🪨 Main lithologies:")
            litho_counts = df['LITHOSIMP'].value_counts().head(5)
            for litho, count in litho_counts.items():
                print(f"     - {litho}: {count}")
        
        # Note: This data may need spatial join if it has polygon data
        print(f"\n  ⚠️  Note: Geology data appears to be polygon-based")
        print(f"     May need original shapefile for spatial operations")
        
        return df
    
    def load_faults_data(self) -> pd.DataFrame:
        """
        Load faults data.
        Note: CSV doesn't have coordinates, need original shapefile.
        """
        if 'faults' not in self.available_data:
            print("  ⚠️  Faults data not available")
            return None
        
        print("\n🔀 Loading faults data...")
        df = pd.read_csv(self.available_data['faults'])
        
        print(f"  ✅ Loaded {len(df)} fault features")
        
        if 'TYPE' in df.columns:
            print(f"\n  📊 Fault types:")
            fault_counts = df['TYPE'].value_counts()
            for ftype, count in fault_counts.items():
                print(f"     - {ftype}: {count}")
        
        print(f"\n  ⚠️  WARNING: CSV doesn't contain coordinates!")
        print(f"     Need original shapefile (.shp) for spatial analysis")
        print(f"     Place 'faults.shp' in data/raw/ for full functionality")
        
        return df
    
    def load_dykes_data(self) -> pd.DataFrame:
        """
        Load dykes/intrusive rocks data.
        Note: CSV doesn't have coordinates, need original shapefile.
        """
        if 'dykes' not in self.available_data:
            print("  ⚠️  Dykes data not available")
            return None
        
        print("\n💠 Loading dykes data...")
        df = pd.read_csv(self.available_data['dykes'])
        
        print(f"  ✅ Loaded {len(df)} dyke features")
        
        if 'LITHOLOGY' in df.columns:
            print(f"\n  📊 Lithology distribution:")
            litho_counts = df['LITHOLOGY'].value_counts()
            for litho, count in litho_counts.items():
                print(f"     - {litho}: {count}")
        
        if 'LENGTH' in df.columns:
            print(f"\n  📏 Dyke lengths:")
            print(f"     Total: {df['LENGTH'].sum():.1f} units")
            print(f"     Average: {df['LENGTH'].mean():.1f} units")
        
        print(f"\n  ⚠️  WARNING: CSV doesn't contain coordinates!")
        print(f"     Need original shapefile (.shp) for spatial analysis")
        print(f"     Place 'dykes.shp' in data/raw/ for full functionality")
        
        return df
    
    def load_dunes_data(self) -> pd.DataFrame:
        """Load sand dunes data."""
        if 'dunes' not in self.available_data:
            print("  ⚠️  Dunes data not available")
            return None
        
        print("\n🏜️  Loading dunes data...")
        df = pd.read_csv(self.available_data['dunes'])
        
        print(f"  ✅ Loaded {len(df)} dune features")
        print(f"  ℹ️  Can be used to mask areas with recent cover")
        
        return df
    
    def create_training_dataset(self) -> Tuple[gpd.GeoDataFrame, dict]:
        """
        Create comprehensive training dataset with all available data.
        
        Returns:
            Tuple of (combined_gdf, data_dict)
        """
        print("\n" + "="*70)
        print("CREATING COMPREHENSIVE TRAINING DATASET")
        print("="*70)
        
        data_dict = {}
        
        # 1. Load gold deposits (required)
        deposits_gdf = self.load_gold_deposits()
        data_dict['deposits'] = deposits_gdf
        
        # 2. Load elevation data (has coordinates!)
        elevation_df = self.load_elevation_data()
        if elevation_df is not None:
            data_dict['elevation'] = elevation_df
        
        # 3. Load geology
        geology_df = self.load_geology_data()
        if geology_df is not None:
            data_dict['geology'] = geology_df
        
        # 4. Load faults (note: needs shapefiles)
        faults_df = self.load_faults_data()
        if faults_df is not None:
            data_dict['faults'] = faults_df
        
        # 5. Load dykes (note: needs shapefiles)
        dykes_df = self.load_dykes_data()
        if dykes_df is not None:
            data_dict['dykes'] = dykes_df
        
        # 6. Load dunes
        dunes_df = self.load_dunes_data()
        if dunes_df is not None:
            data_dict['dunes'] = dunes_df
        
        print("\n" + "="*70)
        print("DATA LOADING SUMMARY")
        print("="*70)
        print(f"✅ Gold Deposits: {len(deposits_gdf)} locations")
        print(f"{'✅' if elevation_df is not None else '❌'} Elevation: {len(elevation_df) if elevation_df is not None else 0} profiles")
        print(f"{'✅' if geology_df is not None else '❌'} Geology: {len(geology_df) if geology_df is not None else 0} units")
        print(f"{'⚠️' if faults_df is not None else '❌'} Faults: {len(faults_df) if faults_df is not None else 0} (needs shapefile)")
        print(f"{'⚠️' if dykes_df is not None else '❌'} Dykes: {len(dykes_df) if dykes_df is not None else 0} (needs shapefile)")
        print(f"{'✅' if dunes_df is not None else '❌'} Dunes: {len(dunes_df) if dunes_df is not None else 0} features")
        print("="*70)
        
        print("\n💡 RECOMMENDATIONS:")
        print("  1. ✅ Can use: Gold deposits + Elevation data immediately")
        print("  2. ⚠️  For faults/dykes: Need original .shp files with geometry")
        print("  3. ⚠️  For geology: May need shapefile for spatial join")
        print("  4. 📊 Will create synthetic geochemistry to supplement")
        
        return deposits_gdf, data_dict
    
    def get_study_area_bounds(self, deposits_gdf: gpd.GeoDataFrame, 
                              buffer_deg: float = 1.0) -> Tuple[float, float, float, float]:
        """Get bounding box for study area."""
        min_lon = deposits_gdf['longitude'].min() - buffer_deg
        max_lon = deposits_gdf['longitude'].max() + buffer_deg
        min_lat = deposits_gdf['latitude'].min() - buffer_deg
        max_lat = deposits_gdf['latitude'].max() + buffer_deg
        
        bounds = (min_lon, min_lat, max_lon, max_lat)
        
        print(f"\n📍 Study area bounds (with {buffer_deg}° buffer):")
        print(f"  Longitude: {min_lon:.3f}° to {max_lon:.3f}°")
        print(f"  Latitude: {min_lat:.3f}° to {max_lat:.3f}°")
        print(f"  Approximate area: {(max_lon-min_lon)*111*(max_lat-min_lat)*111:.0f} km²")
        
        return bounds


if __name__ == '__main__':
    # Test the loader
    loader = EnhancedNamibiaDataLoader()
    deposits_gdf, data_dict = loader.create_training_dataset()
    bounds = loader.get_study_area_bounds(deposits_gdf)
    
    print("\n✅ Enhanced data loader ready!")
    print(f"\nAvailable datasets: {list(data_dict.keys())}")
