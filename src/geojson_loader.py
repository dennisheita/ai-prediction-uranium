"""
GeoJSON Data Loader for Namibia Gold Prospectivity Model

Loads and processes all GeoJSON geological data files.
"""

import pandas as pd
import geopandas as gpd
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class NamibiaGeoJSONLoader:
    """
    Comprehensive loader for all Namibia geological GeoJSON data.
    """
    
    def __init__(self, data_dir: str = 'data/raw'):
        """Initialize the GeoJSON loader."""
        self.data_dir = Path(data_dir)
        self.data = {}
        
    def load_all_data(self) -> Dict[str, gpd.GeoDataFrame]:
        """
        Load all available GeoJSON files.
        
        Returns:
            Dictionary of DataFrames with all geological data
        """
        print("="*70)
        print("LOADING NAMIBIA GEOLOGICAL DATA")
        print("="*70)
        
        # Load each dataset
        self.data['gold_deposits'] = self.load_gold_deposits()
        self.data['faults'] = self.load_faults()
        self.data['dykes'] = self.load_dykes()
        self.data['etendeka_dykes'] = self.load_etendeka_dykes()
        self.data['geology'] = self.load_geology()
        self.data['topology'] = self.load_topology()
        self.data['dunes'] = self.load_dunes()
        self.data['elevation'] = self.load_elevation()
        
        self._print_summary()
        
        return self.data
    
    def load_gold_deposits(self) -> gpd.GeoDataFrame:
        """Load gold deposits."""
        filepath = self.data_dir / 'gold_deposits.geojson'
        
        if not filepath.exists():
            print("\n❌ Gold deposits file not found!")
            return None
        
        print("\n📍 Loading Gold Deposits...")
        gdf = gpd.read_file(filepath)
        
        # Ensure in WGS84
        if gdf.crs is None or gdf.crs.to_epsg() != 4326:
            gdf = gdf.to_crs('EPSG:4326')
        
        # Extract coordinates
        gdf['longitude'] = gdf.geometry.x
        gdf['latitude'] = gdf.geometry.y
        
        print(f"   ✅ Loaded {len(gdf)} gold deposits")
        print(f"   📍 Extent: {gdf['latitude'].min():.2f}° to {gdf['latitude'].max():.2f}°N")
        print(f"            {gdf['longitude'].min():.2f}° to {gdf['longitude'].max():.2f}°E")
        
        return gdf
    
    def load_faults(self) -> gpd.GeoDataFrame:
        """Load fault lines."""
        filepath = self.data_dir / 'faults.geojson'
        
        if not filepath.exists():
            print("\n⚠️  Faults file not found")
            return None
        
        print("\n🔀 Loading Faults...")
        gdf = gpd.read_file(filepath)
        
        # Convert to WGS84 for consistency
        if gdf.crs.to_epsg() != 4326:
            gdf = gdf.to_crs('EPSG:4326')
        
        print(f"   ✅ Loaded {len(gdf)} fault lines")
        
        if 'TYPE' in gdf.columns:
            fault_types = gdf['TYPE'].value_counts()
            print(f"   📊 Types:")
            for ftype, count in fault_types.items():
                print(f"      - {ftype}: {count}")
        
        return gdf
    
    def load_dykes(self) -> gpd.GeoDataFrame:
        """Load dyke/intrusive rock data."""
        filepath = self.data_dir / 'dykes.geojson'
        
        if not filepath.exists():
            print("\n⚠️  Dykes file not found")
            return None
        
        print("\n💠 Loading Dykes...")
        gdf = gpd.read_file(filepath)
        
        # Convert to WGS84
        if gdf.crs.to_epsg() != 4326:
            gdf = gdf.to_crs('EPSG:4326')
        
        print(f"   ✅ Loaded {len(gdf)} dyke features")
        
        if 'LITHOLOGY' in gdf.columns:
            print(f"   🪨 Lithology: {gdf['LITHOLOGY'].unique()[0]}")
        
        if 'LENGTH' in gdf.columns:
            total_length = gdf['LENGTH'].sum()
            print(f"   📏 Total length: {total_length:,.0f} units")
        
        return gdf
    
    def load_etendeka_dykes(self) -> gpd.GeoDataFrame:
        """Load Etendeka dyke swarm data."""
        filepath = self.data_dir / 'etendeka dykes.geojson'
        
        if not filepath.exists():
            print("\n⚠️  Etendeka dykes file not found")
            return None
        
        print("\n🌋 Loading Etendeka Dykes...")
        gdf = gpd.read_file(filepath)
        
        # Convert to WGS84
        if gdf.crs and gdf.crs.to_epsg() != 4326:
            gdf = gdf.to_crs('EPSG:4326')
        
        print(f"   ✅ Loaded {len(gdf)} Etendeka dyke features")
        
        return gdf
    
    def load_geology(self) -> gpd.GeoDataFrame:
        """Load Ministry of Mines geology data."""
        filepath = self.data_dir / 'ministry of mines.geojson'
        
        if not filepath.exists():
            print("\n⚠️  Geology file not found")
            return None
        
        print("\n🗺️  Loading Geology (Ministry of Mines)...")
        try:
            gdf = gpd.read_file(filepath)
            
            # Convert to WGS84
            if gdf.crs and gdf.crs.to_epsg() != 4326:
                gdf = gdf.to_crs('EPSG:4326')
            
            print(f"   ✅ Loaded {len(gdf)} geological units")
            
            # Show key lithologies if available
            if 'LITHOSIMP' in gdf.columns:
                top_litho = gdf['LITHOSIMP'].value_counts().head(3)
                print(f"   🪨 Top lithologies:")
                for litho, count in top_litho.items():
                    print(f"      - {litho}: {count}")
            
            return gdf
        except Exception as e:
            print(f"   ⚠️  Could not load geology: {e}")
            return None
    
    def load_topology(self) -> gpd.GeoDataFrame:
        """Load topographic/elevation zones."""
        filepath = self.data_dir / 'topology.geojson'
        
        if not filepath.exists():
            print("\n⚠️  Topology file not found")
            return None
        
        print("\n⛰️  Loading Topography...")
        try:
            gdf = gpd.read_file(filepath)
            
            print(f"   ✅ Loaded {len(gdf)} topographic features")
            
            if 'RANGE' in gdf.columns:
                ranges = gdf['RANGE'].value_counts().head(3)
                print(f"   📊 Elevation ranges:")
                for rng, count in ranges.items():
                    print(f"      - {rng}m: {count} features")
            
            return gdf
        except Exception as e:
            print(f"   ⚠️  Could not load topology: {e}")
            return None
    
    def load_dunes(self) -> gpd.GeoDataFrame:
        """Load sand dune fields."""
        filepath = self.data_dir / 'sand dune fields.geojson'
        
        if not filepath.exists():
            print("\n⚠️  Dunes file not found")
            return None
        
        print("\n🏜️  Loading Sand Dune Fields...")
        gdf = gpd.read_file(filepath)
        
        print(f"   ✅ Loaded {len(gdf)} dune features")
        print(f"   ℹ️  Used for masking areas with recent sediment cover")
        
        return gdf
    
    def load_elevation(self) -> gpd.GeoDataFrame:
        """Load elevation horizontal data."""
        filepath = self.data_dir / 'elevation_horizontal.geojson'
        
        if not filepath.exists():
            print("\n⚠️  Elevation horizontal file not found")
            return None
        
        print("\n📐 Loading Elevation (Horizontal)...")
        try:
            gdf = gpd.read_file(filepath)
            print(f"   ✅ Loaded {len(gdf)} elevation features")
            return gdf
        except Exception as e:
            print(f"   ⚠️  Could not load elevation: {e}")
            return None
    
    def _print_summary(self):
        """Print summary of loaded data."""
        print("\n" + "="*70)
        print("DATA LOADING SUMMARY")
        print("="*70)
        
        summary = []
        for name, gdf in self.data.items():
            if gdf is not None:
                status = "✅"
                count = len(gdf)
                geom_type = gdf.geometry.geom_type.unique()[0] if len(gdf) > 0 else "Unknown"
            else:
                status = "❌"
                count = 0
                geom_type = "N/A"
            
            summary.append({
                'Dataset': name.replace('_', ' ').title(),
                'Status': status,
                'Features': count,
                'Type': geom_type
            })
        
        summary_df = pd.DataFrame(summary)
        print(summary_df.to_string(index=False))
        
        print("\n" + "="*70)
        
        # Count total features
        total = sum([len(gdf) for gdf in self.data.values() if gdf is not None])
        loaded = sum([1 for gdf in self.data.values() if gdf is not None])
        
        print(f"✅ Loaded {loaded}/{len(self.data)} datasets")
        print(f"📊 Total features: {total:,}")
        print("="*70)
    
    def get_study_area_bounds(self, buffer_deg: float = 0.5) -> Tuple[float, float, float, float]:
        """
        Get study area bounds based on gold deposits.
        
        Args:
            buffer_deg: Buffer in degrees around deposits
            
        Returns:
            (min_lon, min_lat, max_lon, max_lat)
        """
        deposits = self.data.get('gold_deposits')
        
        if deposits is None:
            print("⚠️  No gold deposits loaded, using default Namibia bounds")
            return (13.0, -28.0, 25.0, -17.0)
        
        min_lon = deposits['longitude'].min() - buffer_deg
        max_lon = deposits['longitude'].max() + buffer_deg
        min_lat = deposits['latitude'].min() - buffer_deg
        max_lat = deposits['latitude'].max() + buffer_deg
        
        print(f"\n📍 Study Area Bounds:")
        print(f"   Longitude: {min_lon:.3f}° to {max_lon:.3f}°E")
        print(f"   Latitude: {min_lat:.3f}° to {max_lat:.3f}°N")
        print(f"   Area: ~{(max_lon-min_lon)*111 * (max_lat-min_lat)*111:,.0f} km²")
        
        return (min_lon, min_lat, max_lon, max_lat)


if __name__ == '__main__':
    # Test the loader
    loader = NamibiaGeoJSONLoader()
    data = loader.load_all_data()
    bounds = loader.get_study_area_bounds()
    
    print("\n✅ GeoJSON loader ready!")
    print(f"Loaded datasets: {[k for k, v in data.items() if v is not None]}")
