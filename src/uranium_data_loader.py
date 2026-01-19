"""
Uranium Data Loader for Namibia Geological Data

Loads uranium deposits (positive labels) and all geological features for prospectivity modeling.
"""

import pandas as pd
import geopandas as gpd
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, Optional, List
import warnings
warnings.filterwarnings('ignore')


class UraniumDataLoader:
    """
    Loads uranium deposits and all geological features for prospectivity modeling.
    """

    def __init__(self, data_dir: str = 'data'):
        """Initialize the uranium data loader."""
        self.data_dir = Path(data_dir)
        self.raw_data_dir = self.data_dir / 'raw'
        self.processed_data_dir = self.data_dir / 'processed'
        self.processed_data_dir.mkdir(exist_ok=True)

        # Available geological datasets
        self.geological_files = {
            'uranium': 'uranium.geojson',
            'faults': 'faults.geojson',
            'dykes': 'dykes.geojson',
            'etendeka_dykes': 'etendeka dykes.geojson',
            'gold_deposits': 'gold_deposits.geojson',
            'ministry_mines': 'ministry of mines.geojson',
            'sand_dunes': 'sand dune fields.geojson',
            'topology': 'topology.geojson',
            'elevation': 'elevation_horizontal.geojson'
        }

        self._check_available_files()

    def _check_available_files(self):
        """Check which geological data files are available."""
        print("\n" + "="*60)
        print("CHECKING AVAILABLE GEOLOGICAL DATA FILES")
        print("="*60)

        self.available_files = {}
        for key, filename in self.geological_files.items():
            filepath = self.raw_data_dir / filename
            if filepath.exists():
                self.available_files[key] = filepath
                print(f"  ✅ {key}: {filename}")
            else:
                print(f"  ❌ {key}: {filename} (not found)")

        print(f"\n📊 Available datasets: {len(self.available_files)}/{len(self.geological_files)}")
        print("="*60)

    def load_uranium_deposits(self) -> gpd.GeoDataFrame:
        """
        Load uranium deposits as positive labels.

        Returns:
            GeoDataFrame with uranium deposit locations
        """
        if 'uranium' not in self.available_files:
            raise FileNotFoundError("Uranium deposits file not found!")

        print("\n🔋 Loading Uranium Deposits (Positive Labels)...")
        gdf = gpd.read_file(self.available_files['uranium'])

        # Ensure proper CRS
        if gdf.crs is None or gdf.crs.to_epsg() != 4326:
            gdf = gdf.to_crs('EPSG:4326')

        # Extract coordinates (handle MultiPoint geometries)
        def get_coords(geom):
            if geom.geom_type == 'Point':
                return geom.x, geom.y
            elif geom.geom_type == 'MultiPoint':
                # Use the first point of the MultiPoint
                return geom.geoms[0].x, geom.geoms[0].y
            else:
                return None, None

        coords = gdf.geometry.apply(get_coords)
        gdf['longitude'] = coords.apply(lambda x: x[0])
        gdf['latitude'] = coords.apply(lambda x: x[1])

        # Add deposit type information
        if 'type' in gdf.columns:
            gdf['deposit_type'] = gdf['type']

        print(f"  ✅ Loaded {len(gdf)} uranium deposits")
        print(f"  📍 Spatial extent: {gdf['latitude'].min():.3f}° to {gdf['latitude'].max():.3f}°N")
        print(f"                    {gdf['longitude'].min():.3f}° to {gdf['longitude'].max():.3f}°E")

        # Show deposit type distribution
        if 'type' in gdf.columns:
            type_counts = gdf['type'].value_counts()
            print(f"  📊 Deposit types:")
            for deposit_type, count in type_counts.items():
                print(f"      - {deposit_type}: {count}")

        return gdf

    def load_all_geological_data(self) -> Dict[str, gpd.GeoDataFrame]:
        """
        Load all available geological feature datasets.

        Returns:
            Dictionary of GeoDataFrames with geological features
        """
        print("\n" + "="*60)
        print("LOADING GEOLOGICAL FEATURE DATASETS")
        print("="*60)

        geological_data = {}

        # Load each geological dataset
        loaders = {
            'faults': self._load_faults,
            'dykes': self._load_dykes,
            'etendeka_dykes': self._load_etendeka_dykes,
            'gold_deposits': self._load_gold_deposits,
            'ministry_mines': self._load_ministry_mines,
            'sand_dunes': self._load_sand_dunes,
            'topology': self._load_topology,
            'elevation': self._load_elevation
        }

        for dataset_name, loader_func in loaders.items():
            try:
                gdf = loader_func()
                if gdf is not None:
                    geological_data[dataset_name] = gdf
            except Exception as e:
                print(f"  ⚠️  Failed to load {dataset_name}: {e}")

        self._print_geological_summary(geological_data)
        return geological_data

    def _load_faults(self) -> Optional[gpd.GeoDataFrame]:
        """Load fault lines."""
        if 'faults' not in self.available_files:
            return None

        print("\n🔀 Loading Fault Lines...")
        gdf = gpd.read_file(self.available_files['faults'])

        # Convert to consistent CRS
        if gdf.crs and gdf.crs.to_epsg() != 4326:
            gdf = gdf.to_crs('EPSG:4326')

        print(f"  ✅ Loaded {len(gdf)} fault features")
        return gdf

    def _load_dykes(self) -> Optional[gpd.GeoDataFrame]:
        """Load dyke/intrusive rock data."""
        if 'dykes' not in self.available_files:
            return None

        print("\n💠 Loading Dykes...")
        gdf = gpd.read_file(self.available_files['dykes'])

        # Convert to consistent CRS
        if gdf.crs and gdf.crs.to_epsg() != 4326:
            gdf = gdf.to_crs('EPSG:4326')

        print(f"  ✅ Loaded {len(gdf)} dyke features")
        return gdf

    def _load_etendeka_dykes(self) -> Optional[gpd.GeoDataFrame]:
        """Load Etendeka dyke swarm data."""
        if 'etendeka_dykes' not in self.available_files:
            return None

        print("\n🌋 Loading Etendeka Dykes...")
        gdf = gpd.read_file(self.available_files['etendeka_dykes'])

        # Convert to consistent CRS
        if gdf.crs and gdf.crs.to_epsg() != 4326:
            gdf = gdf.to_crs('EPSG:4326')

        print(f"  ✅ Loaded {len(gdf)} Etendeka dyke features")
        return gdf

    def _load_gold_deposits(self) -> Optional[gpd.GeoDataFrame]:
        """Load gold deposits (for geological context)."""
        if 'gold_deposits' not in self.available_files:
            return None

        print("\n📍 Loading Gold Deposits (Context)...")
        gdf = gpd.read_file(self.available_files['gold_deposits'])

        # Convert to consistent CRS
        if gdf.crs and gdf.crs.to_epsg() != 4326:
            gdf = gdf.to_crs('EPSG:4326')

        # Extract coordinates (handle MultiPoint geometries)
        def get_coords(geom):
            if geom.geom_type == 'Point':
                return geom.x, geom.y
            elif geom.geom_type == 'MultiPoint':
                # Use the first point of the MultiPoint
                return geom.geoms[0].x, geom.geoms[0].y
            else:
                return None, None

        coords = gdf.geometry.apply(get_coords)
        gdf['longitude'] = coords.apply(lambda x: x[0])
        gdf['latitude'] = coords.apply(lambda x: x[1])

        print(f"  ✅ Loaded {len(gdf)} gold deposits")
        return gdf

    def _load_ministry_mines(self) -> Optional[gpd.GeoDataFrame]:
        """Load Ministry of Mines geological data."""
        if 'ministry_mines' not in self.available_files:
            return None

        print("\n🗺️  Loading Ministry of Mines Geology...")
        try:
            gdf = gpd.read_file(self.available_files['ministry_mines'])

            # Convert to consistent CRS
            if gdf.crs and gdf.crs.to_epsg() != 4326:
                gdf = gdf.to_crs('EPSG:4326')

            print(f"  ✅ Loaded {len(gdf)} geological units")

            # Show lithology distribution if available
            if 'LITHOSIMP' in gdf.columns:
                top_litho = gdf['LITHOSIMP'].value_counts().head(5)
                print(f"  🪨 Top lithologies:")
                for litho, count in top_litho.items():
                    print(f"      - {litho}: {count}")

            return gdf
        except Exception as e:
            print(f"  ⚠️  Could not load geology: {e}")
            return None

    def _load_sand_dunes(self) -> Optional[gpd.GeoDataFrame]:
        """Load sand dune fields."""
        if 'sand_dunes' not in self.available_files:
            return None

        print("\n🏜️  Loading Sand Dune Fields...")
        gdf = gpd.read_file(self.available_files['sand_dunes'])

        # Convert to consistent CRS
        if gdf.crs and gdf.crs.to_epsg() != 4326:
            gdf = gdf.to_crs('EPSG:4326')

        print(f"  ✅ Loaded {len(gdf)} dune features")
        print(f"  ℹ️  Used for masking recent sediment cover")
        return gdf

    def _load_topology(self) -> Optional[gpd.GeoDataFrame]:
        """Load topographic/elevation zones."""
        if 'topology' not in self.available_files:
            return None

        print("\n⛰️  Loading Topography...")
        try:
            gdf = gpd.read_file(self.available_files['topology'])

            print(f"  ✅ Loaded {len(gdf)} topographic features")

            # Show elevation ranges if available
            if 'RANGE' in gdf.columns:
                ranges = gdf['RANGE'].value_counts().head(3)
                print(f"  📊 Elevation ranges:")
                for rng, count in ranges.items():
                    print(f"      - {rng}m: {count} features")

            return gdf
        except Exception as e:
            print(f"  ⚠️  Could not load topology: {e}")
            return None

    def _load_elevation(self) -> Optional[gpd.GeoDataFrame]:
        """Load elevation horizontal data."""
        if 'elevation' not in self.available_files:
            return None

        print("\n📐 Loading Elevation (Horizontal)...")
        try:
            gdf = gpd.read_file(self.available_files['elevation'])
            print(f"  ✅ Loaded {len(gdf)} elevation features")
            return gdf
        except Exception as e:
            print(f"  ⚠️  Could not load elevation: {e}")
            return None

    def _print_geological_summary(self, geological_data: Dict[str, gpd.GeoDataFrame]):
        """Print summary of loaded geological data."""
        print("\n" + "="*60)
        print("GEOLOGICAL DATA LOADING SUMMARY")
        print("="*60)

        summary_data = []
        for name, gdf in geological_data.items():
            if gdf is not None:
                geom_type = gdf.geometry.geom_type.unique()[0] if len(gdf) > 0 else "Unknown"
                summary_data.append({
                    'Dataset': name.replace('_', ' ').title(),
                    'Features': len(gdf),
                    'Type': geom_type
                })

        if summary_data:
            summary_df = pd.DataFrame(summary_data)
            print(summary_df.to_string(index=False))
        else:
            print("No geological data loaded!")

        total_features = sum([len(gdf) for gdf in geological_data.values() if gdf is not None])
        print(f"\n📊 Total geological features: {total_features:,}")
        print("="*60)

    def get_study_area_bounds(self, buffer_deg: float = 1.0) -> Tuple[float, float, float, float]:
        """
        Get study area bounds based on uranium deposits.

        Args:
            buffer_deg: Buffer in degrees around deposits

        Returns:
            (min_lon, min_lat, max_lon, max_lat)
        """
        # Load uranium deposits if not already loaded
        try:
            uranium_gdf = self.load_uranium_deposits()
        except:
            print("⚠️  No uranium deposits loaded, using default Namibia bounds")
            return (12.0, -29.0, 26.0, -16.0)

        min_lon = uranium_gdf['longitude'].min() - buffer_deg
        max_lon = uranium_gdf['longitude'].max() + buffer_deg
        min_lat = uranium_gdf['latitude'].min() - buffer_deg
        max_lat = uranium_gdf['latitude'].max() + buffer_deg

        print(f"\n📍 Study Area Bounds (based on uranium deposits):")
        print(f"   Longitude: {min_lon:.3f}° to {max_lon:.3f}°E")
        print(f"   Latitude: {min_lat:.3f}° to {max_lat:.3f}°N")
        print(f"   Area: ~{(max_lon-min_lon)*111 * (max_lat-min_lat)*111:,.0f} km²")

        return (min_lon, min_lat, max_lon, max_lat)

    def create_training_grid(self, bounds: Tuple[float, float, float, float],
                           resolution: float = 0.05) -> gpd.GeoDataFrame:
        """
        Create a regular grid for training data.

        Args:
            bounds: (min_lon, min_lat, max_lon, max_lat)
            resolution: Grid cell size in degrees

        Returns:
            GeoDataFrame with grid cells
        """
        min_lon, min_lat, max_lon, max_lat = bounds

        print(f"\n🔳 Creating training grid (resolution: {resolution}°)...")

        # Create grid coordinates
        lon_coords = np.arange(min_lon, max_lon, resolution)
        lat_coords = np.arange(min_lat, max_lat, resolution)

        grid_cells = []
        for i, lat in enumerate(lat_coords[:-1]):
            for j, lon in enumerate(lon_coords[:-1]):
                # Create polygon for grid cell
                from shapely.geometry import Polygon
                polygon = Polygon([
                    (lon, lat),
                    (lon + resolution, lat),
                    (lon + resolution, lat + resolution),
                    (lon, lat + resolution)
                ])
                grid_cells.append({
                    'grid_id': f"{i}_{j}",
                    'longitude': lon + resolution/2,  # Center point
                    'latitude': lat + resolution/2,
                    'geometry': polygon
                })

        grid_gdf = gpd.GeoDataFrame(grid_cells, crs='EPSG:4326')

        print(f"  ✅ Created {len(grid_gdf)} grid cells")
        print(f"  📐 Grid dimensions: {len(lon_coords)-1} x {len(lat_coords)-1}")

        return grid_gdf

    def label_training_data(self, grid_gdf: gpd.GeoDataFrame,
                          uranium_deposits: gpd.GeoDataFrame,
                          buffer_distance: float = 1000) -> gpd.GeoDataFrame:
        """
        Label training data based on proximity to uranium deposits.

        Args:
            grid_gdf: Training grid
            uranium_deposits: Uranium deposit locations
            buffer_distance: Distance in meters to consider as positive

        Returns:
            Grid with uranium_present labels
        """
        print(f"\n🏷️  Labeling training data (buffer: {buffer_distance}m)...")

        # Create buffer around uranium deposits
        uranium_buffer = uranium_deposits.copy()
        uranium_buffer.geometry = uranium_buffer.geometry.buffer(buffer_distance / 111000)  # Convert meters to degrees (approx)

        # Find grid cells that intersect with uranium buffers
        grid_gdf['uranium_present'] = grid_gdf.geometry.intersects(
            uranium_buffer.geometry.unary_union
        ).astype(int)

        positive_cells = grid_gdf['uranium_present'].sum()
        total_cells = len(grid_gdf)

        print(f"  ✅ Labeled {total_cells} grid cells")
        print(f"  🔋 Positive cells (uranium present): {positive_cells}")
        print(f"  📊 Class balance: {positive_cells/total_cells:.1%} positive")

        return grid_gdf