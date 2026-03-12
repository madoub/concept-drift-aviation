"""
Data loading module for EUROCONTROL flight data.
"""
import logging
from pathlib import Path
from typing import List
import pandas as pd

class FlightDataLoader:
    """Loads and preprocesses EUROCONTROL flight data from CSV files."""
    
    def __init__(self, data_dir: str, years: List[int]):
        """
        Initialize the FlightDataLoader.
        
        Args:
            data_dir: Path to the data/Flights_20 directory
            years: List of years to load (e.g., [2019, 2020, 2022, 2023])
        """
        self.data_dir = Path(data_dir)
        self.years = years
        self.logger = logging.getLogger(__name__)
        
    def load_data(self) -> pd.DataFrame:
        """
        Load all CSV files for the specified years.
        
        Returns:
            Combined DataFrame with all flight data
        """
        self.logger.info(f"Starting data loading from {self.data_dir}")
        self.logger.info(f"Target years: {self.years}")
        
        all_dataframes = []
        csv_files = self._discover_csv_files()
        
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {self.data_dir}")
        
        self.logger.info(f"Found {len(csv_files)} CSV files to load")
        
        for csv_file in csv_files:
            try:
                # pandas automatically handles .csv.gz files with compression='infer'
                df = pd.read_csv(csv_file, compression='infer')
                self.logger.info(f"Loaded {len(df)} records from {csv_file.name}")
                all_dataframes.append(df)
            except Exception as e:
                self.logger.error(f"Error loading {csv_file}: {e}")
                continue
        
        if not all_dataframes:
            raise ValueError("No data could be loaded from any CSV files")
        
        # Combine all dataframes
        combined_df = pd.concat(all_dataframes, ignore_index=True)
        self.logger.info(f"Combined dataset: {len(combined_df)} total records")
        
        # Parse datetime columns
        combined_df = self._parse_datetime_columns(combined_df)
        
        self.logger.info(f"Final dataset: {len(combined_df)} records")
        
        return combined_df
    
    def _discover_csv_files(self) -> List[Path]:
        """
        Discover CSV files for the specified years.
        Supports both .csv and .csv.gz files.
        
        Returns:
            List of Path objects to CSV files
        """
        csv_files = []
        
        for year in self.years:
            self.logger.info(f"Searching for data files for year {year}")
            
            # Pattern: Flights_YYYYMMDD_YYYYMMDD.csv or .csv.gz
            patterns = [
                f"Flights_{year}*.csv",
                f"Flights_{year}*.csv.gz"
            ]
            
            for pattern in patterns:
                # Search in subdirectories (nested structure)
                for csv_dir in self.data_dir.glob(pattern):
                    if csv_dir.is_dir():
                        # Look for CSV file inside the directory
                        nested_csv = csv_dir / csv_dir.name
                        if nested_csv.exists():
                            csv_files.append(nested_csv)
                
                # Also search for direct CSV files
                for csv_file in self.data_dir.glob(pattern):
                    if csv_file.is_file():
                        csv_files.append(csv_file)
        
        return sorted(csv_files)
    
    def _parse_datetime_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Parse datetime columns to datetime objects.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with parsed datetime columns
        """
        datetime_columns = [
            'FILED OFF BLOCK TIME',
            'FILED ARRIVAL TIME',
            'ACTUAL ARRIVAL TIME',
            'ACTUAL OFF BLOCK TIME'
        ]
        
        self.logger.info("Parsing datetime columns")
        
        for col in datetime_columns:
            if col in df.columns:
                try:
                    df[col] = pd.to_datetime(df[col], format='%d-%m-%Y %H:%M:%S', errors='coerce')
                    n_invalid = df[col].isna().sum()
                    if n_invalid > 0:
                        self.logger.warning(f"{col}: {n_invalid} invalid datetime values")
                except Exception as e:
                    self.logger.error(f"Error parsing {col}: {e}")
            else:
                self.logger.warning(f"Column {col} not found in dataset")
        
        return df
    

