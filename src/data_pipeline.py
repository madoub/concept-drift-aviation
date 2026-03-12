"""
End-to-end data loading and validation pipeline.
"""
import sys
import logging
import json

from pathlib import Path
from typing import Dict, Tuple

import pandas as pd

from src.data_loader import FlightDataLoader
from src.data_validator import DataValidator

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))




class DataPipeline:
    """Orchestrates data loading, validation, and storage."""
    
    def __init__(self, data_dir: str, years: list, output_dir: str = "data/processed"):
        """
        Initialize the DataPipeline.
        
        Args:
            data_dir: Path to the raw data directory
            years: List of years to load
            output_dir: Directory to save processed data
        """
        self.data_loader = FlightDataLoader(data_dir, years)
        self.data_validator = DataValidator()
        self.output_dir = Path(output_dir)
        self.logger = logging.getLogger(__name__)
        
        # Create output directory if it doesn't exist
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def run(self, save_format: str = "parquet") -> Tuple[pd.DataFrame, Dict]:
        """
        Run the complete data loading and validation pipeline.
        
        Args:
            save_format: Format to save data ('parquet' or 'csv')
            
        Returns:
            Tuple of (validated DataFrame, validation report)
        """
        self.logger.info("=" * 80)
        self.logger.info("Starting Data Loading and Validation Pipeline")
        self.logger.info("=" * 80)
        
        # Step 1: Load data
        self.logger.info("\n[Step 1/3] Loading data...")
        df_raw = self.data_loader.load_data()
        
        # Step 2: Validate data
        self.logger.info("\n[Step 2/3] Validating data...")
        df_validated, validation_report = self.data_validator.validate(df_raw)
        
        # Step 3: Save validated data
        self.logger.info("\n[Step 3/3] Saving validated data...")
        self._save_data(df_validated, validation_report, save_format)
        
        self.logger.info("\n" + "=" * 80)
        self.logger.info("Pipeline completed successfully!")
        self.logger.info(f"Final dataset: {len(df_validated)} records")
        self.logger.info(f"Data saved to: {self.output_dir}")
        self.logger.info("=" * 80)
        
        return df_validated, validation_report
    
    def _save_data(self, df: pd.DataFrame, validation_report: Dict, save_format: str):
        """
        Save validated data to intermediate format.
        
        Args:
            df: Validated DataFrame
            validation_report: Validation report dictionary
            save_format: Format to save ('parquet' or 'csv')
        """
        # Save data
        if save_format == "parquet":
            output_file = self.output_dir / "flights_validated.parquet"
            df.to_parquet(output_file, index=False, engine='pyarrow')
            self.logger.info(f"Saved data to {output_file}")
        elif save_format == "csv":
            output_file = self.output_dir / "flights_validated.csv"
            df.to_csv(output_file, index=False)
            self.logger.info(f"Saved data to {output_file}")
        else:
            raise ValueError(f"Unsupported save format: {save_format}")
        
        # Save validation report
        report_file = self.output_dir / "validation_report.json"
        with open(report_file, 'w') as f:
            json.dump(validation_report, f, indent=2)
        self.logger.info(f"Saved validation report to {report_file}")
        
        # Save summary statistics
        self._save_summary_statistics(df)
    
    def _save_summary_statistics(self, df: pd.DataFrame):
        """
        Save summary statistics of the validated data.
        
        Args:
            df: Validated DataFrame
        """
        stats_file = self.output_dir / "data_summary.txt"
        
        with open(stats_file, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("Flight Data Summary Statistics\n")
            f.write("=" * 80 + "\n\n")
            
            f.write(f"Total Records: {len(df)}\n\n")
            
            # Date range
            if 'FILED OFF BLOCK TIME' in df.columns:
                min_date = df['FILED OFF BLOCK TIME'].min()
                max_date = df['FILED OFF BLOCK TIME'].max()
                f.write(f"Date Range: {min_date} to {max_date}\n\n")
            
            # Unique values
            f.write("Unique Values:\n")
            for col in ['ADEP', 'ADES', 'AC Type', 'AC Operator', 'ICAO Flight Type', 'STATFOR Market Segment']:
                if col in df.columns:
                    unique_count = df[col].nunique()
                    f.write(f"  {col}: {unique_count}\n")
            
            f.write("\n" + "=" * 80 + "\n")
            f.write("Column Information\n")
            f.write("=" * 80 + "\n\n")
                    
        self.logger.info(f"Saved summary statistics to {stats_file}")


def setup_logging(log_level: str = "INFO", log_file: str = None):
    """
    Setup logging configuration.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_file: Optional log file path
    """
    log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    handlers = [logging.StreamHandler()]
    
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format=log_format,
        handlers=handlers
    )
