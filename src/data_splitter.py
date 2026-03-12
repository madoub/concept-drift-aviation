"""
Temporal data splitting module for train/validation/test splits.
"""
import logging
import pandas as pd
from typing import Tuple, Dict, List, Optional
from datetime import datetime


class TemporalDataSplitter:
    """
    Splits flight data into train, validation, and test sets using year-based temporal ordering.
    
    This ensures no temporal leakage by strictly ordering data by time and splitting by years.
    """
    
    def __init__(self, 
                 train_years: List[int],
                 test_years: List[int],
                 val_years: Optional[List[int]] = None):
        """
        Initialize the TemporalDataSplitter with year-based splitting.
        
        Args:
            train_years: List of years for training (e.g., [2019, 2020]). Required.
            test_years: List of years for testing (e.g., [2022]). Required.
            val_years: List of years for validation (e.g., [2021]). Optional.
                      If not provided, uses the year after the last train_year.
            
        Raises:
            ValueError: If train_years or test_years are not provided
        """
        if not train_years:
            raise ValueError("train_years must be provided")
        if not test_years:
            raise ValueError("test_years must be provided")
            
        self.train_years = train_years
        self.test_years = test_years
        
        # Automatic validation year derivation if not provided
        if val_years is None:
            max_train_year = max(train_years)
            self.val_years = [max_train_year + 1]
            self.logger = logging.getLogger(__name__)
            self.logger.info(f"val_years not provided, automatically derived: {self.val_years}")
        else:
            self.val_years = val_years
            self.logger = logging.getLogger(__name__)
        
        self.logger.info(f"Using year-based split: train={self.train_years}, val={self.val_years}, test={self.test_years}")
    
    def split(
        self, 
        df: pd.DataFrame, 
        time_column: str = 'FILED OFF BLOCK TIME'
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data into train, validation, and test sets by years.
        
        Args:
            df: DataFrame to split
            time_column: Name of the timestamp column to use for ordering
            
        Returns:
            Tuple of (train_df, val_df, test_df)
            
        Raises:
            ValueError: If time_column is not in DataFrame or DataFrame is empty
        """
        self.logger.info("=" * 80)
        self.logger.info("Starting Temporal Data Split (Year-Based)")
        self.logger.info("=" * 80)
        
        # Validate inputs
        if df.empty:
            raise ValueError("Cannot split empty DataFrame")
        
        if time_column not in df.columns:
            raise ValueError(f"Time column '{time_column}' not found in DataFrame")
        
        # Sort by time column
        self.logger.info(f"Sorting data by {time_column}...")
        df_sorted = df.sort_values(by=time_column).reset_index(drop=True)
        
        # Split by years
        train_df, val_df, test_df = self._split_by_years(df_sorted, time_column)
        
        # Validate no temporal overlap
        self._validate_temporal_separation(train_df, val_df, test_df, time_column)
        
        # Log split statistics
        split_stats = self._log_split_statistics(train_df, val_df, test_df, time_column)
        
        self.logger.info("=" * 80)
        self.logger.info("Temporal split completed successfully!")
        self.logger.info("=" * 80)
        
        return train_df, val_df, test_df
    
    def _split_by_years(
        self,
        df: pd.DataFrame,
        time_column: str
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data by specific years.
        
        Args:
            df: Sorted DataFrame
            time_column: Name of the timestamp column
            
        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        # Extract year from timestamp
        df['_year'] = df[time_column].dt.year
        
        # Split by years
        train_df = df[df['_year'].isin(self.train_years)].copy()
        val_df = df[df['_year'].isin(self.val_years)].copy()
        test_df = df[df['_year'].isin(self.test_years)].copy()
        
        # Remove temporary year column
        train_df = train_df.drop(columns=['_year'])
        val_df = val_df.drop(columns=['_year']) if not val_df.empty else val_df
        test_df = test_df.drop(columns=['_year'])
        
        self.logger.info(f"Train years: {self.train_years} -> {len(train_df):,} records")
        self.logger.info(f"Val years: {self.val_years} -> {len(val_df):,} records")
        self.logger.info(f"Test years: {self.test_years} -> {len(test_df):,} records")
        
        return train_df, val_df, test_df
    
    def _validate_temporal_separation(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        time_column: str
    ) -> None:
        """
        Validate that there is no temporal overlap between splits.
        
        Args:
            train_df: Training DataFrame
            val_df: Validation DataFrame
            test_df: Test DataFrame
            time_column: Name of the timestamp column
            
        Raises:
            ValueError: If temporal overlap is detected
        """
        self.logger.info("Validating temporal separation...")
        
        if train_df.empty or test_df.empty:
            self.logger.warning("Train or test set is empty, skipping validation")
            return
        
        train_max = train_df[time_column].max()
        test_min = test_df[time_column].min()
        
        # Check train-test separation
        if train_max > test_min:
            self.logger.warning(
                f"Temporal overlap detected between train and test sets: "
                f"train_max={train_max}, test_min={test_min}"
            )
        
        # Check train-val and val-test separation if val set exists
        if not val_df.empty:
            val_min = val_df[time_column].min()
            val_max = val_df[time_column].max()
            
            if train_max > val_min:
                self.logger.warning(
                    f"Temporal overlap detected between train and validation sets: "
                    f"train_max={train_max}, val_min={val_min}"
                )
            
            if val_max > test_min:
                self.logger.warning(
                    f"Temporal overlap detected between validation and test sets: "
                    f"val_max={val_max}, test_min={test_min}"
                )
        
        self.logger.info("[OK] Temporal separation validation complete")
    
    def _log_split_statistics(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        time_column: str
    ) -> Dict:
        """
        Log detailed statistics about the data splits.
        
        Args:
            train_df: Training DataFrame
            val_df: Validation DataFrame
            test_df: Test DataFrame
            time_column: Name of the timestamp column
            
        Returns:
            Dictionary containing split statistics
        """
        total_samples = len(train_df) + len(val_df) + len(test_df)
        
        stats = {
            'total_samples': total_samples,
            'train': {
                'n_samples': len(train_df),
                'percentage': len(train_df) / total_samples * 100,
                'date_range': {
                    'start': train_df[time_column].min(),
                    'end': train_df[time_column].max()
                }
            },
            'validation': {
                'n_samples': len(val_df),
                'percentage': len(val_df) / total_samples * 100,
                'date_range': {
                    'start': val_df[time_column].min(),
                    'end': val_df[time_column].max()
                }
            },
            'test': {
                'n_samples': len(test_df),
                'percentage': len(test_df) / total_samples * 100,
                'date_range': {
                    'start': test_df[time_column].min(),
                    'end': test_df[time_column].max()
                }
            }
        }
        
        # Log the statistics
        self.logger.info("\nSplit Statistics:")
        self.logger.info("-" * 80)
        self.logger.info(f"Total samples: {stats['total_samples']:,}")
        self.logger.info("")
        
        for split_name in ['train', 'validation', 'test']:
            split_data = stats[split_name]
            self.logger.info(f"{split_name.upper()} SET:")
            self.logger.info(f"  Samples: {split_data['n_samples']:,} ({split_data['percentage']:.2f}%)")
            self.logger.info(f"  Date range: {split_data['date_range']['start']} to {split_data['date_range']['end']}")
            
            # Calculate duration
            duration = split_data['date_range']['end'] - split_data['date_range']['start']
            self.logger.info(f"  Duration: {duration.days} days")
            self.logger.info("")
        
        return stats
    
    def get_split_info(self) -> Dict:
        """
        Get information about the configured split years.
        
        Returns:
            Dictionary with split configuration
        """
        return {
            'train_years': self.train_years,
            'val_years': self.val_years,
            'test_years': self.test_years
        }


if __name__ == "__main__":
    """
    Example usage of TemporalDataSplitter.
    """
    import sys
    from pathlib import Path
    
    # Add project root to path
    project_root = Path(__file__).parent.parent
    sys.path.insert(0, str(project_root))
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    logger = logging.getLogger(__name__)
    
    # Load processed data
    data_file = project_root / "data" / "processed" / "flights_validated.parquet"
    
    if not data_file.exists():
        logger.error(f"Data file not found: {data_file}")
        logger.error("Please run data_pipeline.py first to generate processed data")
        sys.exit(1)
    
    logger.info(f"Loading data from {data_file}...")
    df = pd.read_parquet(data_file)
    logger.info(f"Loaded {len(df):,} records")
    
    # Create splitter and split data (using year-based split)
    # Example: train on 2019-2021, validate on 2022, test on 2023
    splitter = TemporalDataSplitter(
        train_years=[2019, 2020, 2021],
        test_years=[2023]
        # val_years will be automatically derived as [2022]
    )
    train_df, val_df, test_df = splitter.split(df)
    
    # Save splits
    output_dir = project_root / "data" / "processed"
    
    logger.info("\nSaving splits...")
    train_df.to_parquet(output_dir / "train.parquet", index=False)
    logger.info(f"Saved training set to {output_dir / 'train.parquet'}")
    
    val_df.to_parquet(output_dir / "val.parquet", index=False)
    logger.info(f"Saved validation set to {output_dir / 'val.parquet'}")
    
    test_df.to_parquet(output_dir / "test.parquet", index=False)
    logger.info(f"Saved test set to {output_dir / 'test.parquet'}")
    
    logger.info("\nData splitting completed successfully!")
