"""
Data validation module for flight data quality checks.
"""
import logging
from typing import Dict, Tuple
import pandas as pd


class DataValidator:
    """Validates flight data quality and consistency."""
    
    def __init__(self):
        """Initialize the DataValidator."""
        self.logger = logging.getLogger(__name__)
        
        # Critical columns that must be present
        self.critical_columns = [
            'ECTRL ID',
            'ADEP',
            'ADEP Latitude',
            'ADEP Longitude',
            'ADES',
            'ADES Latitude',
            'ADES Longitude',
            'FILED OFF BLOCK TIME',
            'FILED ARRIVAL TIME',
            'ACTUAL ARRIVAL TIME',
            'ACTUAL OFF BLOCK TIME'
        ]
        
        # Valid coordinate ranges
        self.lat_range = (-90, 90)
        self.lon_range = (-180, 180)
    
    def validate(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """
        Validate data and return cleaned data with validation report.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Tuple of (validated DataFrame, validation report dict)
        """
        self.logger.info("Starting data validation")
        
        validation_report = {
            'initial_records': len(df),
            'missing_values': {},
            'coordinate_issues': {},
            'timestamp_issues': {},
            'duplicates': 0,
            'final_records': 0,
            'removed_records': 0
        }
        
        # Check missing values
        missing_report = self._check_missing_values(df)
        validation_report['missing_values'] = missing_report
        
        # Check data quality
        quality_report = self._check_data_quality(df)
        validation_report['coordinate_issues'] = quality_report.get('coordinates', {})
        validation_report['timestamp_issues'] = quality_report.get('timestamps', {})
        
        # Remove invalid records
        df_clean = self._remove_invalid_records(df)
        
        # Check and remove duplicates
        duplicates = df_clean.duplicated(subset=['ECTRL ID']).sum()
        validation_report['duplicates'] = int(duplicates)
        
        if duplicates > 0:
            self.logger.warning(f"Found {duplicates} duplicate records, removing...")
            df_clean = df_clean.drop_duplicates(subset=['ECTRL ID'], keep='first')
        
        validation_report['final_records'] = len(df_clean)
        validation_report['removed_records'] = validation_report['initial_records'] - validation_report['final_records']
        
        self.logger.info(f"Validation complete: {validation_report['removed_records']} records removed")
        self.logger.info(f"Final dataset: {validation_report['final_records']} records")
        
        return df_clean, validation_report
    
    def _check_missing_values(self, df: pd.DataFrame) -> Dict:
        """
        Check for missing values in all columns.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Dictionary with missing value statistics
        """
        self.logger.info("Checking missing values in all columns")
        
        missing_report = {
            'critical': {},
            'all_columns': {},
            'summary': {}
        }
        
        # Check critical columns first
        for col in self.critical_columns:
            if col in df.columns:
                missing_count = df[col].isna().sum()
                missing_pct = (missing_count / len(df)) * 100
                missing_report['critical'][col] = {
                    'count': int(missing_count),
                    'percentage': round(missing_pct, 2)
                }
                
                if missing_count > 0:
                    self.logger.error(f"CRITICAL - {col}: {missing_count} missing values ({missing_pct:.2f}%)")
            else:
                self.logger.error(f"CRITICAL - Column {col} not found in dataset")
                missing_report['critical'][col] = {'count': len(df), 'percentage': 100.0}
        
        # Check all columns
        total_missing = 0
        columns_with_missing = 0
        
        for col in df.columns:
            missing_count = df[col].isna().sum()
            if missing_count > 0:
                missing_pct = (missing_count / len(df)) * 100
                missing_report['all_columns'][col] = {
                    'count': int(missing_count),
                    'percentage': round(missing_pct, 2)
                }
                total_missing += missing_count
                columns_with_missing += 1
                
                # Log non-critical columns with missing values
                if col not in self.critical_columns:
                    if missing_pct > 50:
                        self.logger.warning(f"{col}: {missing_count} missing values ({missing_pct:.2f}%) - HIGH")
                    elif missing_pct > 10:
                        self.logger.warning(f"{col}: {missing_count} missing values ({missing_pct:.2f}%)")
                    else:
                        self.logger.info(f"{col}: {missing_count} missing values ({missing_pct:.2f}%)")
        
        # Summary statistics
        missing_report['summary'] = {
            'total_columns': len(df.columns),
            'columns_with_missing': columns_with_missing,
            'total_missing_values': int(total_missing),
            'total_cells': len(df) * len(df.columns),
            'overall_missing_percentage': round((total_missing / (len(df) * len(df.columns))) * 100, 2)
        }
        
        self.logger.info(f"Missing values summary:")
        self.logger.info(f"  Columns with missing values: {columns_with_missing}/{len(df.columns)}")
        self.logger.info(f"  Total missing values: {total_missing:,}")
        self.logger.info(f"  Overall missing percentage: {missing_report['summary']['overall_missing_percentage']:.2f}%")
        
        return missing_report
    
    def _check_data_quality(self, df: pd.DataFrame) -> Dict:
        """
        Check data quality and consistency.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Dictionary with quality check results
        """
        self.logger.info("Checking data quality")
        
        quality_report = {
            'coordinates': {},
            'timestamps': {}
        }
        
        # Validate coordinates
        coord_issues = self._validate_coordinates(df)
        quality_report['coordinates'] = coord_issues
        
        # Validate timestamp consistency
        timestamp_issues = self._validate_timestamps(df)
        quality_report['timestamps'] = timestamp_issues
        
        return quality_report
    
    def _validate_coordinates(self, df: pd.DataFrame) -> Dict:
        """
        Validate latitude and longitude ranges.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Dictionary with coordinate validation results
        """
        coord_report = {}
        
        # Check ADEP coordinates
        if 'ADEP Latitude' in df.columns:
            invalid_adep_lat = ((df['ADEP Latitude'] < self.lat_range[0]) | 
                               (df['ADEP Latitude'] > self.lat_range[1])).sum()
            coord_report['invalid_adep_latitude'] = int(invalid_adep_lat)
            if invalid_adep_lat > 0:
                self.logger.warning(f"Found {invalid_adep_lat} invalid ADEP latitude values")
        
        if 'ADEP Longitude' in df.columns:
            invalid_adep_lon = ((df['ADEP Longitude'] < self.lon_range[0]) | 
                               (df['ADEP Longitude'] > self.lon_range[1])).sum()
            coord_report['invalid_adep_longitude'] = int(invalid_adep_lon)
            if invalid_adep_lon > 0:
                self.logger.warning(f"Found {invalid_adep_lon} invalid ADEP longitude values")
        
        # Check ADES coordinates
        if 'ADES Latitude' in df.columns:
            invalid_ades_lat = ((df['ADES Latitude'] < self.lat_range[0]) | 
                               (df['ADES Latitude'] > self.lat_range[1])).sum()
            coord_report['invalid_ades_latitude'] = int(invalid_ades_lat)
            if invalid_ades_lat > 0:
                self.logger.warning(f"Found {invalid_ades_lat} invalid ADES latitude values")
        
        if 'ADES Longitude' in df.columns:
            invalid_ades_lon = ((df['ADES Longitude'] < self.lon_range[0]) | 
                               (df['ADES Longitude'] > self.lon_range[1])).sum()
            coord_report['invalid_ades_longitude'] = int(invalid_ades_lon)
            if invalid_ades_lon > 0:
                self.logger.warning(f"Found {invalid_ades_lon} invalid ADES longitude values")
        
        return coord_report
    
    def _validate_timestamps(self, df: pd.DataFrame) -> Dict:
        """
        Validate timestamp consistency (FILED ARRIVAL > FILED OFF BLOCK).
        
        Args:
            df: Input DataFrame
            
        Returns:
            Dictionary with timestamp validation results
        """
        timestamp_report = {}
        
        if 'FILED OFF BLOCK TIME' in df.columns and 'FILED ARRIVAL TIME' in df.columns:
            # Check if FILED ARRIVAL TIME is after FILED OFF BLOCK TIME
            invalid_timestamps = (df['FILED ARRIVAL TIME'] <= df['FILED OFF BLOCK TIME']).sum()
            timestamp_report['invalid_filed_times'] = int(invalid_timestamps)
            
            if invalid_timestamps > 0:
                self.logger.warning(f"Found {invalid_timestamps} records where FILED ARRIVAL TIME <= FILED OFF BLOCK TIME")
        
        if 'ACTUAL OFF BLOCK TIME' in df.columns and 'ACTUAL ARRIVAL TIME' in df.columns:
            # Check if ACTUAL ARRIVAL TIME is after ACTUAL OFF BLOCK TIME
            invalid_timestamps = (df['ACTUAL ARRIVAL TIME'] <= df['ACTUAL OFF BLOCK TIME']).sum()
            timestamp_report['invalid_filed_times'] = int(invalid_timestamps)
            
            if invalid_timestamps > 0:
                self.logger.warning(f"Found {invalid_timestamps} records where ACTUAL ARRIVAL TIME <= ACTUAL OFF BLOCK TIME")
        
        if 'ACTUAL OFF BLOCK TIME' in df.columns and 'ACTUAL ARRIVAL TIME' in df.columns:
            # Check if ACTUAL ARRIVAL TIME is reasonable (not too far in past/future)
            # This is a sanity check, not a strict requirement
            time_diff = (df['ACTUAL ARRIVAL TIME'] - df['ACTUAL OFF BLOCK TIME']).dt.total_seconds() / 3600
            unreasonable_times = ((time_diff < 0) | (time_diff > 24)).sum()
            timestamp_report['unreasonable_flight_durations'] = int(unreasonable_times)
            
            if unreasonable_times > 0:
                self.logger.warning(f"Found {unreasonable_times} records with unreasonable flight durations")
        
        return timestamp_report
    
    def _remove_invalid_records(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove records with critical data quality issues.
        Only removes rows, keeps all columns (including those with some missing values).
        
        Args:
            df: Input DataFrame
            
        Returns:
            Cleaned DataFrame with all original columns
        """
        self.logger.info("Removing invalid records based on critical columns")
        
        initial_count = len(df)
        
        # Start with a copy of all data
        df_clean = df.copy()
        
        # Remove records with missing critical columns
        for col in df.columns:
            if col in df_clean.columns:
                df_clean = df_clean[df_clean[col].notna()]
        
        # Remove records with invalid coordinates
        self.logger.info("Filtering records with invalid coordinates...")
        if 'ADEP Latitude' in df_clean.columns:
            before = len(df_clean)
            df_clean = df_clean[
                (df_clean['ADEP Latitude'] >= self.lat_range[0]) & 
                (df_clean['ADEP Latitude'] <= self.lat_range[1])
            ]
        
        if 'ADEP Longitude' in df_clean.columns:
            before = len(df_clean)
            df_clean = df_clean[
                (df_clean['ADEP Longitude'] >= self.lon_range[0]) & 
                (df_clean['ADEP Longitude'] <= self.lon_range[1])
            ]
        
        if 'ADES Latitude' in df_clean.columns:
            before = len(df_clean)
            df_clean = df_clean[
                (df_clean['ADES Latitude'] >= self.lat_range[0]) & 
                (df_clean['ADES Latitude'] <= self.lat_range[1])
            ]
        
        if 'ADES Longitude' in df_clean.columns:
            before = len(df_clean)
            df_clean = df_clean[
                (df_clean['ADES Longitude'] >= self.lon_range[0]) & 
                (df_clean['ADES Longitude'] <= self.lon_range[1])
            ]
        
        # Remove records with invalid timestamp ordering
        self.logger.info("Filtering records with invalid timestamps...")
        if 'FILED OFF BLOCK TIME' in df_clean.columns and 'FILED ARRIVAL TIME' in df_clean.columns:
            before = len(df_clean)
            df_clean = df_clean[df_clean['FILED ARRIVAL TIME'] > df_clean['FILED OFF BLOCK TIME']]
        
        if 'ACTUAL OFF BLOCK TIME' in df_clean.columns and 'ACTUAL ARRIVAL TIME' in df_clean.columns:
            before = len(df_clean)
            df_clean = df_clean[df_clean['ACTUAL ARRIVAL TIME'] > df_clean['ACTUAL OFF BLOCK TIME']]
        
        removed_count = initial_count - len(df_clean)
        if removed_count > 0:
            self.logger.info(f"Total removed: {removed_count} invalid records ({removed_count/initial_count*100:.2f}%)")
        else:
            self.logger.info("No invalid records found")
        
        return df_clean
