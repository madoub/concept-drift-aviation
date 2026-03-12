"""
Feature engineering module for flight delay prediction.
"""
import logging
from typing import Dict, Optional, List, Tuple
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import TargetEncoder, OneHotEncoder

class FlightFeatureEngineer:
    """Orchestrates feature engineering for flight delay prediction."""
    
    # High-cardinality columns for target encoding
    HIGH_CARDINALITY_COLS = ['AC Type', 'AC Operator', 'ADEP', 'ADES']
    
    # Low-cardinality columns for one-hot encoding
    LOW_CARDINALITY_COLS = ['ICAO Flight Type', 'STATFOR Market Segment']
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the FlightFeatureEngineer.
        
        Args:
            config: Configuration dictionary for feature engineering
        """
        self.logger = logging.getLogger(__name__)
        self.config = config or {}
        
        # scikit-learn encoders
        self.target_encoder: Optional[TargetEncoder] = None
        self.onehot_encoder: Optional[OneHotEncoder] = None
        
        # Storage for feature stats
        self.feature_stats = {}
        self.is_fitted = False
        
        # Store column names for one-hot encoded features
        self._onehot_feature_names: List[str] = []
        
    def fit_transform(self, df: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """
        Fit transformers on training data and transform.
        
        Args:
            df: Input DataFrame with raw flight data
            y: Target variable for target encoding
            
        Returns:
            Transformed feature DataFrame
        """
        self.logger.info("Fitting and transforming features on training data")
        
        df_features = df.copy()
        
        # Drop ECTRL ID if present
        if 'ECTRL ID' in df_features.columns:
            df_features = df_features.drop(columns=['ECTRL ID'])
        
        # Create temporal features
        df_features = self._create_temporal_features(df_features)
        
        # Create geographical features
        df_features = self._create_geographic_features(df_features)

        # Create flight-specific features
        df_features = self._create_flight_features(df_features)
        
        # Encode categorical features (fit on training data)
        df_features = self._encode_categorical_features(df_features, y, fit=True)
        
        # Retain only numeric + encoded columns
        df_features = self._retain_numeric_and_encoded(df_features)
        self.logger.info("Transformed features: %d numeric features retained", len(df_features.columns))
        
        self.is_fitted = True
        
        return df_features
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform new data using fitted transformers.
        
        Args:
            df: Input DataFrame with raw flight data
            
        Returns:
            Transformed feature DataFrame
        """
        if not self.is_fitted:
            raise ValueError("FeatureEngineer must be fitted before transform. Use fit_transform() first.")
        
        self.logger.info("Transforming features on new data")
        
        df_features = df.copy()
        
        # Drop ECTRL ID if present
        if 'ECTRL ID' in df_features.columns:
            df_features = df_features.drop(columns=['ECTRL ID'])
        
        # Create temporal features
        df_features = self._create_temporal_features(df_features)

        # Create geographical features
        df_features = self._create_geographic_features(df_features)
        
        # Create flight-specific features
        df_features = self._create_flight_features(df_features)
        
        # Encode categorical features (use fitted encoders)
        df_features = self._encode_categorical_features(df_features, fit=False)
        
        # Retain only numeric + encoded columns
        df_features = self._retain_numeric_and_encoded(df_features)
        self.logger.info("Transformed features: %d numeric features retained", len(df_features.columns))
        
        return df_features

    def create_label(self, df: pd.DataFrame) -> pd.Series:
        """
        Create the target label (Arrival Delay in minutes).
        Label = ACTUAL ARRIVAL TIME - FILED ARRIVAL TIME
        
        Args:
            df: Input DataFrame
            
        Returns:
            Series containing the target variable (delay in minutes)
        """
        self.logger.info("Creating label (arrival delay)")
        
        if 'ACTUAL ARRIVAL TIME' not in df.columns or 'FILED ARRIVAL TIME' not in df.columns:
            raise ValueError("Required columns for label creation not found: ACTUAL ARRIVAL TIME, FILED ARRIVAL TIME")
            
        # Calculate delay in minutes
        delay = (df['ACTUAL ARRIVAL TIME'] - df['FILED ARRIVAL TIME']).dt.total_seconds() / 60.0
        
        self.logger.info(f"Label: {len(delay):,} records. Range: {delay.min():.1f} to {delay.max():.1f} minutes")
        
        return delay

    def _create_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create temporal features.
        
        Creates the following features:
        - hour_of_day: Hour (0-23)
        - day_of_week: Day of week (0=Monday, 6=Sunday)
        - month: Month (1-12)
        - season: Season (0=Winter, 1=Spring, 2=Summer, 3=Fall)
        - is_weekend: Boolean indicating weekend
        - hour_sin, hour_cos: Cyclical encoding of hour
        - day_of_week_sin, day_of_week_cos: Cyclical encoding of day of week
        - month_sin, month_cos: Cyclical encoding of month
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with temporal features added
        """
        if 'FILED OFF BLOCK TIME' not in df.columns:
            raise ValueError("Required column for temporal features not found: FILED OFF BLOCK TIME")
        
        # Extract basic temporal features (cast to float for MLflow schema compatibility)
        df['hour_of_day'] = df['FILED OFF BLOCK TIME'].dt.hour.astype(float)
        df['day_of_week'] = df['FILED OFF BLOCK TIME'].dt.dayofweek.astype(float)  # 0=Monday, 6=Sunday
        df['month'] = df['FILED OFF BLOCK TIME'].dt.month.astype(float)
        
        # Create season feature (0=Winter, 1=Spring, 2=Summer, 3=Fall)
        df['season'] = ((df['month'] % 12) // 3).astype(int).astype(float)
        
        # Create is_weekend feature (Saturday=5, Sunday=6)
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int).astype(float)
        
        # Create cyclical encodings for temporal features
        # This helps the model understand that hour 23 is close to hour 0
        
        # Hour cyclical encoding (24 hours)
        df['hour_sin'] = np.sin(2 * np.pi * df['hour_of_day'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour_of_day'] / 24)
        
        # Day of week cyclical encoding (7 days)
        df['day_of_week_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_of_week_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        
        # Month cyclical encoding (12 months)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

        # Drop old features
        df = df.drop(columns=['hour_of_day', 'day_of_week', 'month'])
        
        self.logger.info("Created 11 temporal features (hour, day, month, season, weekend + cyclical encodings)")
        
        return df
    
    def _create_geographic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create geographic features from airport coordinates.
        
        Creates the following features:
        - great_circle_distance: Distance between departure and arrival airports (km)
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with geographic features added
        """
        required_cols = ['ADEP Latitude', 'ADEP Longitude', 'ADES Latitude', 'ADES Longitude']
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"Required column for geographic features not found: {col}")
        
        # Calculate great circle distance using Haversine formula
        df['great_circle_distance'] = self._haversine_distance(
            df['ADEP Latitude'],
            df['ADEP Longitude'],
            df['ADES Latitude'],
            df['ADES Longitude']
        )
        return df

    def _haversine_distance(self, lat1: pd.Series, lon1: pd.Series, 
                           lat2: pd.Series, lon2: pd.Series) -> pd.Series:
        """
        Calculate great circle distance between two points using Haversine formula.
        
        Args:
            lat1: Latitude of first point (degrees)
            lon1: Longitude of first point (degrees)
            lat2: Latitude of second point (degrees)
            lon2: Longitude of second point (degrees)
            
        Returns:
            Distance in kilometers
        """
        # Earth radius in kilometers
        R = 6371.0
        
        # Convert degrees to radians
        lat1_rad = np.radians(lat1)
        lon1_rad = np.radians(lon1)
        lat2_rad = np.radians(lat2)
        lon2_rad = np.radians(lon2)
        
        # Haversine formula
        dlat = lat2_rad - lat1_rad
        dlon = lon2_rad - lon1_rad
        
        a = np.sin(dlat / 2)**2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2)**2
        c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
        
        distance = R * c
        
        return distance

    def _create_flight_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create flight-specific features.
        
        Creates the following features:
        - planned_duration: Planned flight duration in minutes
        - requested_fl_numeric: Requested flight level as numeric feature
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with flight-specific features added
        """
        # Calculate planned duration
        if 'FILED OFF BLOCK TIME' in df.columns and 'FILED ARRIVAL TIME' in df.columns:
            duration_timedelta = df['FILED ARRIVAL TIME'] - df['FILED OFF BLOCK TIME']
            df['planned_duration'] = duration_timedelta.dt.total_seconds() / 60.0
        else:
            raise ValueError("Cannot create planned_duration: required columns not found")

        # Calculate departure delay
        if 'FILED OFF BLOCK TIME' in df.columns and 'ACTUAL OFF BLOCK TIME' in df.columns:
            departure_delay = df['ACTUAL OFF BLOCK TIME'] - df['FILED OFF BLOCK TIME']
            df['departure_delay'] = departure_delay.dt.total_seconds() / 60.0
        else:
            raise ValueError("Cannot create departure_delay: required columns not found")
        
        # Parse Requested FL as numeric feature
        if 'Requested FL' in df.columns:
            df['requested_fl_numeric'] = pd.to_numeric(df['Requested FL'], errors='coerce').astype(float)
        else:
            self.logger.warning("Requested FL column not found, skipping requested_fl_numeric feature")
            
        # Cast Actual Distance Flown (nm) to float
        if 'Actual Distance Flown (nm)' in df.columns:
            df['Actual Distance Flown (nm)'] = pd.to_numeric(df['Actual Distance Flown (nm)'], errors='coerce').astype(float)
        
        self.logger.info(f"Created 2 flight-specific features (duration: {df['planned_duration'].mean():.0f} min avg)")
        
        return df

    def _encode_categorical_features(self, df: pd.DataFrame, y: Optional[pd.Series] = None, fit: bool = False) -> pd.DataFrame:
        """
        Encode categorical features using scikit-learn encoders.
        
        Encoding strategies:
        - TargetEncoder: AC Type, AC Operator, ADEP, ADES (high cardinality)
        - OneHotEncoder: ICAO Flight Type, STATFOR Market Segment (low cardinality)
        
        Args:
            df: Input DataFrame
            y: Target variable (required when fit=True)
            fit: If True, fit encoders on this data. If False, use existing encoders.
            
        Returns:
            DataFrame with encoded categorical features
        """
        self.logger.info(f"Encoding categorical features (fit={fit})")
        
        # Apply target encoding for high-cardinality columns
        df = self._apply_target_encoding(df, y, fit)
        
        # Apply one-hot encoding for low-cardinality columns
        df = self._apply_onehot_encoding(df, fit)
        
        return df
    
    def _apply_target_encoding(self, df: pd.DataFrame, y: Optional[pd.Series] = None, fit: bool = False) -> pd.DataFrame:
        """
        Apply target encoding to high-cardinality columns using sklearn TargetEncoder.
        
        Args:
            df: Input DataFrame
            y: Target variable (required when fit=True)
            fit: If True, fit encoder. If False, use existing encoder.
            
        Returns:
            DataFrame with target-encoded features
        """
        # Filter to columns that exist in the dataframe
        cols_to_encode = [col for col in self.HIGH_CARDINALITY_COLS if col in df.columns]
        
        if not cols_to_encode:
            self.logger.warning("No high-cardinality columns found for target encoding")
            return df
        
        if fit:
            if y is None:
                raise ValueError("Target variable y is required for fitting TargetEncoder")
            
            self.logger.info(f"Fitting TargetEncoder for columns: {cols_to_encode}")
            
            # Initialize TargetEncoder
            self.target_encoder = TargetEncoder(
                categories='auto',
                target_type='continuous',
                smooth='auto',
                random_state=42
            )
            
            # Prepare data for encoding - convert to string to handle mixed types
            X_to_encode = df[cols_to_encode].astype(str).fillna('MISSING')
            
            # Convert target to numeric for TargetEncoder
            if hasattr(y, 'dt'):
                # If y is datetime, convert to numeric (timestamp)
                y_numeric = y.astype('int64') // 10**9  # Convert to seconds
            else:
                y_numeric = y
            
            # Fit and transform
            encoded_values = self.target_encoder.fit_transform(X_to_encode, y_numeric)
            
            # Create encoded column names
            encoded_col_names = [f'{col}_encoded' for col in cols_to_encode]
            
            # Add encoded columns to dataframe
            for i, col_name in enumerate(encoded_col_names):
                df[col_name] = encoded_values[:, i]
            
            self.logger.info(f"  - Target encoded {len(cols_to_encode)} columns")
        else:
            if self.target_encoder is None:
                raise ValueError("TargetEncoder not fitted. Call fit_transform() first.")
            
            # Prepare data for encoding
            X_to_encode = df[cols_to_encode].astype(str).fillna('MISSING')
            
            # Transform using fitted encoder
            encoded_values = self.target_encoder.transform(X_to_encode)
            
            # Create encoded column names
            encoded_col_names = [f'{col}_encoded' for col in cols_to_encode]
            
            # Add encoded columns to dataframe
            for i, col_name in enumerate(encoded_col_names):
                df[col_name] = encoded_values[:, i]
        
        return df
    
    def _apply_onehot_encoding(self, df: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """
        Apply one-hot encoding to low-cardinality columns using sklearn OneHotEncoder.
        
        Args:
            df: Input DataFrame
            fit: If True, fit encoder. If False, use existing encoder.
            
        Returns:
            DataFrame with one-hot encoded features
        """
        # Filter to columns that exist in the dataframe
        cols_to_encode = [col for col in self.LOW_CARDINALITY_COLS if col in df.columns]
        
        if not cols_to_encode:
            self.logger.warning("No low-cardinality columns found for one-hot encoding")
            return df
        
        if fit:
            self.logger.info(f"Fitting OneHotEncoder for columns: {cols_to_encode}")
            
            # Initialize OneHotEncoder with handle_unknown='ignore' for new categories
            self.onehot_encoder = OneHotEncoder(
                categories='auto',
                drop=None,
                sparse_output=False,
                handle_unknown='ignore'
            )
            
            # Prepare data for encoding - convert to string to handle mixed types
            X_to_encode = df[cols_to_encode].astype(str).fillna('MISSING')
            
            # Fit and transform
            encoded_values = self.onehot_encoder.fit_transform(X_to_encode)
            
            # Get feature names from the encoder
            self._onehot_feature_names = list(self.onehot_encoder.get_feature_names_out(cols_to_encode))
            
            # Add encoded columns to dataframe
            for i, col_name in enumerate(self._onehot_feature_names):
                df[col_name] = encoded_values[:, i]
            
            self.logger.info(f"  - One-hot encoded {len(cols_to_encode)} columns into {len(self._onehot_feature_names)} features")
        else:
            if self.onehot_encoder is None:
                raise ValueError("OneHotEncoder not fitted. Call fit_transform() first.")
            
            # Prepare data for encoding
            X_to_encode = df[cols_to_encode].astype(str).fillna('MISSING')
            
            # Transform using fitted encoder
            encoded_values = self.onehot_encoder.transform(X_to_encode)
            
            # Add encoded columns to dataframe
            for i, col_name in enumerate(self._onehot_feature_names):
                df[col_name] = encoded_values[:, i]
        
        return df


    def save_transformers(self, path: str) -> None:
        """
        Save fitted transformers to disk using joblib.
        
        Args:
            path: Directory path to save transformers
        """
        if not self.is_fitted:
            raise ValueError("Cannot save transformers before fitting")
        
        save_path = Path(path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        transformer_data = {
            'target_encoder': self.target_encoder,
            'onehot_encoder': self.onehot_encoder,
            'onehot_feature_names': self._onehot_feature_names,
            'feature_stats': self.feature_stats,
            'config': self.config
        }
        
        joblib.dump(transformer_data, save_path / 'feature_transformers.joblib')
        
        self.logger.info(f"Transformers saved to {save_path}")
    
    def load_transformers(self, path: str) -> None:
        """
        Load fitted transformers from disk.
        
        Args:
            path: Directory path to load transformers from
        """
        load_path = Path(path) / 'feature_transformers.joblib'
        
        if not load_path.exists():
            raise FileNotFoundError(f"Transformer file not found: {load_path}")
        
        transformer_data = joblib.load(load_path)
        
        self.target_encoder = transformer_data['target_encoder']
        self.onehot_encoder = transformer_data['onehot_encoder']
        self._onehot_feature_names = transformer_data['onehot_feature_names']
        self.feature_stats = transformer_data['feature_stats']
        self.config = transformer_data['config']
        self.is_fitted = True
        
        self.logger.info(f"Transformers loaded from {load_path}")
        
    def _retain_numeric_and_encoded(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Keep only numeric/boolean columns plus the encoded feature columns produced by encoders.
        This removes original categorical and datetime columns so ML libraries receive valid dtypes.
        """
        # encoded column names from one-hot + any *_encoded target-encoded cols
        encoded_cols = list(self._onehot_feature_names) + [c for c in df.columns if c.endswith("_encoded")]
        # numeric and boolean columns
        numeric_cols = df.select_dtypes(include=[np.number, "bool"]).columns.tolist()
        # preserve order, avoid duplicates
        keep_cols = list(dict.fromkeys(numeric_cols + encoded_cols))
        return df[keep_cols].copy()