"""Configuration management using Pydantic models"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class DataConfig(BaseModel):
    """Configuration for data loading"""
    data_dir: str = Field(default="data/Flights_20", description="Directory containing flight data")


class OutlierRemovalConfig(BaseModel):
    """Configuration for outlier removal"""
    enabled: bool = Field(default=False, description="Whether to remove outliers")
    method: str = Field(default="quantile", description="Method: 'quantile' or 'threshold'")
    params: Dict[str, float] = Field(default={}, description="Parameters for the method")


class DataCleaningConfig(BaseModel):
    """Configuration for data cleaning"""
    outlier_removal: OutlierRemovalConfig = Field(default_factory=OutlierRemovalConfig)


class FeatureConfig(BaseModel):
    """Configuration for feature engineering"""
    create_historical_features: bool = Field(
        default=True,
        description="Whether to create historical features"
    )
    historical_window_days: int = Field(
        default=30,
        description="Window size in days for historical features"
    )


class TrainingConfig(BaseModel):
    """Configuration for model training"""
    train_years: List[int] = Field(default=[2019], description="Years to use for training")
    val_years: List[int] = Field(default=[2022], description="Years to use for validation")
    test_years: List[int] = Field(default=[2023], description="Years to use for testing")
    models_to_train: List[str] = Field(
        default=["random_forest", "xgboost", "lightgbm"],
        description="List of models to train"
    )
    hyperparameter_tuning: bool = Field(
        default=True,
        description="Whether to perform hyperparameter tuning"
    )
    n_cv_folds: int = Field(
        default=5,
        description="Number of cross-validation folds for hyperparameter tuning"
    )
    n_tuning_iterations: int = Field(
        default=50,
        description="Number of iterations for hyperparameter tuning"
    )
    n_jobs: int = Field(
        default=-2,
        description="Number of parallel jobs"
    )
    device: str = Field(
        default="cpu",
        description="Device to use: 'cpu' or 'gpu'"
    )


class DriftConfig(BaseModel):
    """Configuration for drift detection"""
    statistical_threshold: float = Field(
        default=0.05,
        description="P-value threshold for statistical drift tests"
    )
    model_degradation_threshold: float = Field(
        default=0.15,
        description="Relative performance degradation threshold (e.g., 0.15 = 15%)"
    )
    check_frequency_hours: int = Field(
        default=24,
        description="Frequency of drift checks in hours"
    )


class RetrainingConfig(BaseModel):
    """Configuration for automated retraining"""
    strategy: str = Field(
        default="both",
        description="Retraining strategy: 'statistical', 'model_based', or 'both'"
    )
    data_window_days: int = Field(
        default=90,
        description="Number of days of data to use for retraining"
    )
    min_samples_for_retraining: int = Field(
        default=1000,
        description="Minimum number of new samples required for retraining"
    )


class SystemConfig(BaseModel):
    """Main system configuration"""
    data: DataConfig = Field(default_factory=DataConfig)
    data_cleaning: DataCleaningConfig = Field(default_factory=DataCleaningConfig)
    features: FeatureConfig = Field(default_factory=FeatureConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    drift: DriftConfig = Field(default_factory=DriftConfig)
    retraining: RetrainingConfig = Field(default_factory=RetrainingConfig)
    mlflow_tracking_uri: str = Field(
        default="mlruns",
        description="MLflow tracking URI"
    )
    random_seed: int = Field(default=42, description="Random seed for reproducibility")
    model_params: Dict[str, Dict[str, Any]] = Field(
        default={},
        description="Default parameters for models"
    )

    class Config:
        """Pydantic configuration"""
        validate_assignment = True
