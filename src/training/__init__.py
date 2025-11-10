"""
Training pipeline for GNN chess model.

Main classes:
- DataGenerator: Generate training data from games
- Trainer: Train GNN model
- Evaluator: Evaluate model performance
"""

from src.training.data_generator import DataGenerator, ChessDataset
from src.training.trainer import Trainer, TrainingConfig
from src.training.evaluator import Evaluator

__all__ = [
    "DataGenerator",
    "ChessDataset",
    "Trainer",
    "TrainingConfig",
    "Evaluator",
]
