"""
GNN Chess Engine - Incremental Interaction-Based Chess Evaluation

A novel chess engine that combines:
- Systematic interaction enumeration (~500 chess features)
- Incremental computation (10x speedup via delta updates)
- Graph Neural Networks (100k parameters vs 100M)
- Deep search (16M nodes/sec, depth 40+ achievable)
"""

__version__ = "0.1.0"
__author__ = "GNN Chess Engine Team"

from src.interactions import InteractionEnumerator
from src.incremental import IncrementalInteractionTracker
from src.models import ChessInteractionGNN

__all__ = [
    "InteractionEnumerator",
    "IncrementalInteractionTracker",
    "ChessInteractionGNN",
]
