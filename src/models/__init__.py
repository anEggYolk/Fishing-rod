"""
Neural network models for chess evaluation.

Main classes:
- ChessInteractionGNN: Graph neural network evaluator
- PieceGraphBuilder: Convert positions to graphs
- PieceGraph: Graph representation of positions
"""

from src.models.gnn import ChessInteractionGNN
from src.models.graph_builder import PieceGraphBuilder, PieceGraph, collate_graphs

__all__ = [
    "ChessInteractionGNN",
    "PieceGraphBuilder",
    "PieceGraph",
    "collate_graphs",
]
