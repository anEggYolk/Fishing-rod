"""
Build piece interaction graphs from chess positions.

This module converts chess positions into graph representations where:
- Nodes = pieces on the board
- Edges = interactions between pieces (attacks, defends, etc.)
- Node features = piece type, position
- Edge features = interaction type
"""

import chess
import torch
from typing import Tuple, Optional
from dataclasses import dataclass

from src.utils.chess_utils import get_piece_squares


@dataclass
class PieceGraph:
    """
    Graph representation of a chess position.

    Attributes:
        node_features: Tensor of shape (num_pieces, 2) - [piece_type_id, square_id]
        edge_index: Tensor of shape (2, num_edges) - [source_nodes, target_nodes]
        edge_types: Tensor of shape (num_edges,) - interaction type IDs
        num_nodes: Number of pieces
        num_edges: Number of interactions
        node_colors: Tensor of shape (num_pieces,) - piece colors (0=white, 1=black)
    """

    node_features: torch.Tensor
    edge_index: torch.Tensor
    edge_types: torch.Tensor
    num_nodes: int
    num_edges: int
    node_colors: torch.Tensor

    def to(self, device: torch.device) -> "PieceGraph":
        """Move graph to device."""
        return PieceGraph(
            node_features=self.node_features.to(device),
            edge_index=self.edge_index.to(device),
            edge_types=self.edge_types.to(device),
            num_nodes=self.num_nodes,
            num_edges=self.num_edges,
            node_colors=self.node_colors.to(device),
        )


class PieceGraphBuilder:
    """
    Build piece interaction graphs from chess positions.

    Example:
        >>> board = chess.Board()
        >>> builder = PieceGraphBuilder()
        >>> graph = builder.build_graph(board)
        >>> print(f"Nodes: {graph.num_nodes}, Edges: {graph.num_edges}")
        Nodes: 32, Edges: 156
    """

    # Edge type enumeration
    EDGE_ATTACKS = 0
    EDGE_DEFENDS = 1
    EDGE_BOTH = 2  # Mutual attack (rare)

    def __init__(self):
        """Initialize graph builder."""
        self.piece_type_to_id = {
            chess.PAWN: 0,
            chess.KNIGHT: 1,
            chess.BISHOP: 2,
            chess.ROOK: 3,
            chess.QUEEN: 4,
            chess.KING: 5,
        }

    def build_graph(self, board: chess.Board) -> PieceGraph:
        """
        Build piece interaction graph from board position.

        Args:
            board: Chess board

        Returns:
            PieceGraph representation

        Complexity:
            O(num_pieces^2) to check all piece interactions
        """
        # Build node features
        piece_squares = []
        piece_types = []
        piece_colors = []

        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if piece is not None:
                piece_squares.append(square)
                piece_types.append(self.piece_type_to_id[piece.piece_type])
                piece_colors.append(0 if piece.color == chess.WHITE else 1)

        num_pieces = len(piece_squares)

        # Create square-to-node mapping
        square_to_node = {sq: i for i, sq in enumerate(piece_squares)}

        # Node features: [piece_type_id, square_id]
        node_features = torch.tensor(
            [[piece_types[i], piece_squares[i]] for i in range(num_pieces)],
            dtype=torch.long
        )

        node_colors = torch.tensor(piece_colors, dtype=torch.long)

        # Build edges (piece interactions)
        edge_sources = []
        edge_targets = []
        edge_types = []

        for i, source_square in enumerate(piece_squares):
            source_piece = board.piece_at(source_square)

            # Get all squares attacked by this piece
            attacked_squares = board.attacks(source_square)

            for target_square in attacked_squares:
                if target_square in square_to_node:
                    j = square_to_node[target_square]
                    target_piece = board.piece_at(target_square)

                    if target_piece is None:
                        continue

                    # Determine edge type
                    if target_piece.color == source_piece.color:
                        edge_type = self.EDGE_DEFENDS
                    else:
                        edge_type = self.EDGE_ATTACKS

                    # Add edge
                    edge_sources.append(i)
                    edge_targets.append(j)
                    edge_types.append(edge_type)

        # Convert to tensors
        if len(edge_sources) > 0:
            edge_index = torch.tensor([edge_sources, edge_targets], dtype=torch.long)
            edge_types_tensor = torch.tensor(edge_types, dtype=torch.long)
        else:
            # No edges (shouldn't happen in normal chess)
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_types_tensor = torch.zeros(0, dtype=torch.long)

        return PieceGraph(
            node_features=node_features,
            edge_index=edge_index,
            edge_types=edge_types_tensor,
            num_nodes=num_pieces,
            num_edges=len(edge_sources),
            node_colors=node_colors,
        )

    def build_batch(self, boards: list) -> Tuple[PieceGraph, torch.Tensor]:
        """
        Build batch of graphs for multiple positions.

        Args:
            boards: List of chess boards

        Returns:
            Tuple of (batched_graph, batch_indices)
        """
        graphs = [self.build_graph(board) for board in boards]

        # Concatenate all graphs
        all_node_features = []
        all_edge_indices = []
        all_edge_types = []
        all_node_colors = []
        batch_indices = []

        node_offset = 0

        for batch_idx, graph in enumerate(graphs):
            all_node_features.append(graph.node_features)
            all_node_colors.append(graph.node_colors)

            # Offset edge indices for batching
            edge_index_offset = graph.edge_index + node_offset
            all_edge_indices.append(edge_index_offset)
            all_edge_types.append(graph.edge_types)

            # Batch indices for global pooling
            batch_indices.extend([batch_idx] * graph.num_nodes)

            node_offset += graph.num_nodes

        # Concatenate
        batched_graph = PieceGraph(
            node_features=torch.cat(all_node_features, dim=0),
            edge_index=torch.cat(all_edge_indices, dim=1),
            edge_types=torch.cat(all_edge_types, dim=0),
            num_nodes=node_offset,
            num_edges=sum(g.num_edges for g in graphs),
            node_colors=torch.cat(all_node_colors, dim=0),
        )

        batch_tensor = torch.tensor(batch_indices, dtype=torch.long)

        return batched_graph, batch_tensor


def collate_graphs(batch):
    """
    Collate function for PyTorch DataLoader.

    Args:
        batch: List of (board, label) tuples

    Returns:
        Batched graphs and labels
    """
    boards, labels = zip(*batch)

    builder = PieceGraphBuilder()
    batched_graph, batch_indices = builder.build_batch(list(boards))

    labels_tensor = torch.tensor(labels, dtype=torch.float32)

    return batched_graph, batch_indices, labels_tensor
