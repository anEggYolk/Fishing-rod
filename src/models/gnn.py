"""
Graph Neural Network for chess position evaluation.

This module implements a GNN that learns to combine interaction features
and piece graph structure into a position evaluation.

The network is intentionally small (~100k parameters) compared to traditional
chess neural networks (100M+ parameters) because it operates on explicit
interaction features rather than raw board representations.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from src.models.graph_builder import PieceGraph


class GraphConvolution(nn.Module):
    """
    Simple graph convolution layer.

    Implements message passing: each node aggregates information from its neighbors.
    """

    def __init__(self, in_features: int, out_features: int, num_edge_types: int = 3):
        """
        Initialize graph convolution.

        Args:
            in_features: Input feature dimension
            out_features: Output feature dimension
            num_edge_types: Number of edge types (attack, defend, both)
        """
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features

        # Separate weight matrix for each edge type
        self.edge_weights = nn.ModuleList([
            nn.Linear(in_features, out_features, bias=False)
            for _ in range(num_edge_types)
        ])

        # Self-connection
        self.self_weight = nn.Linear(in_features, out_features, bias=False)

        # Bias
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_types: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Node features of shape (num_nodes, in_features)
            edge_index: Edge indices of shape (2, num_edges)
            edge_types: Edge types of shape (num_edges,)

        Returns:
            Updated node features of shape (num_nodes, out_features)
        """
        num_nodes = x.size(0)

        # Self-connection
        out = self.self_weight(x)

        # Aggregate messages from neighbors
        if edge_index.size(1) > 0:
            source_nodes = edge_index[0]
            target_nodes = edge_index[1]

            # For each edge type
            for edge_type in range(len(self.edge_weights)):
                # Find edges of this type
                mask = edge_types == edge_type

                if mask.sum() > 0:
                    type_sources = source_nodes[mask]
                    type_targets = target_nodes[mask]

                    # Transform source features
                    messages = self.edge_weights[edge_type](x[type_sources])

                    # Aggregate messages to target nodes
                    # Use scatter_add for aggregation
                    out.index_add_(0, type_targets, messages)

        # Add bias
        out = out + self.bias

        return out


class GlobalAttentionPooling(nn.Module):
    """
    Global attention pooling to aggregate node features into graph-level representation.
    """

    def __init__(self, feature_dim: int):
        """
        Initialize pooling layer.

        Args:
            feature_dim: Dimension of node features
        """
        super().__init__()

        self.attention_weights = nn.Linear(feature_dim, 1)

    def forward(self, x: torch.Tensor, batch: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Pool node features to graph-level features.

        Args:
            x: Node features of shape (num_nodes, feature_dim)
            batch: Batch assignment of shape (num_nodes,) - which graph each node belongs to

        Returns:
            Graph features of shape (batch_size, feature_dim) if batched,
            or (1, feature_dim) if single graph
        """
        # Compute attention scores
        attention_scores = self.attention_weights(x)  # (num_nodes, 1)
        attention_weights = F.softmax(attention_scores, dim=0)

        # Weighted sum
        if batch is None:
            # Single graph
            graph_features = (x * attention_weights).sum(dim=0, keepdim=True)
        else:
            # Batched graphs
            batch_size = batch.max().item() + 1
            graph_features = []

            for i in range(batch_size):
                mask = batch == i
                if mask.sum() > 0:
                    batch_x = x[mask]
                    batch_weights = attention_weights[mask]
                    batch_weights = batch_weights / (batch_weights.sum() + 1e-8)

                    graph_feat = (batch_x * batch_weights).sum(dim=0)
                    graph_features.append(graph_feat)

            graph_features = torch.stack(graph_features)

        return graph_features


class ChessInteractionGNN(nn.Module):
    """
    Chess position evaluator using Graph Neural Network.

    Architecture:
    1. Embed pieces, positions, and interactions
    2. Apply graph convolutions to learn piece relationships
    3. Pool to graph-level representation
    4. Combine with interaction features
    5. Output position evaluation

    Model size: ~100k parameters

    Example:
        >>> model = ChessInteractionGNN()
        >>> board = chess.Board()
        >>> builder = PieceGraphBuilder()
        >>> graph = builder.build_graph(board)
        >>> interactions = compute_interactions(board)
        >>> evaluation = model(torch.tensor([interactions]), graph)
        >>> print(f"Position evaluation: {evaluation.item():.2f} pawns")
    """

    def __init__(
        self,
        piece_embed_dim: int = 32,
        position_embed_dim: int = 16,
        interaction_dim: int = 500,
        hidden_dim: int = 64,
        num_conv_layers: int = 3,
        num_edge_types: int = 3,
    ):
        """
        Initialize the GNN.

        Args:
            piece_embed_dim: Dimension of piece type embeddings
            position_embed_dim: Dimension of position embeddings
            interaction_dim: Dimension of interaction feature vector (500)
            hidden_dim: Hidden dimension for graph convolutions
            num_conv_layers: Number of graph convolution layers
            num_edge_types: Number of edge types in graph
        """
        super().__init__()

        self.piece_embed_dim = piece_embed_dim
        self.position_embed_dim = position_embed_dim
        self.interaction_dim = interaction_dim
        self.hidden_dim = hidden_dim

        # Embeddings
        self.piece_embedding = nn.Embedding(6, piece_embed_dim)  # 6 piece types
        self.position_embedding = nn.Embedding(64, position_embed_dim)  # 64 squares

        # Initial projection
        node_input_dim = piece_embed_dim + position_embed_dim
        self.input_projection = nn.Linear(node_input_dim, hidden_dim)

        # Graph convolution layers
        self.conv_layers = nn.ModuleList([
            GraphConvolution(hidden_dim, hidden_dim, num_edge_types)
            for _ in range(num_conv_layers)
        ])

        # Global pooling
        self.pooling = GlobalAttentionPooling(hidden_dim)

        # Interaction feature processing
        self.interaction_processor = nn.Sequential(
            nn.Linear(interaction_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
        )

        # Combine graph and interaction features
        self.combiner = nn.Sequential(
            nn.Linear(hidden_dim + 64, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
        )

        # Evaluation head
        self.eval_head = nn.Linear(32, 1)

    def forward(
        self,
        interaction_features: torch.Tensor,
        graph: PieceGraph,
        batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass to evaluate position(s).

        Args:
            interaction_features: Tensor of shape (batch_size, 500) or (500,)
            graph: PieceGraph with piece interaction graph
            batch: Optional batch indices for graph nodes

        Returns:
            Position evaluation in centipawns, shape (batch_size, 1) or (1, 1)
        """
        # Ensure interaction features are 2D
        if interaction_features.dim() == 1:
            interaction_features = interaction_features.unsqueeze(0)

        # Embed piece nodes
        piece_types = graph.node_features[:, 0]
        positions = graph.node_features[:, 1]

        piece_embeds = self.piece_embedding(piece_types)  # (num_nodes, piece_embed_dim)
        position_embeds = self.position_embedding(positions)  # (num_nodes, position_embed_dim)

        # Concatenate embeddings
        node_features = torch.cat([piece_embeds, position_embeds], dim=1)

        # Initial projection
        x = self.input_projection(node_features)
        x = F.relu(x)

        # Apply graph convolutions
        for conv in self.conv_layers:
            x = conv(x, graph.edge_index, graph.edge_types)
            x = F.relu(x)

        # Global pooling to get graph-level representation
        graph_representation = self.pooling(x, batch)  # (batch_size, hidden_dim)

        # Process interaction features
        interaction_representation = self.interaction_processor(interaction_features)

        # Combine representations
        combined = torch.cat([graph_representation, interaction_representation], dim=1)
        combined = self.combiner(combined)

        # Evaluation
        evaluation = self.eval_head(combined)  # (batch_size, 1)

        return evaluation

    def count_parameters(self) -> int:
        """Count total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_parameter_breakdown(self) -> dict:
        """Get breakdown of parameters by component."""
        return {
            "piece_embedding": sum(p.numel() for p in self.piece_embedding.parameters()),
            "position_embedding": sum(p.numel() for p in self.position_embedding.parameters()),
            "input_projection": sum(p.numel() for p in self.input_projection.parameters()),
            "conv_layers": sum(p.numel() for p in self.conv_layers.parameters()),
            "pooling": sum(p.numel() for p in self.pooling.parameters()),
            "interaction_processor": sum(p.numel() for p in self.interaction_processor.parameters()),
            "combiner": sum(p.numel() for p in self.combiner.parameters()),
            "eval_head": sum(p.numel() for p in self.eval_head.parameters()),
            "total": self.count_parameters(),
        }
