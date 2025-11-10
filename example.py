"""
Example usage of the GNN Chess Engine.

This script demonstrates the core components:
1. Interaction enumeration
2. Incremental tracking
3. GNN evaluation
"""

import chess
import torch
import numpy as np

from src.interactions import InteractionEnumerator, IncrementalInteractionTracker
from src.models import ChessInteractionGNN, PieceGraphBuilder


def main():
    print("=" * 70)
    print("GNN Chess Engine - Example Usage")
    print("=" * 70)
    print()

    # Initialize components
    enumerator = InteractionEnumerator()
    builder = PieceGraphBuilder()
    model = ChessInteractionGNN()

    print(f"Model parameters: {model.count_parameters():,}")
    print()

    # Example 1: Interaction enumeration
    print("Example 1: Interaction Enumeration")
    print("-" * 70)

    board = chess.Board()
    features = enumerator.compute_all_interactions(board)

    print(f"Starting position:")
    print(board)
    print()
    print(f"Feature vector shape: {features.shape}")
    print(f"Non-zero features: {np.count_nonzero(features)}")
    print(f"Feature statistics:")

    stats = enumerator.feature_statistics(features)
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"  {key:20s}: {value:.4f}")
        else:
            print(f"  {key:20s}: {value}")

    print()

    # Show top features
    nonzero = enumerator.get_nonzero_features(features)
    print(f"Top 10 features:")
    for idx, name, value in nonzero[:10]:
        print(f"  {name:50s}: {value:.2f}")

    print()
    print()

    # Example 2: Incremental tracking
    print("Example 2: Incremental Tracking")
    print("-" * 70)

    board = chess.Board()
    tracker = IncrementalInteractionTracker(board)

    print("Making moves and tracking delta updates...")
    print()

    moves = ["e2e4", "e7e5", "Ng1f3", "Nb8c6", "Bf1c4"]

    for move_uci in moves:
        move = chess.Move.from_uci(move_uci)
        board.push(move)

        tracker.update_for_move(move, board)

        san = board.san(move)
        delta = tracker.get_delta_count()

        print(f"Move: {san:10s} | Delta: {delta:3d} / 500 features changed ({delta/500*100:.1f}%)")

    print()
    avg_delta = tracker.get_average_delta()
    speedup = 500 / avg_delta

    print(f"Average delta: {avg_delta:.1f} features")
    print(f"Estimated speedup: {speedup:.1f}x")

    print()
    print()

    # Example 3: GNN evaluation
    print("Example 3: GNN Evaluation")
    print("-" * 70)

    board = chess.Board()

    # Build graph
    graph = builder.build_graph(board)

    print(f"Graph structure:")
    print(f"  Nodes (pieces): {graph.num_nodes}")
    print(f"  Edges (interactions): {graph.num_edges}")

    # Get features
    features = enumerator.compute_all_interactions(board)
    features_tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(0)

    # Evaluate
    model.eval()
    with torch.no_grad():
        evaluation = model(features_tensor, graph)

    print()
    print(f"Position evaluation: {evaluation.item():.4f} pawns")

    print()
    print()

    # Example 4: Position explanation
    print("Example 4: Position Explanation")
    print("-" * 70)

    # Set up an interesting position
    board = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")

    print(board)
    print()

    explanation = enumerator.explain_position(board, top_k=15)
    print(explanation)

    print()
    print()

    # Example 5: Batch evaluation
    print("Example 5: Batch Evaluation")
    print("-" * 70)

    positions = [
        chess.Board(),  # Starting position
        chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"),  # After e4
        chess.Board("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"),  # After e4 e5
    ]

    # Build batched graph
    batched_graph, batch_indices = builder.build_batch(positions)

    # Get batched features
    batch_features = torch.stack([
        torch.tensor(enumerator.compute_all_interactions(board), dtype=torch.float32)
        for board in positions
    ])

    # Evaluate
    model.eval()
    with torch.no_grad():
        evaluations = model(batch_features, batched_graph, batch_indices)

    print(f"Batch evaluation of {len(positions)} positions:")
    for i, (board, eval_value) in enumerate(zip(positions, evaluations)):
        print(f"  Position {i+1}: {eval_value.item():+.4f} pawns")

    print()
    print("=" * 70)
    print("Demo complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
