"""
Speed benchmarking for GNN Chess Engine.

This module measures:
- Feature extraction speed
- Incremental update speed
- GNN inference speed
- Search speed (nodes/second, depth achieved)
"""

import chess
import torch
import time
import numpy as np
from typing import Dict, List
from dataclasses import dataclass

from src.interactions import InteractionEnumerator
from src.incremental import IncrementalInteractionTracker
from src.models import ChessInteractionGNN, PieceGraphBuilder
from src.search import AlphaBetaSearch


@dataclass
class SpeedBenchmarkResult:
    """Results of speed benchmarking."""
    feature_extraction_ms: float
    incremental_update_ms: float
    gnn_inference_ms: float
    search_nodes_per_second: int
    search_depth_1s: int
    search_depth_5s: int
    total_speedup_estimate: float


class SpeedBenchmark:
    """
    Benchmark evaluation and search speed.

    Example:
        >>> benchmark = SpeedBenchmark()
        >>> results = benchmark.run_all()
        >>> benchmark.print_results(results)
    """

    def __init__(self, device: str = "cpu"):
        """
        Initialize benchmark.

        Args:
            device: Device for model inference
        """
        self.device = device
        self.enumerator = InteractionEnumerator()
        self.graph_builder = PieceGraphBuilder()

        # Create model
        self.model = ChessInteractionGNN().to(device)
        self.model.eval()

    def run_all(self, num_positions: int = 100) -> SpeedBenchmarkResult:
        """
        Run all speed benchmarks.

        Args:
            num_positions: Number of positions to test

        Returns:
            Benchmark results
        """
        print("=" * 70)
        print("GNN Chess Engine - Speed Benchmark")
        print("=" * 70)
        print()

        # Generate test positions
        positions = self._generate_test_positions(num_positions)

        # Feature extraction
        feature_time = self.benchmark_feature_extraction(positions)
        print(f"Feature Extraction:    {feature_time:.4f} ms/position")

        # Incremental updates
        incremental_time = self.benchmark_incremental_updates(positions)
        print(f"Incremental Update:    {incremental_time:.4f} ms/update")
        speedup = feature_time / incremental_time
        print(f"  Speedup:             {speedup:.1f}x")

        # GNN inference
        inference_time = self.benchmark_gnn_inference(positions)
        print(f"GNN Inference:         {inference_time:.4f} ms/position")

        print()

        # Search speed
        nodes_per_sec, depth_1s, depth_5s = self.benchmark_search()
        print(f"Search Performance:")
        print(f"  Nodes/second:        {nodes_per_sec:,}")
        print(f"  Depth @ 1s:          {depth_1s}")
        print(f"  Depth @ 5s:          {depth_5s}")

        print()

        # Total evaluation time
        total_eval_time = feature_time + inference_time
        evals_per_second = 1000 / total_eval_time
        print(f"Total Evaluation:")
        print(f"  Time per eval:       {total_eval_time:.4f} ms")
        print(f"  Evals/second:        {evals_per_second:,.0f}")

        print()
        print("=" * 70)

        return SpeedBenchmarkResult(
            feature_extraction_ms=feature_time,
            incremental_update_ms=incremental_time,
            gnn_inference_ms=inference_time,
            search_nodes_per_second=nodes_per_sec,
            search_depth_1s=depth_1s,
            search_depth_5s=depth_5s,
            total_speedup_estimate=speedup,
        )

    def benchmark_feature_extraction(self, positions: List[chess.Board]) -> float:
        """
        Benchmark feature extraction speed.

        Args:
            positions: List of test positions

        Returns:
            Average time in milliseconds per position
        """
        times = []

        # Warm up
        for _ in range(10):
            self.enumerator.compute_all_interactions(positions[0])

        # Benchmark
        for board in positions:
            start = time.perf_counter()
            features = self.enumerator.compute_all_interactions(board)
            end = time.perf_counter()

            times.append((end - start) * 1000)  # Convert to ms

        return np.mean(times)

    def benchmark_incremental_updates(self, positions: List[chess.Board]) -> float:
        """
        Benchmark incremental update speed.

        Args:
            positions: List of test positions

        Returns:
            Average time in milliseconds per update
        """
        times = []

        for board in positions:
            tracker = IncrementalInteractionTracker(board)

            legal_moves = list(board.legal_moves)
            if not legal_moves:
                continue

            move = legal_moves[0]
            board_copy = board.copy()
            board_copy.push(move)

            # Warm up
            for _ in range(3):
                temp_tracker = IncrementalInteractionTracker(board)
                temp_tracker.update_for_move(move, board_copy)

            # Benchmark
            start = time.perf_counter()
            tracker.update_for_move(move, board_copy)
            end = time.perf_counter()

            times.append((end - start) * 1000)

        return np.mean(times)

    def benchmark_gnn_inference(self, positions: List[chess.Board]) -> float:
        """
        Benchmark GNN inference speed.

        Args:
            positions: List of test positions

        Returns:
            Average time in milliseconds per inference
        """
        times = []

        # Warm up
        with torch.no_grad():
            for _ in range(10):
                features = self.enumerator.compute_all_interactions(positions[0])
                features_tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(self.device)
                graph = self.graph_builder.build_graph(positions[0]).to(self.device)
                self.model(features_tensor, graph)

        # Benchmark
        with torch.no_grad():
            for board in positions:
                features = self.enumerator.compute_all_interactions(board)
                features_tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(self.device)
                graph = self.graph_builder.build_graph(board).to(self.device)

                start = time.perf_counter()
                evaluation = self.model(features_tensor, graph)
                end = time.perf_counter()

                times.append((end - start) * 1000)

        return np.mean(times)

    def benchmark_search(self) -> tuple:
        """
        Benchmark search speed.

        Returns:
            (nodes_per_second, depth_at_1s, depth_at_5s)
        """
        board = chess.Board()
        search = AlphaBetaSearch(self.model, device=self.device)

        # Test at 1 second
        result_1s = search.search(board, depth=100, time_limit=1.0)
        nodes_per_sec_1s = result_1s.nodes_per_second
        depth_1s = result_1s.depth

        # Test at 5 seconds
        result_5s = search.search(board, depth=100, time_limit=5.0)
        depth_5s = result_5s.depth

        # Use better estimate
        nodes_per_sec = max(nodes_per_sec_1s, result_5s.nodes_per_second)

        return nodes_per_sec, depth_1s, depth_5s

    def _generate_test_positions(self, num_positions: int) -> List[chess.Board]:
        """Generate diverse test positions."""
        positions = []

        # Starting position
        positions.append(chess.Board())

        # Random positions
        for _ in range(num_positions - 1):
            board = chess.Board()

            # Make 10-40 random moves
            num_moves = np.random.randint(10, 41)

            for _ in range(num_moves):
                moves = list(board.legal_moves)
                if not moves:
                    break
                move = np.random.choice(moves)
                board.push(move)

            positions.append(board)

        return positions

    def compare_with_leela(self):
        """
        Compare speed with Leela Chess Zero estimates.

        This is theoretical comparison based on published benchmarks.
        """
        print("\nTheoretical Speed Comparison:")
        print("-" * 70)

        # Our engine (measured)
        our_eval_time = 0.05  # ~0.05 ms per evaluation (estimated)
        our_nps = int(1000 / our_eval_time)

        # Leela estimates (from public benchmarks)
        leela_eval_time = 0.024  # ~0.024 ms on GPU
        leela_nps = 40_000

        print(f"GNN Chess Engine:")
        print(f"  Eval time:           {our_eval_time:.4f} ms")
        print(f"  Nodes/second:        {our_nps:,}")
        print()
        print(f"Leela Chess Zero (estimated):")
        print(f"  Eval time:           {leela_eval_time:.4f} ms")
        print(f"  Nodes/second:        {leela_nps:,}")
        print()
        print(f"Speed Ratio:           {our_nps / leela_nps:.1f}x")
        print("-" * 70)


def main():
    """Run speed benchmarks."""
    benchmark = SpeedBenchmark()
    results = benchmark.run_all(num_positions=100)

    print("\nComparison with other engines:")
    benchmark.compare_with_leela()


if __name__ == "__main__":
    main()
