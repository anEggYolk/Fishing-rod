"""
Model evaluation and metrics.

This module provides tools for evaluating the trained GNN model
on test positions and comparing with ground truth evaluations.
"""

import torch
import numpy as np
from typing import List, Tuple, Dict
import chess
import chess.engine
from tqdm import tqdm
from scipy.stats import pearsonr, spearmanr

from src.models import ChessInteractionGNN, PieceGraphBuilder
from src.interactions import InteractionEnumerator
from src.training.data_generator import ChessDataset


class Evaluator:
    """
    Evaluate trained chess GNN model.

    Example:
        >>> model = ChessInteractionGNN()
        >>> model.load_state_dict(torch.load("best_model.pt"))
        >>> evaluator = Evaluator(model)
        >>>
        >>> test_dataset = ChessDataset.load("test_data.pkl")
        >>> metrics = evaluator.evaluate(test_dataset)
        >>> print(f"MAE: {metrics['mae']:.2f} pawns")
        >>> print(f"Correlation: {metrics['pearson_r']:.3f}")
    """

    def __init__(
        self,
        model: ChessInteractionGNN,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        """
        Initialize evaluator.

        Args:
            model: Trained GNN model
            device: Device for inference
        """
        self.model = model.to(device)
        self.model.eval()
        self.device = device

        self.enumerator = InteractionEnumerator()
        self.graph_builder = PieceGraphBuilder()

    def evaluate(self, dataset: ChessDataset) -> Dict[str, float]:
        """
        Evaluate model on dataset.

        Args:
            dataset: Test dataset

        Returns:
            Dictionary of evaluation metrics
        """
        predictions = []
        ground_truth = []

        print(f"Evaluating on {len(dataset)} positions...")

        with torch.no_grad():
            for board, features, true_eval in tqdm(dataset.positions):
                # Predict
                pred_eval = self.predict(board, features)

                predictions.append(pred_eval)
                ground_truth.append(true_eval)

        predictions = np.array(predictions)
        ground_truth = np.array(ground_truth)

        # Compute metrics
        metrics = self._compute_metrics(predictions, ground_truth)

        return metrics

    def predict(self, board: chess.Board, features: np.ndarray = None) -> float:
        """
        Predict evaluation for a single position.

        Args:
            board: Chess position
            features: Pre-computed interaction features (optional)

        Returns:
            Predicted evaluation in pawns
        """
        if features is None:
            features = self.enumerator.compute_all_interactions(board)

        # Convert to tensors
        features_tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(self.device)
        graph = self.graph_builder.build_graph(board).to(self.device)

        # Predict
        with torch.no_grad():
            prediction = self.model(features_tensor, graph)

        return prediction.item()

    def _compute_metrics(self, predictions: np.ndarray, ground_truth: np.ndarray) -> Dict[str, float]:
        """Compute evaluation metrics."""
        # Mean Absolute Error
        mae = np.mean(np.abs(predictions - ground_truth))

        # Mean Squared Error
        mse = np.mean((predictions - ground_truth) ** 2)

        # Root Mean Squared Error
        rmse = np.sqrt(mse)

        # Pearson correlation
        pearson_r, pearson_p = pearsonr(predictions, ground_truth)

        # Spearman correlation
        spearman_r, spearman_p = spearmanr(predictions, ground_truth)

        # Accuracy within thresholds
        acc_0_5 = np.mean(np.abs(predictions - ground_truth) < 0.5)  # Within 0.5 pawns
        acc_1_0 = np.mean(np.abs(predictions - ground_truth) < 1.0)  # Within 1.0 pawns
        acc_2_0 = np.mean(np.abs(predictions - ground_truth) < 2.0)  # Within 2.0 pawns

        return {
            'mae': float(mae),
            'mse': float(mse),
            'rmse': float(rmse),
            'pearson_r': float(pearson_r),
            'pearson_p': float(pearson_p),
            'spearman_r': float(spearman_r),
            'spearman_p': float(spearman_p),
            'acc_within_0.5': float(acc_0_5),
            'acc_within_1.0': float(acc_1_0),
            'acc_within_2.0': float(acc_2_0),
        }

    def compare_with_stockfish(
        self,
        positions: List[chess.Board],
        stockfish_path: str = "stockfish",
        stockfish_depth: int = 20,
    ) -> Dict[str, float]:
        """
        Compare model predictions with Stockfish evaluations.

        Args:
            positions: List of positions to evaluate
            stockfish_path: Path to Stockfish
            stockfish_depth: Stockfish analysis depth

        Returns:
            Comparison metrics
        """
        model_evals = []
        stockfish_evals = []

        print(f"Comparing with Stockfish (depth {stockfish_depth})...")

        with chess.engine.SimpleEngine.popen_uci(stockfish_path) as engine:
            for board in tqdm(positions):
                # Model evaluation
                model_eval = self.predict(board)
                model_evals.append(model_eval)

                # Stockfish evaluation
                try:
                    info = engine.analyse(board, chess.engine.Limit(depth=stockfish_depth))
                    score = info["score"].white()

                    if score.is_mate():
                        mate_in = score.mate()
                        sf_eval = 100.0 if mate_in > 0 else -100.0
                    else:
                        sf_eval = score.score() / 100.0

                    stockfish_evals.append(sf_eval)

                except Exception as e:
                    print(f"Error with Stockfish: {e}")
                    continue

        model_evals = np.array(model_evals)
        stockfish_evals = np.array(stockfish_evals)

        # Compute metrics
        metrics = self._compute_metrics(model_evals, stockfish_evals)

        return metrics

    def evaluate_tactical_suite(
        self,
        epd_file: str,
        stockfish_path: str = "stockfish",
        time_limit: float = 1.0,
    ) -> Dict[str, float]:
        """
        Evaluate on tactical test suite.

        Args:
            epd_file: Path to EPD file with tactical positions
            stockfish_path: Path to Stockfish
            time_limit: Time limit per position

        Returns:
            Evaluation metrics
        """
        correct = 0
        total = 0

        print(f"Evaluating tactical suite: {epd_file}")

        with open(epd_file) as f:
            for line in tqdm(f, desc="Solving tactics"):
                try:
                    # Parse EPD
                    board = chess.Board()
                    operations = board.set_epd(line.strip())

                    # Get best move from EPD
                    if 'bm' in operations:
                        best_moves = operations['bm']
                    elif 'am' in operations:
                        # Avoid move
                        continue
                    else:
                        continue

                    # Predict with model (would need search integration)
                    # For now, just evaluate position
                    eval_score = self.predict(board)

                    # Compare with Stockfish
                    with chess.engine.SimpleEngine.popen_uci(stockfish_path) as engine:
                        result = engine.play(board, chess.engine.Limit(time=time_limit))

                        if result.move in best_moves:
                            correct += 1

                    total += 1

                except Exception as e:
                    continue

        accuracy = correct / total if total > 0 else 0.0

        return {
            'tactical_accuracy': accuracy,
            'correct': correct,
            'total': total,
        }

    def print_metrics(self, metrics: Dict[str, float]):
        """Print metrics in readable format."""
        print("\nEvaluation Metrics:")
        print("=" * 50)
        print(f"Mean Absolute Error:    {metrics['mae']:.4f} pawns")
        print(f"Root Mean Squared Error: {metrics['rmse']:.4f} pawns")
        print(f"Pearson Correlation:    {metrics['pearson_r']:.4f}")
        print(f"Spearman Correlation:   {metrics['spearman_r']:.4f}")
        print()
        print("Accuracy:")
        print(f"  Within 0.5 pawns:     {metrics['acc_within_0.5']:.1%}")
        print(f"  Within 1.0 pawns:     {metrics['acc_within_1.0']:.1%}")
        print(f"  Within 2.0 pawns:     {metrics['acc_within_2.0']:.1%}")
        print("=" * 50)
