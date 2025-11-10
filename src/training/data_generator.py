"""
Training data generation from chess games.

This module extracts positions from PGN games and labels them
with Stockfish evaluations to create training data for the GNN.
"""

import chess
import chess.pgn
import chess.engine
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Optional
from pathlib import Path
import pickle
from tqdm import tqdm

from src.interactions import InteractionEnumerator


class ChessDataset(Dataset):
    """
    PyTorch dataset for chess positions.

    Each sample is (board, interaction_features, evaluation)
    """

    def __init__(self, positions: List[Tuple[chess.Board, np.ndarray, float]]):
        """
        Initialize dataset.

        Args:
            positions: List of (board, features, evaluation) tuples
        """
        self.positions = positions

    def __len__(self) -> int:
        return len(self.positions)

    def __getitem__(self, idx: int) -> Tuple[chess.Board, torch.Tensor, torch.Tensor]:
        board, features, evaluation = self.positions[idx]

        features_tensor = torch.tensor(features, dtype=torch.float32)
        eval_tensor = torch.tensor([evaluation], dtype=torch.float32)

        return board, features_tensor, eval_tensor

    def save(self, filepath: str):
        """Save dataset to disk."""
        with open(filepath, 'wb') as f:
            pickle.dump(self.positions, f)

    @classmethod
    def load(cls, filepath: str) -> 'ChessDataset':
        """Load dataset from disk."""
        with open(filepath, 'rb') as f:
            positions = pickle.load(f)
        return cls(positions)


class DataGenerator:
    """
    Generate training data from PGN games.

    Extracts positions from games and evaluates them with Stockfish
    to create labeled training data.

    Example:
        >>> generator = DataGenerator(stockfish_path="/usr/bin/stockfish")
        >>> dataset = generator.generate_from_pgn(
        ...     pgn_file="games.pgn",
        ...     max_games=1000,
        ...     positions_per_game=10,
        ...     stockfish_depth=20
        ... )
        >>> dataset.save("training_data.pkl")
    """

    def __init__(self, stockfish_path: str = "stockfish"):
        """
        Initialize data generator.

        Args:
            stockfish_path: Path to Stockfish engine
        """
        self.stockfish_path = stockfish_path
        self.enumerator = InteractionEnumerator()

    def generate_from_pgn(
        self,
        pgn_file: str,
        max_games: int = 1000,
        positions_per_game: int = 10,
        stockfish_depth: int = 20,
        skip_opening_moves: int = 10,
        filter_draws: bool = False,
        min_elo: Optional[int] = None,
    ) -> ChessDataset:
        """
        Generate training data from PGN file.

        Args:
            pgn_file: Path to PGN file
            max_games: Maximum games to process
            positions_per_game: Positions to extract per game
            stockfish_depth: Stockfish analysis depth
            skip_opening_moves: Skip first N moves (opening book)
            filter_draws: Only include decisive games
            min_elo: Minimum player ELO rating

        Returns:
            ChessDataset with labeled positions
        """
        positions = []

        print(f"Generating training data from {pgn_file}")
        print(f"Max games: {max_games}, Positions/game: {positions_per_game}")
        print(f"Stockfish depth: {stockfish_depth}")

        with open(pgn_file) as pgn:
            games_processed = 0

            with tqdm(total=max_games, desc="Processing games") as pbar:
                while games_processed < max_games:
                    game = chess.pgn.read_game(pgn)

                    if game is None:
                        break

                    # Filter by result
                    if filter_draws and game.headers.get("Result") == "1/2-1/2":
                        continue

                    # Filter by ELO
                    if min_elo is not None:
                        try:
                            white_elo = int(game.headers.get("WhiteElo", 0))
                            black_elo = int(game.headers.get("BlackElo", 0))
                            if white_elo < min_elo or black_elo < min_elo:
                                continue
                        except ValueError:
                            continue

                    # Extract positions from game
                    game_positions = self._extract_positions_from_game(
                        game,
                        positions_per_game,
                        skip_opening_moves,
                        stockfish_depth
                    )

                    positions.extend(game_positions)
                    games_processed += 1
                    pbar.update(1)

        print(f"\nGenerated {len(positions)} positions from {games_processed} games")

        return ChessDataset(positions)

    def generate_from_position_list(
        self,
        positions: List[chess.Board],
        stockfish_depth: int = 20,
    ) -> ChessDataset:
        """
        Generate training data from list of positions.

        Args:
            positions: List of chess positions
            stockfish_depth: Stockfish analysis depth

        Returns:
            ChessDataset with labeled positions
        """
        labeled_positions = []

        print(f"Labeling {len(positions)} positions with Stockfish depth {stockfish_depth}")

        with chess.engine.SimpleEngine.popen_uci(self.stockfish_path) as engine:
            for board in tqdm(positions, desc="Evaluating positions"):
                # Get Stockfish evaluation
                try:
                    info = engine.analyse(board, chess.engine.Limit(depth=stockfish_depth))
                    score = info["score"].white()

                    # Convert to pawns
                    if score.is_mate():
                        # Mate score
                        mate_in = score.mate()
                        eval_pawns = 100.0 if mate_in > 0 else -100.0
                    else:
                        # Centipawn score
                        eval_pawns = score.score() / 100.0

                    # Extract features
                    features = self.enumerator.compute_all_interactions(board)

                    labeled_positions.append((board.copy(), features, eval_pawns))

                except Exception as e:
                    print(f"Error evaluating position: {e}")
                    continue

        return ChessDataset(labeled_positions)

    def _extract_positions_from_game(
        self,
        game: chess.pgn.Game,
        num_positions: int,
        skip_opening: int,
        stockfish_depth: int,
    ) -> List[Tuple[chess.Board, np.ndarray, float]]:
        """Extract positions from a single game."""
        positions = []
        board = game.board()
        moves = list(game.mainline_moves())

        if len(moves) <= skip_opening:
            return positions

        # Sample positions uniformly from game
        total_moves = len(moves) - skip_opening
        if total_moves <= 0:
            return positions

        sample_interval = max(1, total_moves // num_positions)
        sample_indices = range(skip_opening, len(moves), sample_interval)

        # Play through game
        for i, move in enumerate(moves):
            board.push(move)

            if i in sample_indices and len(positions) < num_positions:
                # Extract features
                features = self.enumerator.compute_all_interactions(board)

                # Get Stockfish evaluation
                try:
                    with chess.engine.SimpleEngine.popen_uci(self.stockfish_path) as engine:
                        info = engine.analyse(board, chess.engine.Limit(depth=stockfish_depth))
                        score = info["score"].white()

                        if score.is_mate():
                            mate_in = score.mate()
                            eval_pawns = 100.0 if mate_in > 0 else -100.0
                        else:
                            eval_pawns = score.score() / 100.0

                        positions.append((board.copy(), features, eval_pawns))

                except Exception as e:
                    # Skip position if evaluation fails
                    continue

        return positions

    def generate_tactical_positions(
        self,
        epd_file: str,
        stockfish_depth: int = 20,
    ) -> ChessDataset:
        """
        Generate training data from EPD tactical test suite.

        Args:
            epd_file: Path to EPD file
            stockfish_depth: Stockfish analysis depth

        Returns:
            ChessDataset with labeled positions
        """
        positions = []

        print(f"Loading tactical positions from {epd_file}")

        with open(epd_file) as f:
            for line in tqdm(f, desc="Processing positions"):
                try:
                    # Parse EPD
                    board = chess.Board()
                    operations = board.set_epd(line.strip())

                    # Extract features
                    features = self.enumerator.compute_all_interactions(board)

                    # Get Stockfish evaluation
                    with chess.engine.SimpleEngine.popen_uci(self.stockfish_path) as engine:
                        info = engine.analyse(board, chess.engine.Limit(depth=stockfish_depth))
                        score = info["score"].white()

                        if score.is_mate():
                            mate_in = score.mate()
                            eval_pawns = 100.0 if mate_in > 0 else -100.0
                        else:
                            eval_pawns = score.score() / 100.0

                        positions.append((board.copy(), features, eval_pawns))

                except Exception as e:
                    print(f"Error processing EPD line: {e}")
                    continue

        return ChessDataset(positions)

    def split_dataset(
        self,
        dataset: ChessDataset,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
    ) -> Tuple[ChessDataset, ChessDataset, ChessDataset]:
        """
        Split dataset into train/val/test sets.

        Args:
            dataset: Full dataset
            train_ratio: Training set ratio
            val_ratio: Validation set ratio
            test_ratio: Test set ratio

        Returns:
            (train_dataset, val_dataset, test_dataset)
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

        total = len(dataset.positions)
        train_size = int(total * train_ratio)
        val_size = int(total * val_ratio)

        # Shuffle
        indices = np.random.permutation(total)

        train_indices = indices[:train_size]
        val_indices = indices[train_size:train_size + val_size]
        test_indices = indices[train_size + val_size:]

        train_positions = [dataset.positions[i] for i in train_indices]
        val_positions = [dataset.positions[i] for i in val_indices]
        test_positions = [dataset.positions[i] for i in test_indices]

        return (
            ChessDataset(train_positions),
            ChessDataset(val_positions),
            ChessDataset(test_positions)
        )


def create_sample_dataset(num_positions: int = 1000) -> ChessDataset:
    """
    Create a small sample dataset from random positions.

    Useful for testing without Stockfish.

    Args:
        num_positions: Number of positions to generate

    Returns:
        ChessDataset with random evaluations
    """
    enumerator = InteractionEnumerator()
    positions = []

    print(f"Generating {num_positions} sample positions...")

    for _ in tqdm(range(num_positions)):
        # Start from starting position
        board = chess.Board()

        # Make 10-30 random moves
        num_moves = np.random.randint(10, 31)

        for _ in range(num_moves):
            moves = list(board.legal_moves)
            if not moves:
                break
            move = np.random.choice(moves)
            board.push(move)

        # Extract features
        features = enumerator.compute_all_interactions(board)

        # Random evaluation (for testing only!)
        evaluation = np.random.randn() * 2.0  # ~N(0, 2) pawns

        positions.append((board, features, evaluation))

    return ChessDataset(positions)
