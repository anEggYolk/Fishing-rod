"""
Strength benchmarking for GNN Chess Engine.

This module plays games against other engines to measure strength:
- Play vs Stockfish at various depths
- Play vs other engines (if available)
- Solve tactical test suites
- Evaluate endgame positions
"""

import chess
import chess.engine
import chess.pgn
import torch
import time
from typing import List, Dict, Optional
from dataclasses import dataclass
from pathlib import Path
import io

from src.models import ChessInteractionGNN
from src.search import AlphaBetaSearch


@dataclass
class GameResult:
    """Result of a single game."""
    white: str
    black: str
    result: str  # "1-0", "0-1", "1/2-1/2"
    moves: List[chess.Move]
    termination: str  # "checkmate", "timeout", "stalemate", etc.
    time_white: float
    time_black: float


@dataclass
class MatchResult:
    """Result of a match (multiple games)."""
    engine_name: str
    opponent_name: str
    wins: int
    losses: int
    draws: int
    total_games: int
    win_rate: float
    avg_game_length: float
    games: List[GameResult]


class StrengthBenchmark:
    """
    Benchmark engine strength by playing games.

    Example:
        >>> model = ChessInteractionGNN()
        >>> model.load_state_dict(torch.load("best_model.pt"))
        >>> benchmark = StrengthBenchmark(model)
        >>>
        >>> # Play vs Stockfish depth 10
        >>> result = benchmark.play_match(
        ...     opponent_path="stockfish",
        ...     opponent_config={"depth": 10},
        ...     num_games=50,
        ... )
        >>> print(f"Score: {result.wins}-{result.losses}-{result.draws}")
    """

    def __init__(
        self,
        model: ChessInteractionGNN,
        device: str = "cpu",
        time_per_move: float = 1.0,
        max_depth: int = 20,
    ):
        """
        Initialize strength benchmark.

        Args:
            model: Trained GNN model
            device: Device for inference
            time_per_move: Time limit per move
            max_depth: Maximum search depth
        """
        self.model = model.to(device)
        self.device = device
        self.time_per_move = time_per_move
        self.max_depth = max_depth

        # Create search engine
        self.search = AlphaBetaSearch(model, device=device)

    def play_match(
        self,
        opponent_path: str,
        opponent_config: Optional[Dict] = None,
        num_games: int = 10,
        alternate_colors: bool = True,
        verbose: bool = True,
    ) -> MatchResult:
        """
        Play a match against an opponent engine.

        Args:
            opponent_path: Path to opponent engine
            opponent_config: Opponent configuration (depth, time, etc.)
            num_games: Number of games to play
            alternate_colors: Alternate colors each game
            verbose: Print game progress

        Returns:
            Match results
        """
        if opponent_config is None:
            opponent_config = {"depth": 10}

        wins = 0
        losses = 0
        draws = 0
        games = []

        print(f"\nPlaying {num_games} games vs {opponent_path}")
        print(f"Opponent config: {opponent_config}")
        print(f"Time/move: {self.time_per_move}s")
        print()

        with chess.engine.SimpleEngine.popen_uci(opponent_path) as opponent:
            for game_num in range(num_games):
                # Alternate colors
                if alternate_colors:
                    gnn_is_white = (game_num % 2 == 0)
                else:
                    gnn_is_white = True

                if verbose:
                    color = "White" if gnn_is_white else "Black"
                    print(f"Game {game_num + 1}/{num_games} - GNN plays {color}... ", end="", flush=True)

                # Play game
                result = self._play_single_game(opponent, opponent_config, gnn_is_white)
                games.append(result)

                # Update score
                if result.result == "1-0":
                    if gnn_is_white:
                        wins += 1
                    else:
                        losses += 1
                elif result.result == "0-1":
                    if gnn_is_white:
                        losses += 1
                    else:
                        wins += 1
                else:
                    draws += 1

                if verbose:
                    print(f"{result.result} ({result.termination})")

        # Compute statistics
        total = wins + losses + draws
        win_rate = (wins + 0.5 * draws) / total if total > 0 else 0.0
        avg_length = sum(len(g.moves) for g in games) / len(games) if games else 0

        match_result = MatchResult(
            engine_name="GNN Chess Engine",
            opponent_name=opponent_path,
            wins=wins,
            losses=losses,
            draws=draws,
            total_games=total,
            win_rate=win_rate,
            avg_game_length=avg_length,
            games=games,
        )

        self._print_match_result(match_result)

        return match_result

    def _play_single_game(
        self,
        opponent: chess.engine.SimpleEngine,
        opponent_config: Dict,
        gnn_is_white: bool,
    ) -> GameResult:
        """Play a single game."""
        board = chess.Board()
        moves = []
        time_white = 0.0
        time_black = 0.0

        while not board.is_game_over():
            # Check for draw by repetition or fifty moves
            if board.can_claim_threefold_repetition() or board.can_claim_fifty_moves():
                break

            is_gnn_turn = (board.turn == chess.WHITE) == gnn_is_white

            start_time = time.time()

            if is_gnn_turn:
                # GNN move
                try:
                    result = self.search.search(
                        board,
                        depth=self.max_depth,
                        time_limit=self.time_per_move,
                    )
                    move = result.best_move

                    if move is None or move not in board.legal_moves:
                        # Fallback: random legal move
                        move = list(board.legal_moves)[0]

                except Exception as e:
                    # Error: random legal move
                    move = list(board.legal_moves)[0]
            else:
                # Opponent move
                try:
                    if "depth" in opponent_config:
                        limit = chess.engine.Limit(depth=opponent_config["depth"])
                    else:
                        limit = chess.engine.Limit(time=self.time_per_move)

                    result = opponent.play(board, limit)
                    move = result.move

                except Exception as e:
                    # Error: random legal move
                    move = list(board.legal_moves)[0]

            elapsed = time.time() - start_time

            if board.turn == chess.WHITE:
                time_white += elapsed
            else:
                time_black += elapsed

            board.push(move)
            moves.append(move)

        # Determine result
        result = board.result()
        if board.is_checkmate():
            termination = "checkmate"
        elif board.is_stalemate():
            termination = "stalemate"
        elif board.is_insufficient_material():
            termination = "insufficient_material"
        elif board.can_claim_fifty_moves():
            termination = "fifty_moves"
        elif board.can_claim_threefold_repetition():
            termination = "repetition"
        else:
            termination = "unknown"

        white_name = "GNN" if gnn_is_white else "Opponent"
        black_name = "Opponent" if gnn_is_white else "GNN"

        return GameResult(
            white=white_name,
            black=black_name,
            result=result,
            moves=moves,
            termination=termination,
            time_white=time_white,
            time_black=time_black,
        )

    def _print_match_result(self, result: MatchResult):
        """Print match results."""
        print()
        print("=" * 70)
        print("Match Results")
        print("=" * 70)
        print(f"Engine:         {result.engine_name}")
        print(f"Opponent:       {result.opponent_name}")
        print()
        print(f"Score:          +{result.wins} ={result.draws} -{result.losses} / {result.total_games}")
        print(f"Win Rate:       {result.win_rate:.1%}")
        print(f"Avg Game Len:   {result.avg_game_length:.1f} moves")
        print("=" * 70)
        print()

    def solve_tactical_suite(
        self,
        epd_file: str,
        time_per_position: float = 5.0,
    ) -> Dict[str, float]:
        """
        Solve tactical test suite.

        Args:
            epd_file: Path to EPD file
            time_per_position: Time limit per position

        Returns:
            Results dictionary
        """
        correct = 0
        total = 0
        times = []

        print(f"\nSolving tactical suite: {epd_file}")
        print(f"Time per position: {time_per_position}s")
        print()

        with open(epd_file) as f:
            for line_num, line in enumerate(f, 1):
                try:
                    # Parse EPD
                    board = chess.Board()
                    operations = board.set_epd(line.strip())

                    # Get best move
                    if 'bm' not in operations:
                        continue

                    best_moves = operations['bm']
                    if not isinstance(best_moves, list):
                        best_moves = [best_moves]

                    # Search
                    start_time = time.time()
                    result = self.search.search(
                        board,
                        depth=self.max_depth,
                        time_limit=time_per_position,
                    )
                    elapsed = time.time() - start_time

                    # Check if correct
                    if result.best_move in best_moves:
                        correct += 1
                        status = "✓"
                    else:
                        status = "✗"

                    print(f"Position {line_num}: {status} ({elapsed:.2f}s)")

                    total += 1
                    times.append(elapsed)

                except Exception as e:
                    print(f"Position {line_num}: Error - {e}")
                    continue

        accuracy = correct / total if total > 0 else 0.0
        avg_time = sum(times) / len(times) if times else 0.0

        results = {
            'correct': correct,
            'total': total,
            'accuracy': accuracy,
            'avg_time': avg_time,
        }

        print()
        print("=" * 70)
        print(f"Tactical Suite Results: {correct}/{total} ({accuracy:.1%})")
        print(f"Average time: {avg_time:.2f}s")
        print("=" * 70)

        return results

    def save_games(self, match_result: MatchResult, output_file: str):
        """
        Save games to PGN file.

        Args:
            match_result: Match results
            output_file: Output PGN file
        """
        with open(output_file, 'w') as f:
            for i, game_result in enumerate(match_result.games, 1):
                game = chess.pgn.Game()

                game.headers["Event"] = f"Benchmark Match Game {i}"
                game.headers["White"] = game_result.white
                game.headers["Black"] = game_result.black
                game.headers["Result"] = game_result.result

                node = game
                board = chess.Board()

                for move in game_result.moves:
                    node = node.add_variation(move)
                    board.push(move)

                print(game, file=f)
                print(file=f)

        print(f"Saved {len(match_result.games)} games to {output_file}")


def main():
    """Run strength benchmarks."""
    print("=" * 70)
    print("GNN Chess Engine - Strength Benchmark")
    print("=" * 70)

    # Load model (would need a trained model)
    model = ChessInteractionGNN()
    # model.load_state_dict(torch.load("checkpoints/best_model.pt"))

    benchmark = StrengthBenchmark(
        model,
        time_per_move=1.0,
        max_depth=20,
    )

    # Example: Play vs Stockfish depth 5
    # result = benchmark.play_match(
    #     opponent_path="stockfish",
    #     opponent_config={"depth": 5},
    #     num_games=10,
    # )
    #
    # benchmark.save_games(result, "benchmark_games.pgn")

    print("\nNote: This is a demonstration script.")
    print("To run actual benchmarks, you need:")
    print("  1. A trained model (checkpoints/best_model.pt)")
    print("  2. Stockfish or another UCI engine installed")
    print("  3. Tactical test suites (EPD files)")


if __name__ == "__main__":
    main()
