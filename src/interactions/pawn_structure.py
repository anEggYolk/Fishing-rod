"""
Pawn structure interaction features.

This module computes ~50 features related to pawn structure:
- Doubled pawns
- Isolated pawns
- Passed pawns
- Backward pawns
- Pawn chains
- Pawn islands

Feature IDs: 300-349
"""

import chess
import numpy as np
from src.utils.chess_utils import (
    get_piece_squares,
    is_passed_pawn,
    is_isolated_pawn,
    is_backward_pawn,
    count_pawn_islands,
)


def compute_pawn_structure_features(board: chess.Board) -> np.ndarray:
    """
    Compute all pawn structure features.

    Args:
        board: Chess board

    Returns:
        Feature vector of shape (50,) with pawn structure features
    """
    features = np.zeros(50, dtype=np.float32)

    # Doubled pawns (0-15): 8 files × 2 colors
    features[0:16] = compute_doubled_pawns(board)

    # Isolated pawns (16-31): 8 files × 2 colors
    features[16:32] = compute_isolated_pawns(board)

    # Passed pawns (32-43): 6 ranks (2-7) × 2 colors
    features[32:44] = compute_passed_pawns(board)

    # Backward pawns (44-45): 2 colors
    features[44:46] = compute_backward_pawns(board)

    # Pawn chains (46-47): 2 colors
    features[46:48] = compute_pawn_chains(board)

    # Pawn islands (48-49): 2 colors
    features[48:50] = compute_pawn_islands(board)

    return features


def compute_doubled_pawns(board: chess.Board) -> np.ndarray:
    """
    Count doubled pawns per file.

    Returns:
        Feature vector of shape (16,): 8 files × 2 colors
    """
    features = np.zeros(16, dtype=np.float32)

    for color_idx, color in enumerate([chess.WHITE, chess.BLACK]):
        for file in range(8):
            pawn_count = 0

            for rank in range(8):
                square = chess.square(file, rank)
                piece = board.piece_at(square)

                if piece and piece.piece_type == chess.PAWN and piece.color == color:
                    pawn_count += 1

            # Doubled if 2+, tripled if 3+
            if pawn_count >= 2:
                features[color_idx * 8 + file] = pawn_count - 1

    return features


def compute_isolated_pawns(board: chess.Board) -> np.ndarray:
    """
    Count isolated pawns per file.

    Returns:
        Feature vector of shape (16,): 8 files × 2 colors
    """
    features = np.zeros(16, dtype=np.float32)

    for color_idx, color in enumerate([chess.WHITE, chess.BLACK]):
        pawn_squares = get_piece_squares(board, chess.PAWN, color)

        for square in pawn_squares:
            if is_isolated_pawn(board, square):
                file = chess.square_file(square)
                features[color_idx * 8 + file] = 1

    return features


def compute_passed_pawns(board: chess.Board) -> np.ndarray:
    """
    Count passed pawns per rank.

    Returns:
        Feature vector of shape (12,): 6 ranks (2-7) × 2 colors
    """
    features = np.zeros(12, dtype=np.float32)

    for color_idx, color in enumerate([chess.WHITE, chess.BLACK]):
        pawn_squares = get_piece_squares(board, chess.PAWN, color)

        for square in pawn_squares:
            if is_passed_pawn(board, square):
                rank = chess.square_rank(square)

                # Map rank to index (ranks 2-7 → indices 0-5 for white, adjusted for black)
                if color == chess.WHITE:
                    if 1 <= rank <= 6:  # Ranks 2-7 (0-indexed: 1-6)
                        features[color_idx * 6 + (rank - 1)] += 1
                else:
                    if 1 <= rank <= 6:
                        # Mirror for black
                        features[color_idx * 6 + (6 - rank)] += 1

    return features


def compute_backward_pawns(board: chess.Board) -> np.ndarray:
    """
    Count backward pawns.

    Returns:
        Feature vector of shape (2,): 2 colors
    """
    features = np.zeros(2, dtype=np.float32)

    for color_idx, color in enumerate([chess.WHITE, chess.BLACK]):
        pawn_squares = get_piece_squares(board, chess.PAWN, color)

        for square in pawn_squares:
            if is_backward_pawn(board, square):
                features[color_idx] += 1

    return features


def compute_pawn_chains(board: chess.Board) -> np.ndarray:
    """
    Compute longest pawn chain length.

    A pawn chain is a diagonal line of pawns defending each other.

    Returns:
        Feature vector of shape (2,): 2 colors
    """
    features = np.zeros(2, dtype=np.float32)

    for color_idx, color in enumerate([chess.WHITE, chess.BLACK]):
        pawn_squares = get_piece_squares(board, chess.PAWN, color)

        max_chain = 0

        # Find all chains using DFS
        visited = set()

        for start_square in pawn_squares:
            if start_square in visited:
                continue

            chain_length = find_chain_length(board, start_square, color, visited)
            max_chain = max(max_chain, chain_length)

        features[color_idx] = max_chain

    return features


def find_chain_length(board: chess.Board, square: chess.Square, color: chess.Color, visited: set) -> int:
    """
    Find the length of pawn chain starting from a square using DFS.

    Args:
        board: Chess board
        square: Starting square
        color: Pawn color
        visited: Set of already visited squares

    Returns:
        Chain length
    """
    if square in visited:
        return 0

    piece = board.piece_at(square)
    if piece is None or piece.piece_type != chess.PAWN or piece.color != color:
        return 0

    visited.add(square)

    file = chess.square_file(square)
    rank = chess.square_rank(square)

    # Check diagonally adjacent pawns
    max_length = 1

    for df in [-1, 1]:
        for dr in [-1, 1]:
            new_file = file + df
            new_rank = rank + dr

            if 0 <= new_file < 8 and 0 <= new_rank < 8:
                adj_square = chess.square(new_file, new_rank)
                adj_piece = board.piece_at(adj_square)

                if adj_piece and adj_piece.piece_type == chess.PAWN and adj_piece.color == color:
                    # Check if they defend each other
                    if board.is_attacked_by(color, square) or board.is_attacked_by(color, adj_square):
                        length = 1 + find_chain_length(board, adj_square, color, visited)
                        max_length = max(max_length, length)

    return max_length


def compute_pawn_islands(board: chess.Board) -> np.ndarray:
    """
    Count pawn islands.

    Returns:
        Feature vector of shape (2,): 2 colors
    """
    features = np.zeros(2, dtype=np.float32)

    for color_idx, color in enumerate([chess.WHITE, chess.BLACK]):
        features[color_idx] = count_pawn_islands(board, color)

    return features


def get_pawn_structure_feature_names() -> list:
    """Get human-readable names for pawn structure features."""
    names = []

    # Doubled pawns
    files = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h']
    for color in ["White", "Black"]:
        for file in files:
            names.append(f"{color}_doubled_file{file}")

    # Isolated pawns
    for color in ["White", "Black"]:
        for file in files:
            names.append(f"{color}_isolated_file{file}")

    # Passed pawns
    for color in ["White", "Black"]:
        for rank in range(2, 8):
            names.append(f"{color}_passed_rank{rank}")

    # Backward pawns
    names.extend(["White_backward_pawns", "Black_backward_pawns"])

    # Pawn chains
    names.extend(["White_pawn_chain_length", "Black_pawn_chain_length"])

    # Pawn islands
    names.extend(["White_pawn_islands", "Black_pawn_islands"])

    return names
