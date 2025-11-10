"""
King safety interaction features.

This module computes ~40 features related to king safety:
- Pieces near king
- Pawn shield
- Open files near king
- Castling rights
- King exposure

Feature IDs: 350-389
"""

import chess
import numpy as np
from src.utils.chess_utils import get_piece_squares, distance


def compute_king_safety_features(board: chess.Board) -> np.ndarray:
    """
    Compute all king safety features.

    Args:
        board: Chess board

    Returns:
        Feature vector of shape (40,) with king safety features
    """
    features = np.zeros(40, dtype=np.float32)

    # Pieces near king (0-23): 6 piece types × 2 sides × 2 kings
    features[0:24] = compute_pieces_near_king(board)

    # Pawn shield (24-29): 3 types × 2 colors
    features[24:30] = compute_pawn_shield(board)

    # Open files near king (30-33): 2 types × 2 colors
    features[30:34] = compute_open_files_near_king(board)

    # Castling rights (34-37): 2 sides × 2 colors
    features[34:38] = compute_castling_rights(board)

    # King exposure (38-39): 2 colors
    features[38:40] = compute_king_exposure(board)

    return features


def compute_pieces_near_king(board: chess.Board) -> np.ndarray:
    """
    Count pieces within 2 squares of each king.

    Returns:
        Feature vector of shape (24,):
        - 0-11: Pieces near white king (6 types × 2 colors)
        - 12-23: Pieces near black king (6 types × 2 colors)
    """
    features = np.zeros(24, dtype=np.float32)

    piece_types = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]

    for king_color_idx, king_color in enumerate([chess.WHITE, chess.BLACK]):
        king_square = board.king(king_color)

        if king_square is None:
            continue

        base_idx = king_color_idx * 12

        for piece_color_idx, piece_color in enumerate([chess.WHITE, chess.BLACK]):
            for piece_type_idx, piece_type in enumerate(piece_types):
                count = 0
                pieces = get_piece_squares(board, piece_type, piece_color)

                for piece_square in pieces:
                    if distance(king_square, piece_square) <= 2:
                        count += 1

                # Index: base + color_offset + piece_type
                features[base_idx + piece_color_idx * 6 + piece_type_idx] = count

    return features


def compute_pawn_shield(board: chess.Board) -> np.ndarray:
    """
    Evaluate pawn shield quality around king.

    Returns:
        Feature vector of shape (6,):
        - 0-2: White king (intact, broken, shattered)
        - 3-5: Black king (intact, broken, shattered)
    """
    features = np.zeros(6, dtype=np.float32)

    for color_idx, color in enumerate([chess.WHITE, chess.BLACK]):
        king_square = board.king(color)

        if king_square is None:
            continue

        king_file = chess.square_file(king_square)
        king_rank = chess.square_rank(king_square)

        # Define shield squares based on color
        if color == chess.WHITE:
            # Squares in front and diagonal
            shield_ranks = [king_rank + 1, king_rank + 2] if king_rank < 6 else [king_rank + 1] if king_rank < 7 else []
        else:
            shield_ranks = [king_rank - 1, king_rank - 2] if king_rank > 1 else [king_rank - 1] if king_rank > 0 else []

        shield_files = []
        if king_file > 0:
            shield_files.append(king_file - 1)
        shield_files.append(king_file)
        if king_file < 7:
            shield_files.append(king_file + 1)

        # Count pawns in shield
        total_shield_squares = len(shield_ranks) * len(shield_files)
        pawns_in_shield = 0

        for sf in shield_files:
            for sr in shield_ranks:
                square = chess.square(sf, sr)
                piece = board.piece_at(square)

                if piece and piece.piece_type == chess.PAWN and piece.color == color:
                    pawns_in_shield += 1

        # Categorize
        if total_shield_squares == 0:
            # King on edge, special case
            intact = 1 if pawns_in_shield >= 2 else 0
            broken = 1 if pawns_in_shield == 1 else 0
            shattered = 1 if pawns_in_shield == 0 else 0
        else:
            pawn_ratio = pawns_in_shield / total_shield_squares
            intact = 1 if pawn_ratio >= 0.66 else 0
            broken = 1 if 0.33 <= pawn_ratio < 0.66 else 0
            shattered = 1 if pawn_ratio < 0.33 else 0

        base_idx = color_idx * 3
        features[base_idx] = intact
        features[base_idx + 1] = broken
        features[base_idx + 2] = shattered

    return features


def compute_open_files_near_king(board: chess.Board) -> np.ndarray:
    """
    Count open and half-open files near king.

    Returns:
        Feature vector of shape (4,):
        - 0-1: White king (open, half-open)
        - 2-3: Black king (open, half-open)
    """
    features = np.zeros(4, dtype=np.float32)

    for color_idx, color in enumerate([chess.WHITE, chess.BLACK]):
        king_square = board.king(color)

        if king_square is None:
            continue

        king_file = chess.square_file(king_square)

        # Check files: king file and adjacent
        files_to_check = [king_file]
        if king_file > 0:
            files_to_check.append(king_file - 1)
        if king_file < 7:
            files_to_check.append(king_file + 1)

        open_files = 0
        half_open_files = 0

        for file in files_to_check:
            has_white_pawn = False
            has_black_pawn = False

            for rank in range(8):
                square = chess.square(file, rank)
                piece = board.piece_at(square)

                if piece and piece.piece_type == chess.PAWN:
                    if piece.color == chess.WHITE:
                        has_white_pawn = True
                    else:
                        has_black_pawn = True

            if not has_white_pawn and not has_black_pawn:
                open_files += 1
            elif not has_white_pawn or not has_black_pawn:
                half_open_files += 1

        base_idx = color_idx * 2
        features[base_idx] = open_files
        features[base_idx + 1] = half_open_files

    return features


def compute_castling_rights(board: chess.Board) -> np.ndarray:
    """
    Encode castling rights.

    Returns:
        Feature vector of shape (4,):
        - 0: White kingside
        - 1: White queenside
        - 2: Black kingside
        - 3: Black queenside
    """
    features = np.zeros(4, dtype=np.float32)

    features[0] = 1 if board.has_kingside_castling_rights(chess.WHITE) else 0
    features[1] = 1 if board.has_queenside_castling_rights(chess.WHITE) else 0
    features[2] = 1 if board.has_kingside_castling_rights(chess.BLACK) else 0
    features[3] = 1 if board.has_queenside_castling_rights(chess.BLACK) else 0

    return features


def compute_king_exposure(board: chess.Board) -> np.ndarray:
    """
    Measure king exposure (average distance to nearest friendly pieces).

    Returns:
        Feature vector of shape (2,): White king, Black king
    """
    features = np.zeros(2, dtype=np.float32)

    for color_idx, color in enumerate([chess.WHITE, chess.BLACK]):
        king_square = board.king(color)

        if king_square is None:
            features[color_idx] = 8  # Max exposure
            continue

        # Find nearest friendly pieces
        min_distances = []

        for piece_type in [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN]:
            pieces = get_piece_squares(board, piece_type, color)

            for piece_square in pieces:
                dist = distance(king_square, piece_square)
                min_distances.append(dist)

        if min_distances:
            avg_distance = sum(sorted(min_distances)[:3]) / 3  # Average of 3 nearest
            features[color_idx] = avg_distance
        else:
            features[color_idx] = 8  # No pieces, max exposure

    return features


def get_king_safety_feature_names() -> list:
    """Get human-readable names for king safety features."""
    names = []

    # Pieces near king
    piece_names = ["Pawn", "Knight", "Bishop", "Rook", "Queen", "King"]
    for king_color in ["White", "Black"]:
        for piece_color in ["White", "Black"]:
            for piece in piece_names:
                names.append(f"{piece_color}_{piece}_near_{king_color}_king")

    # Pawn shield
    for color in ["White", "Black"]:
        names.extend([
            f"{color}_king_shield_intact",
            f"{color}_king_shield_broken",
            f"{color}_king_shield_shattered",
        ])

    # Open files
    for color in ["White", "Black"]:
        names.extend([
            f"Open_files_near_{color}_king",
            f"Half_open_near_{color}_king",
        ])

    # Castling
    names.extend([
        "White_can_castle_kingside",
        "White_can_castle_queenside",
        "Black_can_castle_kingside",
        "Black_can_castle_queenside",
    ])

    # Exposure
    names.extend(["White_king_exposure", "Black_king_exposure"])

    return names
