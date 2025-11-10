"""
Square control interaction features.

This module computes ~100 features related to square control:
- Central control (center-4, extended center)
- Wing control (kingside, queenside)
- Rank control
- File control

Feature IDs: 200-299
"""

import chess
import numpy as np
from src.utils.chess_utils import get_piece_squares


# Square sets for different zones
CENTER_4 = chess.SquareSet([chess.D4, chess.E4, chess.D5, chess.E5])
EXTENDED_CENTER = chess.SquareSet([
    chess.C3, chess.D3, chess.E3, chess.F3,
    chess.C4, chess.D4, chess.E4, chess.F4,
    chess.C5, chess.D5, chess.E5, chess.F5,
    chess.C6, chess.D6, chess.E6, chess.F6,
])
KINGSIDE = chess.SquareSet(chess.BB_FILES[4:8])  # Files e-h
QUEENSIDE = chess.SquareSet(chess.BB_FILES[0:4])  # Files a-d


def compute_square_control_features(board: chess.Board) -> np.ndarray:
    """
    Compute all square control features.

    Args:
        board: Chess board

    Returns:
        Feature vector of shape (100,) with square control features
    """
    features = np.zeros(100, dtype=np.float32)

    # Central control (0-15)
    features[0:16] = compute_central_control(board)

    # Wing control (16-25)
    features[16:26] = compute_wing_control(board)

    # Rank control (26-57)
    features[26:58] = compute_rank_control(board)

    # File control (58-99)
    features[58:100] = compute_file_control(board)

    return features


def compute_central_control(board: chess.Board) -> np.ndarray:
    """
    Compute central control features.

    Features:
    0-7: Center-4 control
    8-15: Extended center control

    Args:
        board: Chess board

    Returns:
        Feature vector of shape (16,)
    """
    features = np.zeros(16, dtype=np.float32)

    # Center-4 control
    white_center4 = 0
    black_center4 = 0
    white_pawn_center4 = 0
    black_pawn_center4 = 0

    for square in CENTER_4:
        white_attackers = len(board.attackers(chess.WHITE, square))
        black_attackers = len(board.attackers(chess.BLACK, square))

        white_center4 += white_attackers
        black_center4 += black_attackers

        # Count pawn control separately
        for attacker in board.attackers(chess.WHITE, square):
            piece = board.piece_at(attacker)
            if piece and piece.piece_type == chess.PAWN:
                white_pawn_center4 += 1

        for attacker in board.attackers(chess.BLACK, square):
            piece = board.piece_at(attacker)
            if piece and piece.piece_type == chess.PAWN:
                black_pawn_center4 += 1

    features[0] = white_center4
    features[1] = black_center4
    features[2] = white_pawn_center4
    features[3] = black_pawn_center4
    features[4] = 1 if white_center4 > 0 and black_center4 > 0 else 0  # Contested
    features[5] = max(0, white_center4 - black_center4)  # White dominance
    features[6] = max(0, black_center4 - white_center4)  # Black dominance
    features[7] = white_center4 / max(1, white_center4 + black_center4)  # Control ratio

    # Extended center control
    white_extended = 0
    black_extended = 0
    white_pawn_extended = 0
    black_pawn_extended = 0

    for square in EXTENDED_CENTER:
        white_attackers = len(board.attackers(chess.WHITE, square))
        black_attackers = len(board.attackers(chess.BLACK, square))

        white_extended += white_attackers
        black_extended += black_attackers

        for attacker in board.attackers(chess.WHITE, square):
            piece = board.piece_at(attacker)
            if piece and piece.piece_type == chess.PAWN:
                white_pawn_extended += 1

        for attacker in board.attackers(chess.BLACK, square):
            piece = board.piece_at(attacker)
            if piece and piece.piece_type == chess.PAWN:
                black_pawn_extended += 1

    features[8] = white_extended
    features[9] = black_extended
    features[10] = white_pawn_extended
    features[11] = black_pawn_extended
    features[12] = 1 if white_extended > 0 and black_extended > 0 else 0
    features[13] = max(0, white_extended - black_extended)
    features[14] = max(0, black_extended - white_extended)
    features[15] = white_extended / max(1, white_extended + black_extended)

    return features


def compute_wing_control(board: chess.Board) -> np.ndarray:
    """
    Compute wing control features.

    Features:
    0-4: Kingside control
    5-9: Queenside control

    Args:
        board: Chess board

    Returns:
        Feature vector of shape (10,)
    """
    features = np.zeros(10, dtype=np.float32)

    # Kingside control
    white_kingside = 0
    black_kingside = 0

    for square in KINGSIDE:
        white_kingside += len(board.attackers(chess.WHITE, square))
        black_kingside += len(board.attackers(chess.BLACK, square))

    features[0] = white_kingside
    features[1] = black_kingside
    features[2] = 1 if white_kingside > 0 and black_kingside > 0 else 0
    features[3] = max(0, white_kingside - black_kingside)
    features[4] = max(0, black_kingside - white_kingside)

    # Queenside control
    white_queenside = 0
    black_queenside = 0

    for square in QUEENSIDE:
        white_queenside += len(board.attackers(chess.WHITE, square))
        black_queenside += len(board.attackers(chess.BLACK, square))

    features[5] = white_queenside
    features[6] = black_queenside
    features[7] = 1 if white_queenside > 0 and black_queenside > 0 else 0
    features[8] = max(0, white_queenside - black_queenside)
    features[9] = max(0, black_queenside - white_queenside)

    return features


def compute_rank_control(board: chess.Board) -> np.ndarray:
    """
    Compute rank control features.

    Features for each rank (1-8):
    - White control count
    - Black control count
    - Contested
    - Dominance (signed difference)

    Args:
        board: Chess board

    Returns:
        Feature vector of shape (32,) - 4 features × 8 ranks
    """
    features = np.zeros(32, dtype=np.float32)

    for rank in range(8):
        white_control = 0
        black_control = 0

        for file in range(8):
            square = chess.square(file, rank)
            white_control += len(board.attackers(chess.WHITE, square))
            black_control += len(board.attackers(chess.BLACK, square))

        idx = rank * 4
        features[idx] = white_control
        features[idx + 1] = black_control
        features[idx + 2] = 1 if white_control > 0 and black_control > 0 else 0
        features[idx + 3] = white_control - black_control  # Signed dominance

    return features


def compute_file_control(board: chess.Board) -> np.ndarray:
    """
    Compute file control features.

    Features for each file (a-h):
    - White control count
    - Black control count
    - File is open (no pawns)
    - Half-open for white (no white pawns)
    - Half-open for black (no black pawns)

    Args:
        board: Chess board

    Returns:
        Feature vector of shape (42,) - 5 features × 8 files + 2 global
    """
    features = np.zeros(42, dtype=np.float32)

    for file in range(8):
        white_control = 0
        black_control = 0
        has_white_pawn = False
        has_black_pawn = False

        for rank in range(8):
            square = chess.square(file, rank)
            white_control += len(board.attackers(chess.WHITE, square))
            black_control += len(board.attackers(chess.BLACK, square))

            piece = board.piece_at(square)
            if piece and piece.piece_type == chess.PAWN:
                if piece.color == chess.WHITE:
                    has_white_pawn = True
                else:
                    has_black_pawn = True

        idx = file * 5
        features[idx] = white_control
        features[idx + 1] = black_control
        features[idx + 2] = 1 if not has_white_pawn and not has_black_pawn else 0  # Open
        features[idx + 3] = 1 if not has_white_pawn and has_black_pawn else 0  # Half-open white
        features[idx + 4] = 1 if has_white_pawn and not has_black_pawn else 0  # Half-open black

    # Global open file counts
    features[40] = sum(features[i * 5 + 2] for i in range(8))  # Total open files
    features[41] = sum(features[i * 5 + 3] + features[i * 5 + 4] for i in range(8))  # Total half-open

    return features


def get_square_control_feature_names() -> list:
    """Get human-readable names for square control features."""
    names = []

    # Central control
    center_names = [
        "White_center4_control", "Black_center4_control",
        "White_pawn_center4", "Black_pawn_center4",
        "Center4_contested", "Center4_white_dominance", "Center4_black_dominance",
        "Center4_control_ratio",
        "White_extended_center", "Black_extended_center",
        "White_pawn_extended", "Black_pawn_extended",
        "Extended_contested", "Extended_white_dominance", "Extended_black_dominance",
        "Extended_control_ratio",
    ]
    names.extend(center_names)

    # Wing control
    wing_names = [
        "White_kingside", "Black_kingside", "Kingside_contested",
        "Kingside_white_dom", "Kingside_black_dom",
        "White_queenside", "Black_queenside", "Queenside_contested",
        "Queenside_white_dom", "Queenside_black_dom",
    ]
    names.extend(wing_names)

    # Rank control
    for rank in range(8):
        names.extend([
            f"White_rank{rank+1}", f"Black_rank{rank+1}",
            f"Rank{rank+1}_contested", f"Rank{rank+1}_dominance",
        ])

    # File control
    files = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h']
    for file in files:
        names.extend([
            f"White_file{file}", f"Black_file{file}",
            f"File{file}_open", f"File{file}_half_open_white", f"File{file}_half_open_black",
        ])

    names.extend(["Total_open_files", "Total_half_open_files"])

    return names
