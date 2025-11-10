"""
Mobility and space interaction features.

This module computes ~50 features related to piece mobility and space control:
- Piece mobility (legal moves per piece type)
- Safe mobility (moves to safe squares)
- Space control metrics
- Piece coordination

Feature IDs: 450-499
"""

import chess
import numpy as np
from src.utils.chess_utils import get_piece_squares, get_piece_value


def compute_mobility_features(board: chess.Board) -> np.ndarray:
    """
    Compute all mobility and space features.

    Args:
        board: Chess board

    Returns:
        Feature vector of shape (50,) with mobility features
    """
    features = np.zeros(50, dtype=np.float32)

    # Piece mobility (0-23): 6 types × 2 (total, safe) × 2 colors
    features[0:24] = compute_piece_mobility(board)

    # Space control (24-31): Various space metrics
    features[24:32] = compute_space_control(board)

    # Piece coordination (32-43)
    features[32:44] = compute_piece_coordination(board)

    # Advanced metrics (44-49)
    features[44:50] = compute_advanced_metrics(board)

    return features


def compute_piece_mobility(board: chess.Board) -> np.ndarray:
    """
    Compute mobility features for all piece types.

    Returns:
        Feature vector of shape (24,):
        - 0-11: Total mobility (6 types × 2 colors)
        - 12-23: Safe mobility (6 types × 2 colors)
    """
    features = np.zeros(24, dtype=np.float32)

    piece_types = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]

    for color_idx, color in enumerate([chess.WHITE, chess.BLACK]):
        for piece_type_idx, piece_type in enumerate(piece_types):
            pieces = get_piece_squares(board, piece_type, color)

            total_moves = 0
            safe_moves = 0

            for piece_square in pieces:
                # Count total legal moves
                piece_moves = [m for m in board.legal_moves if m.from_square == piece_square]
                total_moves += len(piece_moves)

                # Count safe moves (not attacked by enemy)
                for move in piece_moves:
                    to_square = move.to_square

                    # Check if destination is safe
                    # Make move temporarily to check
                    board_copy = board.copy()
                    board_copy.push(move)

                    # After move, is the piece safe?
                    enemy_attackers = board_copy.attackers(not color, to_square)

                    # Simple safety: not attacked or well-defended
                    if len(enemy_attackers) == 0:
                        safe_moves += 1
                    else:
                        # Check if defended
                        defenders = board_copy.attackers(color, to_square)
                        if len(defenders) >= len(enemy_attackers):
                            safe_moves += 1

            # Average mobility per piece
            count = len(pieces) if len(pieces) > 0 else 1

            base_idx = color_idx * 6 + piece_type_idx
            features[base_idx] = total_moves / count
            features[12 + base_idx] = safe_moves / count

    return features


def compute_space_control(board: chess.Board) -> np.ndarray:
    """
    Compute space control metrics.

    Returns:
        Feature vector of shape (8,)
    """
    features = np.zeros(8, dtype=np.float32)

    white_space = 0
    black_space = 0
    white_own_half = 0
    black_own_half = 0
    white_enemy_half = 0
    black_enemy_half = 0

    for square in chess.SQUARES:
        rank = chess.square_rank(square)

        # Count attackers
        white_attackers = len(board.attackers(chess.WHITE, square))
        black_attackers = len(board.attackers(chess.BLACK, square))

        white_space += white_attackers
        black_space += black_attackers

        # Own half vs enemy half
        if rank < 4:  # White's half
            white_own_half += white_attackers
            black_enemy_half += black_attackers
        else:  # Black's half
            black_own_half += black_attackers
            white_enemy_half += white_attackers

    # Advanced pawn space (pawns beyond 4th rank)
    advanced_pawn_space = 0

    for color in [chess.WHITE, chess.BLACK]:
        pawns = get_piece_squares(board, chess.PAWN, color)

        for pawn_sq in pawns:
            rank = chess.square_rank(pawn_sq)

            if color == chess.WHITE and rank >= 4:
                # Count squares controlled by this advanced pawn
                attacks = board.attacks(pawn_sq)
                advanced_pawn_space += len(attacks)
            elif color == chess.BLACK and rank <= 3:
                attacks = board.attacks(pawn_sq)
                advanced_pawn_space -= len(attacks)  # Negative for black

    features[0] = white_space
    features[1] = black_space
    features[2] = white_own_half
    features[3] = black_own_half
    features[4] = white_enemy_half
    features[5] = black_enemy_half
    features[6] = white_space / max(1, white_space + black_space)  # Space ratio
    features[7] = advanced_pawn_space

    return features


def compute_piece_coordination(board: chess.Board) -> np.ndarray:
    """
    Compute piece coordination metrics.

    Returns:
        Feature vector of shape (12,)
    """
    features = np.zeros(12, dtype=np.float32)

    for color_idx, color in enumerate([chess.WHITE, chess.BLACK]):
        mutual_defenses = 0
        same_diagonal = 0
        same_file = 0
        same_rank = 0
        battery_diagonal = 0
        battery_file = 0

        # Get all pieces
        all_pieces = []
        for piece_type in [chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]:
            pieces = get_piece_squares(board, piece_type, color)
            for sq in pieces:
                all_pieces.append((sq, piece_type))

        # Check mutual defenses
        for sq, _ in all_pieces:
            defenders = board.attackers(color, sq)
            for def_sq in defenders:
                if def_sq in [s for s, _ in all_pieces]:
                    mutual_defenses += 1

        # Check batteries and coordination
        bishops = get_piece_squares(board, chess.BISHOP, color)
        rooks = get_piece_squares(board, chess.ROOK, color)
        queens = get_piece_squares(board, chess.QUEEN, color)

        # Diagonal coordination
        for b1 in bishops:
            for b2 in bishops:
                if b1 < b2:
                    if abs(chess.square_rank(b1) - chess.square_rank(b2)) == abs(chess.square_file(b1) - chess.square_file(b2)):
                        same_diagonal += 1

            for q in queens:
                if abs(chess.square_rank(b1) - chess.square_rank(q)) == abs(chess.square_file(b1) - chess.square_file(q)):
                    battery_diagonal += 1

        # File/rank coordination
        for r1 in rooks:
            for r2 in rooks:
                if r1 < r2:
                    if chess.square_file(r1) == chess.square_file(r2):
                        same_file += 1
                    if chess.square_rank(r1) == chess.square_rank(r2):
                        same_rank += 1

            for q in queens:
                if chess.square_file(r1) == chess.square_file(q):
                    battery_file += 1

        base_idx = color_idx * 6
        features[base_idx] = mutual_defenses
        features[base_idx + 1] = same_diagonal
        features[base_idx + 2] = same_file
        features[base_idx + 3] = same_rank
        features[base_idx + 4] = battery_diagonal
        features[base_idx + 5] = battery_file

    return features


def compute_advanced_metrics(board: chess.Board) -> np.ndarray:
    """
    Compute advanced evaluation metrics.

    Returns:
        Feature vector of shape (6,)
    """
    features = np.zeros(6, dtype=np.float32)

    # Material balance
    white_material = 0
    black_material = 0

    for piece_type in [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN]:
        value = get_piece_value(piece_type)
        white_pieces = len(get_piece_squares(board, piece_type, chess.WHITE))
        black_pieces = len(get_piece_squares(board, piece_type, chess.BLACK))

        white_material += white_pieces * value
        black_material += black_pieces * value

    features[0] = white_material - black_material

    # Piece activity (weighted mobility)
    white_activity = 0
    black_activity = 0

    for piece_type in [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN]:
        value = get_piece_value(piece_type)

        for color, activity in [(chess.WHITE, white_activity), (chess.BLACK, black_activity)]:
            pieces = get_piece_squares(board, piece_type, color)

            for piece_sq in pieces:
                moves = sum(1 for m in board.legal_moves if m.from_square == piece_sq)
                if color == chess.WHITE:
                    white_activity += moves * value * 0.1
                else:
                    black_activity += moves * value * 0.1

    features[1] = white_activity
    features[2] = black_activity

    # Initiative (who has more active pieces)
    features[3] = 1 if white_activity > black_activity else -1 if black_activity > white_activity else 0

    # Tension (number of contested squares)
    tension = 0
    for square in chess.SQUARES:
        white_att = len(board.attackers(chess.WHITE, square))
        black_att = len(board.attackers(chess.BLACK, square))

        if white_att > 0 and black_att > 0:
            tension += 1

    features[4] = tension

    # Complexity (number of piece interactions)
    complexity = 0
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece is not None:
            attackers = len(board.attackers(chess.WHITE, square)) + len(board.attackers(chess.BLACK, square))
            complexity += attackers

    features[5] = complexity

    return features


def get_mobility_feature_names() -> list:
    """Get human-readable names for mobility features."""
    names = []

    # Piece mobility
    piece_names = ["Pawn", "Knight", "Bishop", "Rook", "Queen", "King"]
    for color in ["White", "Black"]:
        for piece in piece_names:
            names.append(f"{color}_{piece}_mobility")

    for color in ["White", "Black"]:
        for piece in piece_names:
            names.append(f"{color}_{piece}_safe_mobility")

    # Space control
    names.extend([
        "White_space_advantage",
        "Black_space_advantage",
        "White_space_own_half",
        "Black_space_own_half",
        "White_space_enemy_half",
        "Black_space_enemy_half",
        "Space_ratio",
        "Advanced_pawn_space",
    ])

    # Piece coordination
    for color in ["White", "Black"]:
        names.extend([
            f"{color}_mutual_defenses",
            f"{color}_pieces_same_diagonal",
            f"{color}_pieces_same_file",
            f"{color}_pieces_same_rank",
            f"{color}_battery_diagonal",
            f"{color}_battery_file",
        ])

    # Advanced metrics
    names.extend([
        "Material_balance",
        "White_piece_activity",
        "Black_piece_activity",
        "Initiative",
        "Tension",
        "Complexity",
    ])

    return names
