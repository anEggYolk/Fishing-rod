"""
Piece-specific pattern features.

This module computes ~60 features related to specific piece patterns:
- Rook patterns (open files, 7th rank, etc.)
- Bishop patterns (bishop pair, fianchetto, etc.)
- Knight patterns (outposts, rim, etc.)
- Queen patterns (activity, centralization, etc.)
- General piece patterns (trapped, hanging, developed)

Feature IDs: 390-449
"""

import chess
import numpy as np
from src.utils.chess_utils import get_piece_squares


# Center squares
EXTENDED_CENTER = {
    chess.C3, chess.D3, chess.E3, chess.F3,
    chess.C4, chess.D4, chess.E4, chess.F4,
    chess.C5, chess.D5, chess.E5, chess.F5,
    chess.C6, chess.D6, chess.E6, chess.F6,
}

FIANCHETTO_SQUARES = {
    chess.B2: chess.WHITE, chess.G2: chess.WHITE,
    chess.B7: chess.BLACK, chess.G7: chess.BLACK,
}


def compute_piece_pattern_features(board: chess.Board) -> np.ndarray:
    """
    Compute all piece-specific pattern features.

    Args:
        board: Chess board

    Returns:
        Feature vector of shape (60,) with piece pattern features
    """
    features = np.zeros(60, dtype=np.float32)

    # Rook patterns (0-11)
    features[0:12] = compute_rook_patterns(board)

    # Bishop patterns (12-21)
    features[12:22] = compute_bishop_patterns(board)

    # Knight patterns (22-33)
    features[22:34] = compute_knight_patterns(board)

    # Queen patterns (34-41)
    features[34:42] = compute_queen_patterns(board)

    # General patterns (42-59)
    features[42:60] = compute_general_patterns(board)

    return features


def compute_rook_patterns(board: chess.Board) -> np.ndarray:
    """
    Compute rook pattern features.

    Returns:
        Feature vector of shape (12,)
    """
    features = np.zeros(12, dtype=np.float32)

    for color_idx, color in enumerate([chess.WHITE, chess.BLACK]):
        rooks = get_piece_squares(board, chess.ROOK, color)

        on_open = 0
        on_half_open = 0
        on_7th = 0
        on_8th = 0
        doubled = 0
        connected = 0

        file_counts = {}

        for rook_square in rooks:
            file = chess.square_file(rook_square)
            rank = chess.square_rank(rook_square)

            # Track files for doubling
            file_counts[file] = file_counts.get(file, 0) + 1

            # Check if on open/half-open file
            has_white_pawn = False
            has_black_pawn = False

            for r in range(8):
                sq = chess.square(file, r)
                piece = board.piece_at(sq)
                if piece and piece.piece_type == chess.PAWN:
                    if piece.color == chess.WHITE:
                        has_white_pawn = True
                    else:
                        has_black_pawn = True

            if not has_white_pawn and not has_black_pawn:
                on_open += 1
            elif (color == chess.WHITE and not has_white_pawn) or (color == chess.BLACK and not has_black_pawn):
                on_half_open += 1

            # Check rank
            if color == chess.WHITE and rank == 6:  # 7th rank for white
                on_7th += 1
            elif color == chess.BLACK and rank == 1:  # 2nd rank for black
                on_7th += 1

            if color == chess.WHITE and rank == 7:  # 8th rank
                on_8th += 1
            elif color == chess.BLACK and rank == 0:  # 1st rank
                on_8th += 1

            # Check if defended by another rook
            defenders = board.attackers(color, rook_square)
            for defender_sq in defenders:
                defender = board.piece_at(defender_sq)
                if defender and defender.piece_type == chess.ROOK:
                    connected += 1
                    break

        # Check for doubled rooks
        for count in file_counts.values():
            if count >= 2:
                doubled += 1

        base_idx = color_idx * 6
        features[base_idx] = on_open
        features[base_idx + 1] = on_half_open
        features[base_idx + 2] = on_7th
        features[base_idx + 3] = on_8th
        features[base_idx + 4] = min(doubled, 1)  # Binary
        features[base_idx + 5] = min(connected, 2)  # Up to 2

    return features


def compute_bishop_patterns(board: chess.Board) -> np.ndarray:
    """
    Compute bishop pattern features.

    Returns:
        Feature vector of shape (10,)
    """
    features = np.zeros(10, dtype=np.float32)

    for color_idx, color in enumerate([chess.WHITE, chess.BLACK]):
        bishops = get_piece_squares(board, chess.BISHOP, color)

        has_light = False
        has_dark = False
        fianchetto = 0
        blocked = 0

        for bishop_square in bishops:
            # Check square color
            if (chess.square_rank(bishop_square) + chess.square_file(bishop_square)) % 2 == 0:
                has_dark = True
            else:
                has_light = True

            # Check fianchetto
            if bishop_square in FIANCHETTO_SQUARES and FIANCHETTO_SQUARES[bishop_square] == color:
                fianchetto += 1

            # Check if blocked by own pawns
            # Count pawns on same diagonal color
            pawn_blocks = 0
            for pawn_sq in get_piece_squares(board, chess.PAWN, color):
                if (chess.square_rank(pawn_sq) + chess.square_file(pawn_sq)) % 2 == (chess.square_rank(bishop_square) + chess.square_file(bishop_square)) % 2:
                    pawn_blocks += 1

            if pawn_blocks >= 4:  # Heavily blocked
                blocked += 1

        base_idx = color_idx * 5
        features[base_idx] = 1 if has_light and has_dark else 0  # Bishop pair
        features[base_idx + 1] = 1 if has_light else 0
        features[base_idx + 2] = 1 if has_dark else 0
        features[base_idx + 3] = blocked
        features[base_idx + 4] = fianchetto

    return features


def compute_knight_patterns(board: chess.Board) -> np.ndarray:
    """
    Compute knight pattern features.

    Returns:
        Feature vector of shape (12,)
    """
    features = np.zeros(12, dtype=np.float32)

    for color_idx, color in enumerate([chess.WHITE, chess.BLACK]):
        knights = get_piece_squares(board, chess.KNIGHT, color)

        outpost = 0
        on_rim = 0
        centralized = 0
        near_king = 0
        trapped = 0

        king_square = board.king(color)

        for knight_square in knights:
            file = chess.square_file(knight_square)
            rank = chess.square_rank(knight_square)

            # On rim (edge of board)
            if file == 0 or file == 7 or rank == 0 or rank == 7:
                on_rim += 1

            # Centralized
            if knight_square in EXTENDED_CENTER:
                centralized += 1

            # Near king
            if king_square is not None:
                king_file = chess.square_file(king_square)
                king_rank = chess.square_rank(king_square)
                if abs(king_file - file) <= 2 and abs(king_rank - rank) <= 2:
                    near_king += 1

            # Outpost (defended by pawn, advanced square)
            is_defended_by_pawn = False
            pawns = get_piece_squares(board, chess.PAWN, color)

            for pawn_sq in pawns:
                if board.is_attacked_by(color, knight_square):
                    attacker = board.piece_at(pawn_sq)
                    if attacker and attacker.piece_type == chess.PAWN:
                        is_defended_by_pawn = True
                        break

            advanced = (color == chess.WHITE and rank >= 4) or (color == chess.BLACK and rank <= 3)

            if is_defended_by_pawn and advanced:
                outpost += 1

            # Trapped (< 3 legal moves)
            legal_moves = 0
            for move in board.legal_moves:
                if move.from_square == knight_square:
                    legal_moves += 1
                    if legal_moves >= 3:
                        break

            if legal_moves < 3:
                trapped += 1

        base_idx = color_idx * 6
        features[base_idx] = outpost
        features[base_idx + 1] = on_rim
        features[base_idx + 2] = centralized
        features[base_idx + 3] = near_king
        features[base_idx + 4] = 1 if len(knights) == 2 else 0  # Both knights
        features[base_idx + 5] = trapped

    return features


def compute_queen_patterns(board: chess.Board) -> np.ndarray:
    """
    Compute queen pattern features.

    Returns:
        Feature vector of shape (8,)
    """
    features = np.zeros(8, dtype=np.float32)

    for color_idx, color in enumerate([chess.WHITE, chess.BLACK]):
        queens = get_piece_squares(board, chess.QUEEN, color)

        centralized = 0
        active = 0
        premature = 0
        trade_available = 0

        for queen_square in queens:
            # Centralized
            if queen_square in EXTENDED_CENTER:
                centralized += 1

            # Active (many moves)
            legal_moves = sum(1 for move in board.legal_moves if move.from_square == queen_square)
            if legal_moves >= 10:
                active += 1

            # Premature development (queen out before minors developed)
            if color == chess.WHITE and chess.square_rank(queen_square) >= 2:
                # Check if minor pieces are still on back rank
                back_rank_minors = 0
                for piece_type in [chess.KNIGHT, chess.BISHOP]:
                    for sq in get_piece_squares(board, piece_type, color):
                        if chess.square_rank(sq) == 0:
                            back_rank_minors += 1

                if back_rank_minors >= 2:
                    premature += 1

            elif color == chess.BLACK and chess.square_rank(queen_square) <= 5:
                back_rank_minors = 0
                for piece_type in [chess.KNIGHT, chess.BISHOP]:
                    for sq in get_piece_squares(board, piece_type, color):
                        if chess.square_rank(sq) == 7:
                            back_rank_minors += 1

                if back_rank_minors >= 2:
                    premature += 1

            # Trade available
            enemy_queens = get_piece_squares(board, chess.QUEEN, not color)
            for enemy_queen in enemy_queens:
                if board.is_attacked_by(color, enemy_queen) and board.is_attacked_by(not color, queen_square):
                    trade_available += 1

        base_idx = color_idx * 4
        features[base_idx] = centralized
        features[base_idx + 1] = active
        features[base_idx + 2] = premature
        features[base_idx + 3] = min(trade_available, 1)

    return features


def compute_general_patterns(board: chess.Board) -> np.ndarray:
    """
    Compute general piece patterns (trapped, hanging, developed).

    Returns:
        Feature vector of shape (18,)
    """
    features = np.zeros(18, dtype=np.float32)

    for color_idx, color in enumerate([chess.WHITE, chess.BLACK]):
        trapped_count = 0
        hanging_count = 0
        developed_count = 0

        # Count developed pieces (not on back rank)
        back_rank = 0 if color == chess.WHITE else 7

        for piece_type in [chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN]:
            pieces = get_piece_squares(board, piece_type, color)

            for piece_square in pieces:
                # Developed
                if chess.square_rank(piece_square) != back_rank:
                    developed_count += 1

                # Trapped
                legal_moves = sum(1 for move in board.legal_moves if move.from_square == piece_square)
                if legal_moves < 3:
                    trapped_count += 1

                # Hanging (attacked and not defended)
                attackers = board.attackers(not color, piece_square)
                defenders = board.attackers(color, piece_square)

                if len(attackers) > 0 and len(defenders) == 0:
                    hanging_count += 1

        base_idx = color_idx * 9
        features[base_idx] = trapped_count
        features[base_idx + 1] = hanging_count
        features[base_idx + 2] = developed_count

        # Per piece type trapped/hanging
        for piece_type_idx, piece_type in enumerate([chess.KNIGHT, chess.BISHOP, chess.ROOK]):
            pieces = get_piece_squares(board, piece_type, color)
            trapped = sum(1 for sq in pieces if sum(1 for m in board.legal_moves if m.from_square == sq) < 3)
            hanging = sum(1 for sq in pieces if len(board.attackers(not color, sq)) > 0 and len(board.attackers(color, sq)) == 0)

            features[base_idx + 3 + piece_type_idx * 2] = trapped
            features[base_idx + 4 + piece_type_idx * 2] = hanging

    return features


def get_piece_pattern_feature_names() -> list:
    """Get human-readable names for piece pattern features."""
    names = []

    # Rook patterns
    for color in ["White", "Black"]:
        names.extend([
            f"{color}_rook_on_open",
            f"{color}_rook_on_half_open",
            f"{color}_rook_on_7th",
            f"{color}_rook_on_8th",
            f"{color}_rooks_doubled",
            f"{color}_rooks_connected",
        ])

    # Bishop patterns
    for color in ["White", "Black"]:
        names.extend([
            f"{color}_bishop_pair",
            f"{color}_light_bishop",
            f"{color}_dark_bishop",
            f"{color}_bishop_blocked",
            f"{color}_fianchetto_bishop",
        ])

    # Knight patterns
    for color in ["White", "Black"]:
        names.extend([
            f"{color}_knight_outpost",
            f"{color}_knight_on_rim",
            f"{color}_knight_centralized",
            f"{color}_knight_near_king",
            f"{color}_knights_paired",
            f"{color}_knight_trapped",
        ])

    # Queen patterns
    for color in ["White", "Black"]:
        names.extend([
            f"{color}_queen_centralized",
            f"{color}_queen_active",
            f"{color}_queen_premature",
            f"{color}_queen_trade_available",
        ])

    # General patterns
    for color in ["White", "Black"]:
        names.extend([
            f"{color}_pieces_trapped",
            f"{color}_pieces_hanging",
            f"{color}_pieces_developed",
            f"{color}_knight_trapped_detail",
            f"{color}_knight_hanging_detail",
            f"{color}_bishop_trapped_detail",
            f"{color}_bishop_hanging_detail",
            f"{color}_rook_trapped_detail",
            f"{color}_rook_hanging_detail",
        ])

    return names
