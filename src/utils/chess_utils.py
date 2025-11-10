"""
Chess utility functions for interaction computation.

This module provides helper functions for analyzing chess positions,
including piece relationships, attacks, defenses, pins, and more.
"""

import chess
from typing import List, Set, Tuple, Optional
import numpy as np


# Piece values for material evaluation
PIECE_VALUES = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.0,
    chess.BISHOP: 3.25,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 0.0,  # King value is infinite, but 0 for material count
}


def get_piece_value(piece_type: int) -> float:
    """
    Get the material value of a piece.

    Args:
        piece_type: chess.PieceType (PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING)

    Returns:
        Material value in pawn units
    """
    return PIECE_VALUES.get(piece_type, 0.0)


def get_attackers(board: chess.Board, square: chess.Square, color: chess.Color) -> Set[chess.Square]:
    """
    Get all pieces of a given color that attack a square.

    Args:
        board: Chess board
        square: Target square
        color: Attacking color

    Returns:
        Set of squares containing attacking pieces
    """
    return board.attackers(color, square)


def get_defenders(board: chess.Board, square: chess.Square) -> Set[chess.Square]:
    """
    Get all pieces defending a piece on a square.

    Args:
        board: Chess board
        square: Square containing piece to defend

    Returns:
        Set of squares containing defending pieces
    """
    piece = board.piece_at(square)
    if piece is None:
        return set()

    return board.attackers(piece.color, square)


def is_pinned(board: chess.Board, square: chess.Square) -> bool:
    """
    Check if a piece is pinned to its king.

    Args:
        board: Chess board
        square: Square containing potentially pinned piece

    Returns:
        True if piece is pinned
    """
    piece = board.piece_at(square)
    if piece is None:
        return False

    return board.is_pinned(piece.color, square)


def get_pin_info(board: chess.Board, square: chess.Square) -> Optional[Tuple[chess.Square, chess.Square, chess.Square]]:
    """
    Get detailed information about a pin.

    Args:
        board: Chess board
        square: Square containing pinned piece

    Returns:
        Tuple of (pinner_square, pinned_square, anchor_square) or None
    """
    piece = board.piece_at(square)
    if piece is None or not is_pinned(board, square):
        return None

    # Find the king (anchor)
    king_square = board.king(piece.color)
    if king_square is None:
        return None

    # Find the pinner by checking rays from king through pinned piece
    # This is a simplified version - full implementation would check all sliding pieces
    enemy_color = not piece.color

    # Check if piece is on same rank, file, or diagonal as king
    rank_diff = chess.square_rank(square) - chess.square_rank(king_square)
    file_diff = chess.square_file(square) - chess.square_file(king_square)

    if rank_diff == 0 or file_diff == 0:
        # Rook or queen pin
        attackers = board.attackers(enemy_color, square)
        for attacker_sq in attackers:
            attacker = board.piece_at(attacker_sq)
            if attacker and attacker.piece_type in [chess.ROOK, chess.QUEEN]:
                # Check if attacker, pinned piece, and king are aligned
                if is_aligned(attacker_sq, square, king_square):
                    return (attacker_sq, square, king_square)

    elif abs(rank_diff) == abs(file_diff):
        # Bishop or queen pin
        attackers = board.attackers(enemy_color, square)
        for attacker_sq in attackers:
            attacker = board.piece_at(attacker_sq)
            if attacker and attacker.piece_type in [chess.BISHOP, chess.QUEEN]:
                if is_aligned(attacker_sq, square, king_square):
                    return (attacker_sq, square, king_square)

    return None


def is_aligned(sq1: chess.Square, sq2: chess.Square, sq3: chess.Square) -> bool:
    """
    Check if three squares are aligned (same rank, file, or diagonal).

    Args:
        sq1, sq2, sq3: Squares to check

    Returns:
        True if aligned
    """
    ranks = [chess.square_rank(sq) for sq in [sq1, sq2, sq3]]
    files = [chess.square_file(sq) for sq in [sq1, sq2, sq3]]

    # Same rank
    if ranks[0] == ranks[1] == ranks[2]:
        return True

    # Same file
    if files[0] == files[1] == files[2]:
        return True

    # Same diagonal
    rank_diffs = [ranks[1] - ranks[0], ranks[2] - ranks[1]]
    file_diffs = [files[1] - files[0], files[2] - files[1]]

    if rank_diffs[0] != 0 and file_diffs[0] != 0:
        if abs(rank_diffs[0]) == abs(file_diffs[0]) and abs(rank_diffs[1]) == abs(file_diffs[1]):
            # Check if slope is same
            if rank_diffs[0] * file_diffs[1] == rank_diffs[1] * file_diffs[0]:
                return True

    return False


def get_xray_attacks(board: chess.Board, square: chess.Square) -> List[Tuple[chess.Square, chess.Square, chess.Square]]:
    """
    Get all x-ray attacks from a square.

    An x-ray is when a sliding piece attacks through another piece.

    Args:
        board: Chess board
        square: Square containing potential x-ray attacker

    Returns:
        List of (xray_square, blocker_square, target_square) tuples
    """
    piece = board.piece_at(square)
    if piece is None or piece.piece_type not in [chess.BISHOP, chess.ROOK, chess.QUEEN]:
        return []

    xrays = []

    # Get all rays from this piece
    rays = get_ray_squares(board, square, piece.piece_type)

    for ray in rays:
        if len(ray) < 2:
            continue

        # First piece on ray is the blocker
        blocker_square = ray[0]

        # Check if there's a target behind the blocker
        if len(ray) >= 2:
            target_square = ray[1]
            target = board.piece_at(target_square)

            if target is not None:
                xrays.append((square, blocker_square, target_square))

    return xrays


def get_ray_squares(board: chess.Board, square: chess.Square, piece_type: int) -> List[List[chess.Square]]:
    """
    Get all squares along rays from a square for a sliding piece.

    Args:
        board: Chess board
        square: Starting square
        piece_type: BISHOP, ROOK, or QUEEN

    Returns:
        List of rays, where each ray is a list of squares in order
    """
    rays = []

    if piece_type in [chess.ROOK, chess.QUEEN]:
        # Rook rays (4 directions)
        for direction in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            ray = get_ray_in_direction(board, square, direction)
            if ray:
                rays.append(ray)

    if piece_type in [chess.BISHOP, chess.QUEEN]:
        # Bishop rays (4 diagonal directions)
        for direction in [(1, 1), (1, -1), (-1, 1), (-1, -1)]:
            ray = get_ray_in_direction(board, square, direction)
            if ray:
                rays.append(ray)

    return rays


def get_ray_in_direction(board: chess.Board, square: chess.Square, direction: Tuple[int, int]) -> List[chess.Square]:
    """
    Get squares along a ray in a specific direction.

    Args:
        board: Chess board
        square: Starting square
        direction: (rank_delta, file_delta)

    Returns:
        List of squares along the ray (occupied squares only)
    """
    ray = []
    rank = chess.square_rank(square)
    file = chess.square_file(square)

    rank_delta, file_delta = direction

    while True:
        rank += rank_delta
        file += file_delta

        if not (0 <= rank < 8 and 0 <= file < 8):
            break

        current_square = chess.square(file, rank)
        piece = board.piece_at(current_square)

        if piece is not None:
            ray.append(current_square)

        # Stop at first piece for x-ray detection
        # (we want pieces on the ray, not empty squares)

    return ray


def get_forks(board: chess.Board, square: chess.Square) -> List[Tuple[chess.Square, chess.Square]]:
    """
    Get all pairs of pieces that are forked from a square.

    Args:
        board: Chess board
        square: Square containing forking piece

    Returns:
        List of (target1_square, target2_square) tuples
    """
    piece = board.piece_at(square)
    if piece is None:
        return []

    # Get all squares attacked by this piece
    attacked_squares = []
    for move in board.legal_moves:
        if move.from_square == square:
            target = board.piece_at(move.to_square)
            if target is not None and target.color != piece.color:
                attacked_squares.append(move.to_square)

    # Also check non-capture attacks
    board_copy = board.copy()
    board_copy.turn = piece.color

    for target_square in chess.SQUARES:
        if board.is_attacked_by(piece.color, target_square):
            target = board.piece_at(target_square)
            if target is not None and target.color != piece.color:
                if target_square not in attacked_squares:
                    attacked_squares.append(target_square)

    # Find all pairs (forks)
    forks = []
    for i, sq1 in enumerate(attacked_squares):
        for sq2 in attacked_squares[i+1:]:
            forks.append((sq1, sq2))

    return forks


def distance(sq1: chess.Square, sq2: chess.Square) -> int:
    """
    Get Chebyshev distance (max of rank/file distance) between two squares.

    Args:
        sq1, sq2: Squares

    Returns:
        Distance (0-7)
    """
    rank_dist = abs(chess.square_rank(sq1) - chess.square_rank(sq2))
    file_dist = abs(chess.square_file(sq1) - chess.square_file(sq2))
    return max(rank_dist, file_dist)


def manhattan_distance(sq1: chess.Square, sq2: chess.Square) -> int:
    """
    Get Manhattan distance (sum of rank/file distance) between two squares.

    Args:
        sq1, sq2: Squares

    Returns:
        Distance (0-14)
    """
    rank_dist = abs(chess.square_rank(sq1) - chess.square_rank(sq2))
    file_dist = abs(chess.square_file(sq1) - chess.square_file(sq2))
    return rank_dist + file_dist


def get_piece_squares(board: chess.Board, piece_type: int, color: chess.Color) -> List[chess.Square]:
    """
    Get all squares containing a specific piece type and color.

    Args:
        board: Chess board
        piece_type: PAWN, KNIGHT, BISHOP, ROOK, QUEEN, or KING
        color: WHITE or BLACK

    Returns:
        List of squares
    """
    squares = []
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece and piece.piece_type == piece_type and piece.color == color:
            squares.append(square)
    return squares


def get_between_squares(sq1: chess.Square, sq2: chess.Square) -> Set[chess.Square]:
    """
    Get squares between two squares (if they're aligned).

    Args:
        sq1, sq2: Squares

    Returns:
        Set of squares between sq1 and sq2 (exclusive)
    """
    return chess.SquareSet(chess.between(sq1, sq2))


def is_passed_pawn(board: chess.Board, square: chess.Square) -> bool:
    """
    Check if a pawn is passed (no enemy pawns in front or adjacent files).

    Args:
        board: Chess board
        square: Square containing pawn

    Returns:
        True if pawn is passed
    """
    piece = board.piece_at(square)
    if piece is None or piece.piece_type != chess.PAWN:
        return False

    file = chess.square_file(square)
    rank = chess.square_rank(square)
    color = piece.color

    # Check files: current, left, right
    files_to_check = [file]
    if file > 0:
        files_to_check.append(file - 1)
    if file < 7:
        files_to_check.append(file + 1)

    # Check ranks ahead
    if color == chess.WHITE:
        ranks_ahead = range(rank + 1, 8)
    else:
        ranks_ahead = range(0, rank)

    # Check for enemy pawns
    for check_file in files_to_check:
        for check_rank in ranks_ahead:
            check_square = chess.square(check_file, check_rank)
            check_piece = board.piece_at(check_square)
            if check_piece and check_piece.piece_type == chess.PAWN and check_piece.color != color:
                return False

    return True


def is_isolated_pawn(board: chess.Board, square: chess.Square) -> bool:
    """
    Check if a pawn is isolated (no friendly pawns on adjacent files).

    Args:
        board: Chess board
        square: Square containing pawn

    Returns:
        True if pawn is isolated
    """
    piece = board.piece_at(square)
    if piece is None or piece.piece_type != chess.PAWN:
        return False

    file = chess.square_file(square)
    color = piece.color

    # Check adjacent files
    files_to_check = []
    if file > 0:
        files_to_check.append(file - 1)
    if file < 7:
        files_to_check.append(file + 1)

    # Check for friendly pawns
    for check_file in files_to_check:
        for check_rank in range(8):
            check_square = chess.square(check_file, check_rank)
            check_piece = board.piece_at(check_square)
            if check_piece and check_piece.piece_type == chess.PAWN and check_piece.color == color:
                return False

    return True


def is_backward_pawn(board: chess.Board, square: chess.Square) -> bool:
    """
    Check if a pawn is backward (behind all friendly pawns on adjacent files
    and cannot advance safely).

    Args:
        board: Chess board
        square: Square containing pawn

    Returns:
        True if pawn is backward
    """
    piece = board.piece_at(square)
    if piece is None or piece.piece_type != chess.PAWN:
        return False

    file = chess.square_file(square)
    rank = chess.square_rank(square)
    color = piece.color

    # Check if there are friendly pawns on adjacent files ahead of this pawn
    files_to_check = []
    if file > 0:
        files_to_check.append(file - 1)
    if file < 7:
        files_to_check.append(file + 1)

    has_pawns_ahead = False

    for check_file in files_to_check:
        for check_rank in range(8):
            check_square = chess.square(check_file, check_rank)
            check_piece = board.piece_at(check_square)
            if check_piece and check_piece.piece_type == chess.PAWN and check_piece.color == color:
                if (color == chess.WHITE and check_rank > rank) or (color == chess.BLACK and check_rank < rank):
                    has_pawns_ahead = True
                    break

    if not has_pawns_ahead:
        return False

    # Check if pawn can advance safely
    if color == chess.WHITE:
        advance_square = chess.square(file, rank + 1)
    else:
        advance_square = chess.square(file, rank - 1)

    # If advance square is attacked by enemy pawn, pawn is backward
    enemy_color = not color
    if board.is_attacked_by(enemy_color, advance_square):
        attackers = board.attackers(enemy_color, advance_square)
        for attacker_sq in attackers:
            attacker = board.piece_at(attacker_sq)
            if attacker and attacker.piece_type == chess.PAWN:
                return True

    return False


def count_pawn_islands(board: chess.Board, color: chess.Color) -> int:
    """
    Count pawn islands (groups of connected pawns).

    Args:
        board: Chess board
        color: Color to check

    Returns:
        Number of pawn islands
    """
    pawn_files = set()
    for square in get_piece_squares(board, chess.PAWN, color):
        pawn_files.add(chess.square_file(square))

    if not pawn_files:
        return 0

    # Count groups of consecutive files
    sorted_files = sorted(pawn_files)
    islands = 1

    for i in range(1, len(sorted_files)):
        if sorted_files[i] - sorted_files[i-1] > 1:
            islands += 1

    return islands
