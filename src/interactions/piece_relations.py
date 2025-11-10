"""
Piece relationship interactions: attacks, defends, pins, x-rays, and forks.

This module computes ~200 features related to direct piece relationships.

Feature IDs: 0-199
- Attacks: 0-71 (72 types)
- Defends: 72-143 (72 types)
- Pins: 144-179 (36 types)
- X-rays: 180-195 (16 types)
- Forks: 196-199 (4 types)
"""

import chess
import numpy as np
from typing import Dict, Tuple
from src.utils.chess_utils import (
    get_piece_squares,
    get_pin_info,
    get_xray_attacks,
    get_forks,
)


# Feature indices
ATTACKS_START = 0
DEFENDS_START = 72
PINS_START = 144
XRAYS_START = 180
FORKS_START = 196


def compute_piece_relation_features(board: chess.Board) -> np.ndarray:
    """
    Compute all piece relationship features.

    Args:
        board: Chess board

    Returns:
        Feature vector of shape (200,) with piece relationship features
    """
    features = np.zeros(200, dtype=np.float32)

    # Compute attacks (0-71)
    attacks = compute_attacks(board)
    features[ATTACKS_START:ATTACKS_START + 72] = attacks

    # Compute defends (72-143)
    defends = compute_defends(board)
    features[DEFENDS_START:DEFENDS_START + 72] = defends

    # Compute pins (144-179)
    pins = compute_pins(board)
    features[PINS_START:PINS_START + 36] = pins

    # Compute x-rays (180-195)
    xrays = compute_xrays(board)
    features[XRAYS_START:XRAYS_START + 16] = xrays

    # Compute forks (196-199)
    forks = compute_forks(board)
    features[FORKS_START:FORKS_START + 4] = forks

    return features


def compute_attacks(board: chess.Board) -> np.ndarray:
    """
    Compute attack features: {Color}_{PieceType}_attacks_{Color}_{PieceType}

    Total: 6 piece types × 6 piece types × 2 colors = 72 features

    Args:
        board: Chess board

    Returns:
        Feature vector of shape (72,) with attack counts
    """
    features = np.zeros(72, dtype=np.float32)

    piece_types = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]
    colors = [chess.WHITE, chess.BLACK]

    for attacker_color in colors:
        for attacker_type in piece_types:
            # Get all pieces of this type and color
            attacker_squares = get_piece_squares(board, attacker_type, attacker_color)

            for attacker_square in attacker_squares:
                # Get all squares attacked by this piece
                attacked_squares = board.attacks(attacker_square)

                for target_square in attacked_squares:
                    target_piece = board.piece_at(target_square)

                    if target_piece is None:
                        continue

                    # Only count attacks on enemy pieces
                    if target_piece.color == attacker_color:
                        continue

                    target_type = target_piece.piece_type

                    # Compute feature index
                    # Format: attacker_color (0/1) × 36 + attacker_type (0-5) × 6 + target_type (0-5)
                    attacker_idx = piece_types.index(attacker_type)
                    target_idx = piece_types.index(target_type)
                    color_offset = 36 if attacker_color == chess.BLACK else 0

                    feature_idx = color_offset + attacker_idx * 6 + target_idx
                    features[feature_idx] += 1

    return features


def compute_defends(board: chess.Board) -> np.ndarray:
    """
    Compute defense features: {Color}_{PieceType}_defends_{Color}_{PieceType}

    Total: 6 piece types × 6 piece types × 2 colors = 72 features

    Args:
        board: Chess board

    Returns:
        Feature vector of shape (72,) with defense counts
    """
    features = np.zeros(72, dtype=np.float32)

    piece_types = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]
    colors = [chess.WHITE, chess.BLACK]

    for defender_color in colors:
        for defender_type in piece_types:
            # Get all pieces of this type and color
            defender_squares = get_piece_squares(board, defender_type, defender_color)

            for defender_square in defender_squares:
                # Get all squares defended by this piece
                defended_squares = board.attacks(defender_square)

                for target_square in defended_squares:
                    target_piece = board.piece_at(target_square)

                    if target_piece is None:
                        continue

                    # Only count defenses of friendly pieces
                    if target_piece.color != defender_color:
                        continue

                    target_type = target_piece.piece_type

                    # Compute feature index
                    defender_idx = piece_types.index(defender_type)
                    target_idx = piece_types.index(target_type)
                    color_offset = 36 if defender_color == chess.BLACK else 0

                    feature_idx = color_offset + defender_idx * 6 + target_idx
                    features[feature_idx] += 1

    return features


def compute_pins(board: chess.Board) -> np.ndarray:
    """
    Compute pin features: {Color}_{PinnerType}_pins_{PinnedType}_to_{AnchorType}

    Pinning pieces: Bishop, Rook, Queen (3 types)
    Pinned pieces: All 6 types
    Total: 3 × 6 × 2 colors = 36 features

    Args:
        board: Chess board

    Returns:
        Feature vector of shape (36,) with pin counts
    """
    features = np.zeros(36, dtype=np.float32)

    piece_types = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]
    pinning_types = [chess.BISHOP, chess.ROOK, chess.QUEEN]
    colors = [chess.WHITE, chess.BLACK]

    for color in colors:
        enemy_color = not color

        # Check all enemy pieces for pins
        for piece_type in piece_types:
            pieces = get_piece_squares(board, piece_type, enemy_color)

            for square in pieces:
                pin_info = get_pin_info(board, square)

                if pin_info is None:
                    continue

                pinner_square, pinned_square, anchor_square = pin_info
                pinner_piece = board.piece_at(pinner_square)

                if pinner_piece is None or pinner_piece.color != color:
                    continue

                pinner_type = pinner_piece.piece_type
                if pinner_type not in pinning_types:
                    continue

                pinned_piece = board.piece_at(pinned_square)
                pinned_type = pinned_piece.piece_type if pinned_piece else None

                # Compute feature index
                # Format: color (0/1) × 18 + pinner_type_idx (0-2) × 6 + pinned_type (0-5)
                pinner_idx = pinning_types.index(pinner_type)
                pinned_idx = piece_types.index(pinned_type)
                color_offset = 18 if color == chess.BLACK else 0

                feature_idx = color_offset + pinner_idx * 6 + pinned_idx
                features[feature_idx] += 1

    return features


def compute_xrays(board: chess.Board) -> np.ndarray:
    """
    Compute x-ray features: {Color}_{PieceType}_xrays_through_{BlockerType}_to_{TargetType}

    Simplified to 16 features: 2 colors × 2 xray types (bishop/rook patterns) × 4 scenarios

    Args:
        board: Chess board

    Returns:
        Feature vector of shape (16,) with x-ray counts
    """
    features = np.zeros(16, dtype=np.float32)

    colors = [chess.WHITE, chess.BLACK]
    xray_types = [chess.BISHOP, chess.ROOK, chess.QUEEN]

    for color in colors:
        for xray_type in xray_types:
            # Get all pieces that can xray
            xray_squares = get_piece_squares(board, xray_type, color)

            for xray_square in xray_squares:
                xrays = get_xray_attacks(board, xray_square)

                for xray_sq, blocker_sq, target_sq in xrays:
                    blocker_piece = board.piece_at(blocker_sq)
                    target_piece = board.piece_at(target_sq)

                    if blocker_piece is None or target_piece is None:
                        continue

                    # Categorize x-rays
                    # 0: X-ray through own piece to enemy piece
                    # 1: X-ray through enemy piece to enemy piece
                    # 2: X-ray through own piece to own piece (battery)
                    # 3: X-ray through enemy piece to own piece

                    blocker_friendly = blocker_piece.color == color
                    target_friendly = target_piece.color == color

                    if not blocker_friendly and not target_friendly:
                        scenario = 1  # Through enemy to enemy
                    elif blocker_friendly and not target_friendly:
                        scenario = 0  # Through own to enemy (most common)
                    elif blocker_friendly and target_friendly:
                        scenario = 2  # Battery setup
                    else:
                        scenario = 3  # Through enemy to own

                    # Compute feature index
                    # Format: color (0/1) × 8 + xray_pattern (0/1: bishop/rook) × 4 + scenario (0-3)
                    xray_pattern = 0 if xray_type == chess.BISHOP else 1
                    color_offset = 8 if color == chess.BLACK else 0

                    feature_idx = color_offset + xray_pattern * 4 + scenario
                    features[feature_idx] += 1

    return features


def compute_forks(board: chess.Board) -> np.ndarray:
    """
    Compute fork features: {Color}_forks_{ValueCategory}

    Simplified to 4 features:
    - White forks valuable pieces (Q/R)
    - Black forks valuable pieces
    - White forks any pieces
    - Black forks any pieces

    Args:
        board: Chess board

    Returns:
        Feature vector of shape (4,) with fork counts
    """
    features = np.zeros(4, dtype=np.float32)

    colors = [chess.WHITE, chess.BLACK]

    for color in colors:
        all_forks = 0
        valuable_forks = 0

        # Check all pieces that can fork
        for piece_type in [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]:
            pieces = get_piece_squares(board, piece_type, color)

            for square in pieces:
                forks = get_forks(board, square)

                all_forks += len(forks)

                # Count valuable forks (attacking Q or R)
                for target1, target2 in forks:
                    piece1 = board.piece_at(target1)
                    piece2 = board.piece_at(target2)

                    if piece1 and piece2:
                        if piece1.piece_type in [chess.QUEEN, chess.ROOK] or piece2.piece_type in [chess.QUEEN, chess.ROOK]:
                            valuable_forks += 1

        # Store features
        color_offset = 2 if color == chess.BLACK else 0
        features[color_offset] = valuable_forks
        features[color_offset + 1] = all_forks

    return features


def get_piece_relation_feature_names() -> list:
    """
    Get human-readable names for all piece relation features.

    Returns:
        List of feature names
    """
    names = []

    piece_names = ["Pawn", "Knight", "Bishop", "Rook", "Queen", "King"]
    color_names = ["White", "Black"]

    # Attacks (0-71)
    for color in color_names:
        for attacker in piece_names:
            for target in piece_names:
                names.append(f"{color}_{attacker}_attacks_{color_names[1-color_names.index(color)]}_{target}")

    # Defends (72-143)
    for color in color_names:
        for defender in piece_names:
            for target in piece_names:
                names.append(f"{color}_{defender}_defends_{color}_{target}")

    # Pins (144-179)
    pinners = ["Bishop", "Rook", "Queen"]
    for color in color_names:
        for pinner in pinners:
            for pinned in piece_names:
                names.append(f"{color}_{pinner}_pins_{pinned}")

    # X-rays (180-195)
    scenarios = ["through_own_to_enemy", "through_enemy_to_enemy", "battery_own_to_own", "through_enemy_to_own"]
    patterns = ["Bishop_pattern", "Rook_pattern"]
    for color in color_names:
        for pattern in patterns:
            for scenario in scenarios:
                names.append(f"{color}_{pattern}_xray_{scenario}")

    # Forks (196-199)
    for color in color_names:
        names.append(f"{color}_forks_valuable_pieces")
        names.append(f"{color}_forks_any_pieces")

    return names


# Mapping from piece type pairs to feature indices
def get_attack_feature_index(attacker_color: chess.Color, attacker_type: int, target_type: int) -> int:
    """Get feature index for a specific attack."""
    piece_types = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]
    attacker_idx = piece_types.index(attacker_type)
    target_idx = piece_types.index(target_type)
    color_offset = 36 if attacker_color == chess.BLACK else 0
    return ATTACKS_START + color_offset + attacker_idx * 6 + target_idx


def get_defense_feature_index(defender_color: chess.Color, defender_type: int, target_type: int) -> int:
    """Get feature index for a specific defense."""
    piece_types = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]
    defender_idx = piece_types.index(defender_type)
    target_idx = piece_types.index(target_type)
    color_offset = 36 if defender_color == chess.BLACK else 0
    return DEFENDS_START + color_offset + defender_idx * 6 + target_idx
