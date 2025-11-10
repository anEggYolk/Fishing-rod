"""
Main interaction enumerator that combines all feature categories.

This module provides the InteractionEnumerator class that computes
all ~500 chess interaction features from a board position.

Feature distribution:
- Piece relations (0-199): Attacks, defends, pins, x-rays, forks
- Square control (200-299): Central, wing, rank, file control
- Pawn structure (300-349): Doubled, isolated, passed, backward, chains, islands
- King safety (350-389): Pieces near king, pawn shield, open files, castling, exposure
- Piece patterns (390-449): Rook, bishop, knight, queen, general patterns
- Mobility (450-499): Piece mobility, space control, coordination, advanced metrics
"""

import chess
import numpy as np
from typing import List

from src.interactions.piece_relations import compute_piece_relation_features, get_piece_relation_feature_names
from src.interactions.square_control import compute_square_control_features, get_square_control_feature_names
from src.interactions.pawn_structure import compute_pawn_structure_features, get_pawn_structure_feature_names
from src.interactions.king_safety import compute_king_safety_features, get_king_safety_feature_names
from src.interactions.piece_patterns import compute_piece_pattern_features, get_piece_pattern_feature_names
from src.interactions.mobility import compute_mobility_features, get_mobility_feature_names


class InteractionEnumerator:
    """
    Systematically enumerate all chess interactions from a position.

    This class computes a 500-dimensional feature vector that encodes
    all meaningful chess patterns: piece relationships, square control,
    pawn structure, king safety, piece-specific patterns, and mobility.

    Example:
        >>> board = chess.Board()
        >>> enumerator = InteractionEnumerator()
        >>> features = enumerator.compute_all_interactions(board)
        >>> print(f"Feature vector shape: {features.shape}")
        Feature vector shape: (500,)
        >>> print(f"Non-zero features: {np.count_nonzero(features)}")
        Non-zero features: 127

    Attributes:
        feature_names: List of human-readable names for all 500 features
        num_features: Total number of features (500)
    """

    def __init__(self):
        """Initialize the interaction enumerator."""
        self.num_features = 500
        self.feature_names = self._build_feature_names()

        # Feature ranges for each category
        self.feature_ranges = {
            "piece_relations": (0, 200),
            "square_control": (200, 300),
            "pawn_structure": (300, 350),
            "king_safety": (350, 390),
            "piece_patterns": (390, 450),
            "mobility": (450, 500),
        }

    def compute_all_interactions(self, board: chess.Board) -> np.ndarray:
        """
        Compute all 500 interaction features from a board position.

        This performs a complete feature extraction, computing all categories
        of interactions. For incremental updates during search, use
        IncrementalInteractionTracker instead.

        Args:
            board: Chess board position

        Returns:
            Feature vector of shape (500,) with all interaction features

        Complexity:
            O(500) operations - one for each feature type

        Example:
            >>> board = chess.Board("rnbqkb1r/pppppppp/5n2/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 1")
            >>> enumerator = InteractionEnumerator()
            >>> features = enumerator.compute_all_interactions(board)
            >>> # Examine specific feature categories
            >>> piece_relations = features[0:200]
            >>> king_safety = features[350:390]
        """
        features = np.zeros(self.num_features, dtype=np.float32)

        # Compute each category
        features[0:200] = compute_piece_relation_features(board)
        features[200:300] = compute_square_control_features(board)
        features[300:350] = compute_pawn_structure_features(board)
        features[350:390] = compute_king_safety_features(board)
        features[390:450] = compute_piece_pattern_features(board)
        features[450:500] = compute_mobility_features(board)

        return features

    def compute_category(self, board: chess.Board, category: str) -> np.ndarray:
        """
        Compute features for a specific category only.

        Useful for debugging or analyzing specific aspects of a position.

        Args:
            board: Chess board
            category: One of "piece_relations", "square_control", "pawn_structure",
                     "king_safety", "piece_patterns", "mobility"

        Returns:
            Feature vector for the specified category

        Raises:
            ValueError: If category is not recognized

        Example:
            >>> board = chess.Board()
            >>> enumerator = InteractionEnumerator()
            >>> king_safety = enumerator.compute_category(board, "king_safety")
            >>> print(f"King safety features shape: {king_safety.shape}")
            King safety features shape: (40,)
        """
        if category == "piece_relations":
            return compute_piece_relation_features(board)
        elif category == "square_control":
            return compute_square_control_features(board)
        elif category == "pawn_structure":
            return compute_pawn_structure_features(board)
        elif category == "king_safety":
            return compute_king_safety_features(board)
        elif category == "piece_patterns":
            return compute_piece_pattern_features(board)
        elif category == "mobility":
            return compute_mobility_features(board)
        else:
            raise ValueError(f"Unknown category: {category}")

    def get_feature_name(self, index: int) -> str:
        """
        Get human-readable name for a feature by index.

        Args:
            index: Feature index (0-499)

        Returns:
            Feature name

        Raises:
            IndexError: If index is out of range

        Example:
            >>> enumerator = InteractionEnumerator()
            >>> name = enumerator.get_feature_name(0)
            >>> print(name)
            White_Rook_attacks_Black_Queen
        """
        if not 0 <= index < self.num_features:
            raise IndexError(f"Feature index {index} out of range [0, {self.num_features})")

        return self.feature_names[index]

    def get_category_features(self, features: np.ndarray, category: str) -> np.ndarray:
        """
        Extract features for a specific category from a full feature vector.

        Args:
            features: Full feature vector of shape (500,)
            category: Category name

        Returns:
            Subset of features for the category

        Example:
            >>> board = chess.Board()
            >>> enumerator = InteractionEnumerator()
            >>> features = enumerator.compute_all_interactions(board)
            >>> mobility = enumerator.get_category_features(features, "mobility")
            >>> print(f"Mobility features: {mobility}")
        """
        if category not in self.feature_ranges:
            raise ValueError(f"Unknown category: {category}")

        start, end = self.feature_ranges[category]
        return features[start:end]

    def get_nonzero_features(self, features: np.ndarray, threshold: float = 1e-6) -> List[tuple]:
        """
        Get all non-zero features with their names and values.

        Useful for understanding what makes a position special.

        Args:
            features: Feature vector of shape (500,)
            threshold: Minimum absolute value to consider non-zero

        Returns:
            List of (index, name, value) tuples for non-zero features

        Example:
            >>> board = chess.Board()
            >>> enumerator = InteractionEnumerator()
            >>> features = enumerator.compute_all_interactions(board)
            >>> nonzero = enumerator.get_nonzero_features(features)
            >>> print(f"Position has {len(nonzero)} active interactions")
            >>> for idx, name, value in nonzero[:5]:
            ...     print(f"{name}: {value:.2f}")
        """
        nonzero = []

        for idx, value in enumerate(features):
            if abs(value) > threshold:
                nonzero.append((idx, self.feature_names[idx], value))

        return nonzero

    def explain_position(self, board: chess.Board, top_k: int = 20) -> str:
        """
        Generate human-readable explanation of position features.

        Args:
            board: Chess board
            top_k: Number of top features to include

        Returns:
            String explanation of the position

        Example:
            >>> board = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 1")
            >>> enumerator = InteractionEnumerator()
            >>> explanation = enumerator.explain_position(board)
            >>> print(explanation)
        """
        features = self.compute_all_interactions(board)
        nonzero = self.get_nonzero_features(features)

        # Sort by absolute value
        nonzero.sort(key=lambda x: abs(x[2]), reverse=True)

        explanation = [f"Position Analysis ({len(nonzero)} active interactions)"]
        explanation.append("=" * 60)
        explanation.append("")

        # Category summaries
        for category, (start, end) in self.feature_ranges.items():
            cat_features = features[start:end]
            nonzero_count = np.count_nonzero(cat_features)
            avg_value = np.mean(np.abs(cat_features[cat_features != 0])) if nonzero_count > 0 else 0

            explanation.append(f"{category.replace('_', ' ').title():20s}: {nonzero_count:3d} active features (avg: {avg_value:.2f})")

        explanation.append("")
        explanation.append(f"Top {top_k} Most Significant Features:")
        explanation.append("-" * 60)

        for idx, name, value in nonzero[:top_k]:
            explanation.append(f"{name:50s}: {value:6.2f}")

        return "\n".join(explanation)

    def _build_feature_names(self) -> List[str]:
        """
        Build list of all feature names.

        Returns:
            List of 500 feature names
        """
        names = []

        # Piece relations (0-199)
        names.extend(get_piece_relation_feature_names())

        # Square control (200-299)
        names.extend(get_square_control_feature_names())

        # Pawn structure (300-349)
        names.extend(get_pawn_structure_feature_names())

        # King safety (350-389)
        names.extend(get_king_safety_feature_names())

        # Piece patterns (390-449)
        names.extend(get_piece_pattern_feature_names())

        # Mobility (450-499)
        names.extend(get_mobility_feature_names())

        # Ensure we have exactly 500 features
        if len(names) < 500:
            # Pad with placeholder names if needed
            while len(names) < 500:
                names.append(f"Reserved_feature_{len(names)}")
        elif len(names) > 500:
            # Truncate if too many
            names = names[:500]

        return names

    def feature_statistics(self, features: np.ndarray) -> dict:
        """
        Compute statistics about the feature vector.

        Args:
            features: Feature vector of shape (500,)

        Returns:
            Dictionary of statistics

        Example:
            >>> board = chess.Board()
            >>> enumerator = InteractionEnumerator()
            >>> features = enumerator.compute_all_interactions(board)
            >>> stats = enumerator.feature_statistics(features)
            >>> print(f"Sparsity: {stats['sparsity']:.1%}")
        """
        nonzero_count = np.count_nonzero(features)

        return {
            "total_features": self.num_features,
            "nonzero_count": nonzero_count,
            "zero_count": self.num_features - nonzero_count,
            "sparsity": 1.0 - (nonzero_count / self.num_features),
            "mean": float(np.mean(features)),
            "std": float(np.std(features)),
            "min": float(np.min(features)),
            "max": float(np.max(features)),
            "l1_norm": float(np.sum(np.abs(features))),
            "l2_norm": float(np.linalg.norm(features)),
        }

    def __repr__(self) -> str:
        """String representation."""
        return f"InteractionEnumerator(num_features={self.num_features})"


# Global instance for convenience
_default_enumerator = None


def get_default_enumerator() -> InteractionEnumerator:
    """
    Get the default global enumerator instance.

    Returns:
        Global InteractionEnumerator instance
    """
    global _default_enumerator
    if _default_enumerator is None:
        _default_enumerator = InteractionEnumerator()
    return _default_enumerator


def compute_interactions(board: chess.Board) -> np.ndarray:
    """
    Convenience function to compute interactions using default enumerator.

    Args:
        board: Chess board

    Returns:
        Feature vector of shape (500,)

    Example:
        >>> import chess
        >>> from src.interactions import compute_interactions
        >>> board = chess.Board()
        >>> features = compute_interactions(board)
    """
    return get_default_enumerator().compute_all_interactions(board)
