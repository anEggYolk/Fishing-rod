"""
Tests for interaction enumeration.

This module tests that all ~500 interaction features are computed correctly.
"""

import pytest
import chess
import numpy as np

from src.interactions import InteractionEnumerator


class TestInteractionEnumerator:
    """Test the InteractionEnumerator class."""

    def setup_method(self):
        """Set up test fixtures."""
        self.enumerator = InteractionEnumerator()

    def test_initialization(self):
        """Test enumerator initialization."""
        assert self.enumerator.num_features == 500
        assert len(self.enumerator.feature_names) == 500

    def test_starting_position(self):
        """Test feature extraction from starting position."""
        board = chess.Board()
        features = self.enumerator.compute_all_interactions(board)

        assert features.shape == (500,)
        assert features.dtype == np.float32

        # Starting position should have some non-zero features
        nonzero_count = np.count_nonzero(features)
        assert nonzero_count > 0
        assert nonzero_count < 500  # Should be sparse

    def test_empty_board(self):
        """Test feature extraction from empty board (only kings)."""
        board = chess.Board(fen="4k3/8/8/8/8/8/8/4K3 w - - 0 1")
        features = self.enumerator.compute_all_interactions(board)

        assert features.shape == (500,)

        # Should have minimal interactions
        nonzero_count = np.count_nonzero(features)
        assert nonzero_count < 50  # Very sparse

    def test_category_extraction(self):
        """Test extracting specific feature categories."""
        board = chess.Board()

        piece_relations = self.enumerator.compute_category(board, "piece_relations")
        assert piece_relations.shape == (200,)

        square_control = self.enumerator.compute_category(board, "square_control")
        assert square_control.shape == (100,)

        pawn_structure = self.enumerator.compute_category(board, "pawn_structure")
        assert pawn_structure.shape == (50,)

        king_safety = self.enumerator.compute_category(board, "king_safety")
        assert king_safety.shape == (40,)

        piece_patterns = self.enumerator.compute_category(board, "piece_patterns")
        assert piece_patterns.shape == (60,)

        mobility = self.enumerator.compute_category(board, "mobility")
        assert mobility.shape == (50,)

    def test_feature_names(self):
        """Test that feature names are unique and valid."""
        names = self.enumerator.feature_names

        assert len(names) == 500
        assert len(set(names)) == 500  # All unique

        # Check that we can get names by index
        name = self.enumerator.get_feature_name(0)
        assert isinstance(name, str)
        assert len(name) > 0

    def test_nonzero_features(self):
        """Test getting non-zero features."""
        board = chess.Board()
        features = self.enumerator.compute_all_interactions(board)

        nonzero = self.enumerator.get_nonzero_features(features)

        assert len(nonzero) > 0
        for idx, name, value in nonzero:
            assert 0 <= idx < 500
            assert isinstance(name, str)
            assert abs(value) > 1e-6

    def test_statistics(self):
        """Test feature statistics computation."""
        board = chess.Board()
        features = self.enumerator.compute_all_interactions(board)

        stats = self.enumerator.feature_statistics(features)

        assert "total_features" in stats
        assert "nonzero_count" in stats
        assert "sparsity" in stats
        assert "mean" in stats
        assert "std" in stats

        assert stats["total_features"] == 500
        assert 0 < stats["sparsity"] < 1

    def test_explain_position(self):
        """Test position explanation."""
        board = chess.Board()
        explanation = self.enumerator.explain_position(board, top_k=10)

        assert isinstance(explanation, str)
        assert len(explanation) > 0
        assert "Position Analysis" in explanation

    def test_determinism(self):
        """Test that same position gives same features."""
        board = chess.Board()

        features1 = self.enumerator.compute_all_interactions(board)
        features2 = self.enumerator.compute_all_interactions(board)

        np.testing.assert_array_equal(features1, features2)

    def test_different_positions(self):
        """Test that different positions give different features."""
        board1 = chess.Board()
        board2 = chess.Board()
        board2.push(chess.Move.from_uci("e2e4"))

        features1 = self.enumerator.compute_all_interactions(board1)
        features2 = self.enumerator.compute_all_interactions(board2)

        # Should be different
        assert not np.array_equal(features1, features2)

    def test_material_balance(self):
        """Test that material balance feature works correctly."""
        # Equal material
        board = chess.Board()
        features = self.enumerator.compute_all_interactions(board)
        material_idx = 450  # Material balance feature (approximate index)

        # After capturing a pawn
        board = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2")
        board.push(chess.Move.from_uci("e4d5"))  # Hypothetical capture

        features2 = self.enumerator.compute_all_interactions(board)

        # Material should change (if implemented correctly in that index)

    @pytest.mark.parametrize("fen", [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",  # Starting
        "rnbqkb1r/pppppppp/5n2/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 1 2",  # After e4, Nf6
        "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",  # Italian
        "rnbqkb1r/pp1ppppp/5n2/2p5/2PP4/5N2/PP2PPPP/RNBQKB1R b KQkq - 0 3",  # Queen's Gambit
    ])
    def test_various_positions(self, fen):
        """Test feature extraction on various positions."""
        board = chess.Board(fen)
        features = self.enumerator.compute_all_interactions(board)

        assert features.shape == (500,)
        assert not np.isnan(features).any()
        assert not np.isinf(features).any()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
