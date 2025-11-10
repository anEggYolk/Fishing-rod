"""
Tests for incremental interaction tracking.

This module tests that incremental updates produce correct results
and provide the expected speedup.
"""

import pytest
import chess
import numpy as np

from src.incremental import IncrementalInteractionTracker
from src.interactions import InteractionEnumerator


class TestIncrementalTracker:
    """Test the IncrementalInteractionTracker class."""

    def setup_method(self):
        """Set up test fixtures."""
        self.tracker = IncrementalInteractionTracker()
        self.enumerator = InteractionEnumerator()

    def test_initialization(self):
        """Test tracker initialization."""
        board = chess.Board()
        tracker = IncrementalInteractionTracker(board)

        assert tracker.interactions.shape == (500,)
        assert tracker.delta_count == 0
        assert tracker.update_count == 0

    def test_single_move_update(self):
        """Test updating after a single move."""
        board = chess.Board()
        tracker = IncrementalInteractionTracker(board)

        move = chess.Move.from_uci("e2e4")
        board.push(move)

        tracker.update_for_move(move, board)

        assert tracker.update_count == 1
        assert tracker.delta_count > 0
        assert tracker.delta_count < 500  # Should be < full recomputation

    def test_correctness_after_move(self):
        """Test that incremental update matches full recomputation."""
        board = chess.Board()
        tracker = IncrementalInteractionTracker(board)

        move = chess.Move.from_uci("e2e4")
        board.push(move)

        tracker.update_for_move(move, board)

        # Verify correctness
        is_correct, max_error = tracker.verify_correctness(board)

        # Currently we do category-level recomputation, so should be exact
        assert is_correct, f"Incremental update incorrect, max error: {max_error}"

    def test_multiple_moves(self):
        """Test updating through multiple moves."""
        board = chess.Board()
        tracker = IncrementalInteractionTracker(board)

        moves = ["e2e4", "e7e5", "Ng1f3", "Nb8c6", "Bf1c4"]

        for move_uci in moves:
            move = chess.Move.from_uci(move_uci)
            board.push(move)
            tracker.update_for_move(move, board)

        assert tracker.update_count == len(moves)

        # Verify final position is correct
        is_correct, max_error = tracker.verify_correctness(board)
        assert is_correct

    def test_delta_count(self):
        """Test that delta count is reasonable."""
        board = chess.Board()
        tracker = IncrementalInteractionTracker(board)

        move = chess.Move.from_uci("e2e4")
        board.push(move)

        tracker.update_for_move(move, board)

        # Delta should be much less than 500
        assert tracker.delta_count < 500
        # But should be > 0
        assert tracker.delta_count > 0

    def test_average_delta(self):
        """Test average delta computation."""
        board = chess.Board()
        tracker = IncrementalInteractionTracker(board)

        moves = ["e2e4", "e7e5", "Ng1f3"]

        for move_uci in moves:
            move = chess.Move.from_uci(move_uci)
            board.push(move)
            tracker.update_for_move(move, board)

        avg_delta = tracker.get_average_delta()

        assert avg_delta > 0
        assert avg_delta < 500

    def test_reset(self):
        """Test resetting the tracker."""
        board = chess.Board()
        tracker = IncrementalInteractionTracker(board)

        # Make some moves
        move = chess.Move.from_uci("e2e4")
        board.push(move)
        tracker.update_for_move(move, board)

        assert tracker.update_count == 1

        # Reset
        tracker.reset()

        assert tracker.update_count == 0
        assert tracker.delta_count == 0

    def test_statistics(self):
        """Test getting tracker statistics."""
        board = chess.Board()
        tracker = IncrementalInteractionTracker(board)

        move = chess.Move.from_uci("e2e4")
        board.push(move)
        tracker.update_for_move(move, board)

        stats = tracker.get_statistics()

        assert "update_count" in stats
        assert "average_delta" in stats
        assert "speedup_estimate" in stats

        assert stats["update_count"] == 1
        assert stats["speedup_estimate"] > 1.0

    def test_get_interactions(self):
        """Test getting interaction vector."""
        board = chess.Board()
        tracker = IncrementalInteractionTracker(board)

        interactions = tracker.get_interactions()

        assert interactions.shape == (500,)
        assert isinstance(interactions, np.ndarray)

        # Should be a copy, not reference
        interactions[0] = 999
        assert tracker.interactions[0] != 999

    @pytest.mark.parametrize("move_uci", [
        "e2e4",
        "d2d4",
        "Ng1f3",
        "g2g3",
        "b1c3",
    ])
    def test_various_moves(self, move_uci):
        """Test incremental updates for various moves."""
        board = chess.Board()
        tracker = IncrementalInteractionTracker(board)

        move = chess.Move.from_uci(move_uci)
        board.push(move)

        tracker.update_for_move(move, board)

        # Verify correctness
        is_correct, max_error = tracker.verify_correctness(board)
        assert is_correct, f"Failed for move {move_uci}, error: {max_error}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
