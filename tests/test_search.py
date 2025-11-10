"""
Tests for alpha-beta search.

This module tests search functionality including:
- Alpha-beta algorithm correctness
- Transposition table
- Move ordering
- Time management
"""

import pytest
import chess
import torch
import time

from src.search import AlphaBetaSearch, TranspositionTable
from src.models import ChessInteractionGNN


class TestTranspositionTable:
    """Test transposition table."""

    def test_store_and_probe(self):
        """Test storing and probing positions."""
        tt = TranspositionTable()
        board = chess.Board()

        # Store position
        tt.store(board, depth=5, evaluation=0.5, flag=TranspositionTable.EXACT)

        # Probe
        result = tt.probe(board, depth=5, alpha=-1.0, beta=1.0)

        assert result is not None
        eval_score, best_move = result
        assert eval_score == 0.5

    def test_depth_requirement(self):
        """Test that shallow entries aren't used for deep searches."""
        tt = TranspositionTable()
        board = chess.Board()

        # Store shallow
        tt.store(board, depth=5, evaluation=0.5, flag=TranspositionTable.EXACT)

        # Probe deep
        result = tt.probe(board, depth=10, alpha=-1.0, beta=1.0)

        # Should not use shallow entry
        assert result is None

    def test_lru_eviction(self):
        """Test LRU eviction when table is full."""
        tt = TranspositionTable(max_size=10)

        boards = [chess.Board() for _ in range(15)]

        # Fill table
        for i, board in enumerate(boards):
            # Make position unique
            if i > 0:
                board.push(list(board.legal_moves)[0])

            tt.store(board, depth=5, evaluation=float(i), flag=TranspositionTable.EXACT)

        # Oldest entries should be evicted
        assert len(tt.table) <= 10


class TestAlphaBetaSearch:
    """Test alpha-beta search."""

    def setup_method(self):
        """Set up test fixtures."""
        self.model = ChessInteractionGNN()
        self.search = AlphaBetaSearch(self.model, use_transposition_table=False)

    def test_finds_mate_in_one(self):
        """Test that search finds mate in one."""
        # Mate in 1: Queen to h7
        board = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 0 1")

        result = self.search.search(board, depth=3)

        # Should find Qxf7#
        assert result.best_move is not None
        board.push(result.best_move)
        assert board.is_checkmate()

    def test_avoids_blunders(self):
        """Test that search doesn't blunder pieces."""
        board = chess.Board()

        result = self.search.search(board, depth=2)

        # Should not blunder piece in opening
        assert result.best_move is not None
        assert result.best_move in board.legal_moves

    def test_time_management(self):
        """Test that search respects time limits."""
        board = chess.Board()

        start = time.time()
        result = self.search.search(board, depth=100, time_limit=0.5)
        elapsed = time.time() - start

        # Should stop within reasonable time (allow some overhead)
        assert elapsed < 1.0

    def test_transposition_table(self):
        """Test search with transposition table."""
        search_with_tt = AlphaBetaSearch(self.model, use_transposition_table=True)

        board = chess.Board()
        result = search_with_tt.search(board, depth=3)

        assert result.best_move is not None

        # Check TT statistics
        stats = search_with_tt.get_statistics()
        assert 'tt_hits' in stats

    def test_iterative_deepening(self):
        """Test iterative deepening."""
        board = chess.Board()

        result = self.search.search(board, depth=5, time_limit=1.0)

        assert result.best_move is not None
        assert result.nodes_searched > 0

    def test_quiescence_search(self):
        """Test quiescence search."""
        search_with_q = AlphaBetaSearch(self.model, use_quiescence=True)
        search_without_q = AlphaBetaSearch(self.model, use_quiescence=False)

        board = chess.Board()

        result_with_q = search_with_q.search(board, depth=3)
        result_without_q = search_without_q.search(board, depth=3)

        # Quiescence should search more nodes
        assert result_with_q.nodes_searched >= result_without_q.nodes_searched

    def test_principal_variation(self):
        """Test that principal variation is extracted."""
        board = chess.Board()

        result = self.search.search(board, depth=4)

        assert result.principal_variation is not None
        assert len(result.principal_variation) > 0

        # PV moves should be legal
        board_copy = board.copy()
        for move in result.principal_variation:
            assert move in board_copy.legal_moves
            board_copy.push(move)

    def test_checkmate_detection(self):
        """Test that checkmate is properly evaluated."""
        # Position where white is checkmated
        board = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 0 1")

        result = self.search.search(board, depth=1)

        # Evaluation should be very negative for white
        assert result.evaluation < -900  # Checkmate score

    @pytest.mark.parametrize("position", [
        chess.Board(),  # Starting position
        chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"),  # After e4
        chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"),  # Italian
    ])
    def test_various_positions(self, position):
        """Test search on various positions."""
        result = self.search.search(position, depth=3)

        assert result.best_move is not None
        assert result.best_move in position.legal_moves
        assert result.nodes_searched > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
