"""
Alpha-beta search engine for chess.

This module implements alpha-beta pruning search with various enhancements:
- Move ordering
- Transposition table
- Quiescence search
- Iterative deepening
- Time management

The search integrates with the GNN evaluator for position evaluation.
"""

import chess
import torch
import time
import numpy as np
from typing import Optional, Tuple, Dict, List
from dataclasses import dataclass
from collections import OrderedDict

from src.models import ChessInteractionGNN, PieceGraphBuilder
from src.incremental import IncrementalInteractionTracker
from src.interactions import InteractionEnumerator


@dataclass
class SearchResult:
    """Result of a search."""
    best_move: Optional[chess.Move]
    evaluation: float
    depth: int
    nodes_searched: int
    time_elapsed: float
    nodes_per_second: int
    principal_variation: List[chess.Move]


class TranspositionTable:
    """
    Transposition table for caching position evaluations.

    Uses Zobrist hashing via python-chess built-in hash.
    """

    EXACT = 0
    LOWER_BOUND = 1
    UPPER_BOUND = 2

    def __init__(self, max_size: int = 1_000_000):
        """
        Initialize transposition table.

        Args:
            max_size: Maximum number of entries
        """
        self.max_size = max_size
        self.table: OrderedDict = OrderedDict()
        self.hits = 0
        self.misses = 0

    def store(self, board: chess.Board, depth: int, evaluation: float,
              flag: int, best_move: Optional[chess.Move] = None):
        """Store position evaluation."""
        key = chess.polyglot.zobrist_hash(board)

        # LRU cache: remove oldest if full
        if len(self.table) >= self.max_size:
            self.table.popitem(last=False)

        self.table[key] = {
            'depth': depth,
            'evaluation': evaluation,
            'flag': flag,
            'best_move': best_move,
        }

    def probe(self, board: chess.Board, depth: int, alpha: float, beta: float) -> Optional[Tuple[float, Optional[chess.Move]]]:
        """
        Probe transposition table.

        Returns:
            (evaluation, best_move) if usable, None otherwise
        """
        key = chess.polyglot.zobrist_hash(board)

        if key not in self.table:
            self.misses += 1
            return None

        entry = self.table[key]

        # Only use if depth is sufficient
        if entry['depth'] < depth:
            self.misses += 1
            return None

        self.hits += 1

        # Check if we can use this evaluation
        flag = entry['flag']
        evaluation = entry['evaluation']

        if flag == self.EXACT:
            return evaluation, entry['best_move']
        elif flag == self.LOWER_BOUND and evaluation >= beta:
            return evaluation, entry['best_move']
        elif flag == self.UPPER_BOUND and evaluation <= alpha:
            return evaluation, entry['best_move']

        # Can't use evaluation, but might use move ordering
        return None

    def get_move(self, board: chess.Board) -> Optional[chess.Move]:
        """Get best move from table if available."""
        key = chess.polyglot.zobrist_hash(board)
        if key in self.table:
            return self.table[key]['best_move']
        return None

    def clear(self):
        """Clear the table."""
        self.table.clear()
        self.hits = 0
        self.misses = 0

    def get_hit_rate(self) -> float:
        """Get cache hit rate."""
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0


class AlphaBetaSearch:
    """
    Alpha-beta search engine with GNN evaluation.

    Example:
        >>> model = ChessInteractionGNN()
        >>> search = AlphaBetaSearch(model)
        >>> board = chess.Board()
        >>> result = search.search(board, depth=10, time_limit=5.0)
        >>> print(f"Best move: {result.best_move}")
        >>> print(f"Evaluation: {result.evaluation:.2f}")
        >>> print(f"Nodes/sec: {result.nodes_per_second:,}")
    """

    # Move ordering scores
    MVV_LVA_SCORES = {
        chess.PAWN: 100,
        chess.KNIGHT: 300,
        chess.BISHOP: 300,
        chess.ROOK: 500,
        chess.QUEEN: 900,
        chess.KING: 0,
    }

    def __init__(
        self,
        model: ChessInteractionGNN,
        use_transposition_table: bool = True,
        use_quiescence: bool = True,
        use_iterative_deepening: bool = True,
        device: str = "cpu",
    ):
        """
        Initialize search engine.

        Args:
            model: Trained GNN model
            use_transposition_table: Enable transposition table
            use_quiescence: Enable quiescence search
            use_iterative_deepening: Enable iterative deepening
            device: Device for model inference
        """
        self.model = model.to(device)
        self.model.eval()

        self.device = device
        self.use_transposition_table = use_transposition_table
        self.use_quiescence = use_quiescence
        self.use_iterative_deepening = use_iterative_deepening

        # Components
        self.enumerator = InteractionEnumerator()
        self.graph_builder = PieceGraphBuilder()
        self.tt = TranspositionTable() if use_transposition_table else None

        # Search statistics
        self.nodes_searched = 0
        self.start_time = 0
        self.time_limit = float('inf')
        self.max_depth = 100

        # Principal variation
        self.pv_table: Dict[int, chess.Move] = {}

    def search(
        self,
        board: chess.Board,
        depth: int = 10,
        time_limit: Optional[float] = None,
        alpha: float = -float('inf'),
        beta: float = float('inf'),
    ) -> SearchResult:
        """
        Search for best move.

        Args:
            board: Chess position
            depth: Search depth
            time_limit: Time limit in seconds
            alpha: Alpha bound
            beta: Beta bound

        Returns:
            SearchResult with best move and evaluation
        """
        self.nodes_searched = 0
        self.start_time = time.time()
        self.time_limit = time_limit if time_limit is not None else float('inf')
        self.max_depth = depth
        self.pv_table.clear()

        if self.tt:
            self.tt.clear()

        best_move = None
        best_eval = -float('inf') if board.turn == chess.WHITE else float('inf')

        if self.use_iterative_deepening:
            # Iterative deepening
            for current_depth in range(1, depth + 1):
                if self._time_up():
                    break

                try:
                    eval_score, move = self._alpha_beta_root(
                        board, current_depth, alpha, beta
                    )

                    if move is not None:
                        best_move = move
                        best_eval = eval_score

                except TimeoutError:
                    break
        else:
            # Direct search
            try:
                best_eval, best_move = self._alpha_beta_root(
                    board, depth, alpha, beta
                )
            except TimeoutError:
                pass

        time_elapsed = time.time() - self.start_time
        nodes_per_second = int(self.nodes_searched / max(time_elapsed, 0.001))

        # Extract principal variation
        pv = self._extract_pv(board, depth)

        return SearchResult(
            best_move=best_move,
            evaluation=best_eval,
            depth=depth,
            nodes_searched=self.nodes_searched,
            time_elapsed=time_elapsed,
            nodes_per_second=nodes_per_second,
            principal_variation=pv,
        )

    def _alpha_beta_root(
        self,
        board: chess.Board,
        depth: int,
        alpha: float,
        beta: float,
    ) -> Tuple[float, Optional[chess.Move]]:
        """Root search node."""
        best_move = None
        best_eval = -float('inf') if board.turn == chess.WHITE else float('inf')

        # Order moves
        moves = self._order_moves(board, list(board.legal_moves))

        for move in moves:
            if self._time_up():
                raise TimeoutError()

            board.push(move)

            eval_score = -self._alpha_beta(board, depth - 1, -beta, -alpha)

            board.pop()

            if board.turn == chess.WHITE:
                if eval_score > best_eval:
                    best_eval = eval_score
                    best_move = move
                    self.pv_table[board.ply()] = move
                alpha = max(alpha, eval_score)
            else:
                if eval_score < best_eval:
                    best_eval = eval_score
                    best_move = move
                    self.pv_table[board.ply()] = move
                beta = min(beta, eval_score)

        return best_eval, best_move

    def _alpha_beta(
        self,
        board: chess.Board,
        depth: int,
        alpha: float,
        beta: float,
    ) -> float:
        """
        Alpha-beta search.

        Args:
            board: Current position
            depth: Remaining depth
            alpha: Alpha bound
            beta: Beta bound

        Returns:
            Evaluation score
        """
        self.nodes_searched += 1

        if self._time_up():
            raise TimeoutError()

        # Check transposition table
        if self.tt:
            tt_result = self.tt.probe(board, depth, alpha, beta)
            if tt_result is not None:
                return tt_result[0]

        # Terminal node
        if depth <= 0:
            if self.use_quiescence:
                return self._quiescence(board, alpha, beta)
            else:
                return self._evaluate(board)

        # Checkmate/stalemate
        if board.is_checkmate():
            return -10000 + board.ply()  # Prefer faster mates

        if board.is_stalemate() or board.is_insufficient_material():
            return 0

        # Fifty-move rule or repetition
        if board.can_claim_fifty_moves() or board.can_claim_threefold_repetition():
            return 0

        # Generate and order moves
        moves = self._order_moves(board, list(board.legal_moves))

        if not moves:
            return 0  # Stalemate

        best_eval = -float('inf')
        best_move = None
        flag = TranspositionTable.UPPER_BOUND

        # Search moves
        for move in moves:
            board.push(move)

            eval_score = -self._alpha_beta(board, depth - 1, -beta, -alpha)

            board.pop()

            if eval_score > best_eval:
                best_eval = eval_score
                best_move = move

            alpha = max(alpha, eval_score)

            # Beta cutoff
            if alpha >= beta:
                flag = TranspositionTable.LOWER_BOUND
                best_eval = beta
                break

        # Store in transposition table
        if self.tt:
            if best_eval <= alpha:
                flag = TranspositionTable.UPPER_BOUND
            elif best_eval >= beta:
                flag = TranspositionTable.LOWER_BOUND
            else:
                flag = TranspositionTable.EXACT

            self.tt.store(board, depth, best_eval, flag, best_move)

        return best_eval

    def _quiescence(self, board: chess.Board, alpha: float, beta: float) -> float:
        """
        Quiescence search to avoid horizon effect.

        Only searches tactical moves (captures, checks).
        """
        self.nodes_searched += 1

        if self._time_up():
            raise TimeoutError()

        # Stand pat evaluation
        stand_pat = self._evaluate(board)

        if stand_pat >= beta:
            return beta

        alpha = max(alpha, stand_pat)

        # Generate tactical moves
        tactical_moves = []
        for move in board.legal_moves:
            if board.is_capture(move) or board.gives_check(move):
                tactical_moves.append(move)

        if not tactical_moves:
            return stand_pat

        # Order tactical moves
        tactical_moves = self._order_moves(board, tactical_moves)

        for move in tactical_moves:
            board.push(move)

            score = -self._quiescence(board, -beta, -alpha)

            board.pop()

            if score >= beta:
                return beta

            alpha = max(alpha, score)

        return alpha

    def _evaluate(self, board: chess.Board) -> float:
        """
        Evaluate position using GNN.

        Returns:
            Evaluation in centipawns (white perspective)
        """
        # Extract features
        features = self.enumerator.compute_all_interactions(board)
        features_tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(self.device)

        # Build graph
        graph = self.graph_builder.build_graph(board).to(self.device)

        # Evaluate
        with torch.no_grad():
            evaluation = self.model(features_tensor, graph)

        eval_value = evaluation.item()

        # Convert to centipawns (model outputs in pawns)
        eval_cp = eval_value * 100

        # Return from current player's perspective
        if board.turn == chess.BLACK:
            eval_cp = -eval_cp

        return eval_cp

    def _order_moves(self, board: chess.Board, moves: List[chess.Move]) -> List[chess.Move]:
        """
        Order moves for better alpha-beta pruning.

        Move ordering heuristics:
        1. Hash move (from transposition table)
        2. Captures (MVV-LVA)
        3. Killer moves
        4. History heuristic
        """
        def move_score(move: chess.Move) -> int:
            score = 0

            # Hash move from TT
            if self.tt:
                hash_move = self.tt.get_move(board)
                if move == hash_move:
                    return 1_000_000

            # Captures (MVV-LVA: Most Valuable Victim - Least Valuable Attacker)
            if board.is_capture(move):
                victim = board.piece_at(move.to_square)
                attacker = board.piece_at(move.from_square)

                if victim and attacker:
                    victim_value = self.MVV_LVA_SCORES.get(victim.piece_type, 0)
                    attacker_value = self.MVV_LVA_SCORES.get(attacker.piece_type, 0)
                    score += victim_value - attacker_value // 10

            # Promotions
            if move.promotion:
                score += 800

            # Checks
            board.push(move)
            if board.is_check():
                score += 50
            board.pop()

            return score

        # Sort moves by score (descending)
        return sorted(moves, key=move_score, reverse=True)

    def _extract_pv(self, board: chess.Board, max_depth: int) -> List[chess.Move]:
        """Extract principal variation from search."""
        pv = []
        board_copy = board.copy()

        for _ in range(max_depth):
            ply = board_copy.ply()
            if ply not in self.pv_table:
                break

            move = self.pv_table[ply]
            if move not in board_copy.legal_moves:
                break

            pv.append(move)
            board_copy.push(move)

        return pv

    def _time_up(self) -> bool:
        """Check if time limit exceeded."""
        if self.time_limit == float('inf'):
            return False

        elapsed = time.time() - self.start_time
        return elapsed >= self.time_limit

    def get_statistics(self) -> dict:
        """Get search statistics."""
        stats = {
            'nodes_searched': self.nodes_searched,
            'time_elapsed': time.time() - self.start_time if self.start_time > 0 else 0,
        }

        if stats['time_elapsed'] > 0:
            stats['nodes_per_second'] = int(self.nodes_searched / stats['time_elapsed'])
        else:
            stats['nodes_per_second'] = 0

        if self.tt:
            stats['tt_hits'] = self.tt.hits
            stats['tt_misses'] = self.tt.misses
            stats['tt_hit_rate'] = self.tt.get_hit_rate()

        return stats
