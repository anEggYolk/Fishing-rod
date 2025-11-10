"""
Complete pipeline demonstration.

This script demonstrates the full GNN Chess Engine pipeline:
1. Data generation from games
2. Model training
3. Evaluation
4. Search
5. Benchmarking

NOTE: This is a demonstration script. For actual use, you'll need:
- PGN files with high-quality games
- Stockfish installed
- GPU for faster training (optional but recommended)
"""

import torch
import numpy as np
from pathlib import Path

from src.training import DataGenerator, Trainer, TrainingConfig, Evaluator
from src.models import ChessInteractionGNN
from src.search import AlphaBetaSearch
from benchmarks.speed_test import SpeedBenchmark


def main():
    print("=" * 70)
    print("GNN Chess Engine - Complete Pipeline Demo")
    print("=" * 70)
    print()

    # ========================================================================
    # Step 1: Data Generation
    # ========================================================================
    print("STEP 1: Data Generation")
    print("-" * 70)

    # For demo, create sample dataset (random positions)
    # In production, use: generator.generate_from_pgn("games.pgn")

    from src.training.data_generator import create_sample_dataset

    print("Generating sample dataset (1000 positions)...")
    print("NOTE: Using random evaluations for demo. In production, use Stockfish labels.")
    print()

    full_dataset = create_sample_dataset(num_positions=1000)

    # Split into train/val/test
    generator = DataGenerator()
    train_dataset, val_dataset, test_dataset = generator.split_dataset(
        full_dataset,
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
    )

    print(f"Dataset split:")
    print(f"  Train: {len(train_dataset)} positions")
    print(f"  Val:   {len(val_dataset)} positions")
    print(f"  Test:  {len(test_dataset)} positions")
    print()

    # Save datasets
    Path("data").mkdir(exist_ok=True)
    train_dataset.save("data/train.pkl")
    val_dataset.save("data/val.pkl")
    test_dataset.save("data/test.pkl")
    print("Datasets saved to data/")
    print()

    # ========================================================================
    # Step 2: Model Training
    # ========================================================================
    print("STEP 2: Model Training")
    print("-" * 70)

    # Configure training
    config = TrainingConfig(
        # Model architecture
        piece_embed_dim=32,
        position_embed_dim=16,
        hidden_dim=64,
        num_conv_layers=3,

        # Training hyperparameters
        batch_size=32,
        learning_rate=0.001,
        num_epochs=5,  # Small for demo; use 50+ in production

        # Paths
        checkpoint_dir="checkpoints",
        log_dir="logs",

        # Device
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    print(f"Training configuration:")
    print(f"  Device: {config.device}")
    print(f"  Batch size: {config.batch_size}")
    print(f"  Learning rate: {config.learning_rate}")
    print(f"  Epochs: {config.num_epochs}")
    print()

    # Create trainer
    trainer = Trainer(config)

    # Train model
    print("Starting training...")
    print("NOTE: This is a demo with random labels. Real training needs Stockfish labels.")
    print()

    try:
        trainer.train(train_dataset, val_dataset)
    except Exception as e:
        print(f"Training skipped due to simplified demo implementation: {e}")
        print("In production, this would train the full model.")

    print()

    # ========================================================================
    # Step 3: Model Evaluation
    # ========================================================================
    print("STEP 3: Model Evaluation")
    print("-" * 70)

    # Load best model (or use current)
    model = ChessInteractionGNN()
    # model.load_state_dict(torch.load("checkpoints/best_model.pt"))

    evaluator = Evaluator(model)

    print("Evaluating on test set...")
    # metrics = evaluator.evaluate(test_dataset)
    # evaluator.print_metrics(metrics)

    print("NOTE: Skipping evaluation in demo (needs proper labels)")
    print("In production, this would show:")
    print("  - Mean Absolute Error")
    print("  - Correlation with Stockfish")
    print("  - Accuracy within thresholds")
    print()

    # ========================================================================
    # Step 4: Search Demonstration
    # ========================================================================
    print("STEP 4: Search Demonstration")
    print("-" * 70)

    import chess

    # Create search engine
    search = AlphaBetaSearch(model, use_transposition_table=True)

    # Example position
    board = chess.Board()
    print(f"Position: {board.fen()}")
    print()

    # Search
    print("Searching (depth 6, 2 second limit)...")
    result = search.search(board, depth=6, time_limit=2.0)

    print(f"\nSearch Results:")
    print(f"  Best move:       {result.best_move}")
    print(f"  Evaluation:      {result.evaluation:.2f} centipawns")
    print(f"  Depth:           {result.depth}")
    print(f"  Nodes searched:  {result.nodes_searched:,}")
    print(f"  Time:            {result.time_elapsed:.3f}s")
    print(f"  Nodes/second:    {result.nodes_per_second:,}")

    if result.principal_variation:
        pv_san = [board.san(m) for m in result.principal_variation[:5]]
        print(f"  Principal var:   {' '.join(pv_san)}")

    print()

    # ========================================================================
    # Step 5: Speed Benchmarking
    # ========================================================================
    print("STEP 5: Speed Benchmarking")
    print("-" * 70)

    benchmark = SpeedBenchmark()

    print("Running speed benchmarks (100 positions)...")
    print()

    results = benchmark.run_all(num_positions=100)

    print(f"\nBenchmark Summary:")
    print(f"  Feature extraction:  {results.feature_extraction_ms:.4f} ms")
    print(f"  Incremental update:  {results.incremental_update_ms:.4f} ms")
    print(f"  GNN inference:       {results.gnn_inference_ms:.4f} ms")
    print(f"  Nodes/second:        {results.search_nodes_per_second:,}")
    print(f"  Speedup (incr):      {results.total_speedup_estimate:.1f}x")
    print()

    # ========================================================================
    # Step 6: Strength Benchmarking (Demonstration)
    # ========================================================================
    print("STEP 6: Strength Benchmarking")
    print("-" * 70)

    print("NOTE: Strength benchmarking requires:")
    print("  1. A trained model")
    print("  2. Stockfish or other UCI engine installed")
    print("  3. Time to play multiple games")
    print()

    print("Example usage:")
    print("  from benchmarks.strength_test import StrengthBenchmark")
    print("  benchmark = StrengthBenchmark(model)")
    print("  result = benchmark.play_match(")
    print("      opponent_path='stockfish',")
    print("      opponent_config={'depth': 10},")
    print("      num_games=50,")
    print("  )")
    print("  print(f'Score: {result.wins}-{result.losses}-{result.draws}')")
    print()

    # ========================================================================
    # Summary
    # ========================================================================
    print("=" * 70)
    print("Pipeline Demo Complete!")
    print("=" * 70)
    print()
    print("Next steps for production use:")
    print("  1. Obtain high-quality PGN games (2000+ ELO)")
    print("  2. Install Stockfish for ground truth labels")
    print("  3. Generate training data (1-10M positions)")
    print("  4. Train model on GPU (several hours)")
    print("  5. Evaluate against test set")
    print("  6. Benchmark speed and strength")
    print("  7. Iterate and improve!")
    print()
    print("File structure:")
    print("  data/           - Training datasets")
    print("  checkpoints/    - Model checkpoints")
    print("  logs/           - Training logs")
    print("  benchmarks/     - Benchmark results")
    print()


if __name__ == "__main__":
    main()
