"""
Incremental computation module.

This module provides incremental updates to interaction features,
computing only the delta when moves are made instead of full recomputation.

Main classes:
- IncrementalInteractionTracker: Track and update features incrementally
"""

from src.incremental.tracker import IncrementalInteractionTracker

__all__ = [
    "IncrementalInteractionTracker",
]
