"""
Interaction enumeration module.

This module provides systematic enumeration of all chess interactions
from a board position.

Main classes:
- InteractionEnumerator: Compute all ~500 interaction features

Convenience functions:
- compute_interactions: Quick feature computation
"""

from src.interactions.enumerator import (
    InteractionEnumerator,
    get_default_enumerator,
    compute_interactions,
)

__all__ = [
    "InteractionEnumerator",
    "get_default_enumerator",
    "compute_interactions",
]
