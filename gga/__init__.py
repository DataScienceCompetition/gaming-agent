"""Local GGA protocol definitions compatible with the Kaggle GGA harness."""

from .protocol import NAMED_KEYS, Action, Observation, normalize_key, valid_key

__all__ = ["Action", "Observation", "NAMED_KEYS", "normalize_key", "valid_key"]
