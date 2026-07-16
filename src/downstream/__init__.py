"""Downstream task utilities for MigrationGPT evaluation."""

from .gap_generator import GapConfig, generate_trajectory_gaps

__all__ = ["generate_trajectory_gaps", "GapConfig"]
