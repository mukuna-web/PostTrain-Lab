"""Reproducible post-training experiments for SFT, DPO, and GRPO."""

from posttrain_lab.config import ExperimentConfig, load_config
from posttrain_lab.runner import RunResult, run_experiment

__all__ = ["ExperimentConfig", "RunResult", "load_config", "run_experiment"]
__version__ = "0.1.0"
