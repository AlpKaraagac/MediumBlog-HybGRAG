#!/usr/bin/env python3
"""
Static config for blog experiments.

Edit this file once, then run:
  python run_retrieval_experiments.py
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class BlogExperimentConfig:
    # Data
    dataset: str = "mag"
    split: str = "test"
    test_ratio: float = 0.1
    emb_dir: str = "emb"
    out_dir: str = "runs"

    # Runtime
    max_questions: int = 100
    device: str = "cpu"
    dtype: str = "float16"

    # LLM
    enable_llm: bool = False
    llm_model: str = "gemini-3-flash-preview"
    llm_max_questions: int = 50


DEFAULT_CONFIG = BlogExperimentConfig()
