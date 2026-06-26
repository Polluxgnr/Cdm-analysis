"""Tests for multi-method prediction layers (Elo, Poisson, classifier)."""

from __future__ import annotations

import numpy as np

from pollux_models import elo_implied_1x2_probs, poisson_outcome_probs


def test_elo_implied_probs_sum_to_one():
    p = elo_implied_1x2_probs(1650, 1500, neutral=False)
    assert abs(sum(p.values()) - 1.0) < 1e-6
    assert p["home"] > p["away"]


def test_elo_neutral_reduces_home_edge():
    home_adv = elo_implied_1x2_probs(1600, 1500, neutral=False)
    neutral = elo_implied_1x2_probs(1600, 1500, neutral=True)
    assert home_adv["home"] > neutral["home"]


def test_poisson_outcome_probs():
    p = poisson_outcome_probs(1.4, 0.9)
    assert abs(sum(p.values()) - 1.0) < 1e-6
    assert p["home"] > p["away"]
