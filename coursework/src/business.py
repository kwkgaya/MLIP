# AI-GENERATED: written by Claude (Anthropic) for the student, not by the student.
"""Translate predictions into money, using the assumptions in config."""
import numpy as np

from . import config


def values():
    """Net value of a true alert and cost of a false alert (GBP)."""
    saved = (config.INTERVENTION_EFFECT * config.MINUTES_PER_INCIDENT
             * config.COST_PER_MINUTE)
    return saved - config.INTERVENTION_COST, config.INTERVENTION_COST


def break_even_threshold() -> float:
    """Act when p * saved > intervention cost."""
    gain, loss = values()
    return loss / (gain + loss)


def net_benefit(y_true, probability, threshold) -> float:
    gain, loss = values()
    alert = np.asarray(probability) >= threshold
    truth = np.asarray(y_true).astype(bool)
    return float(gain * (alert & truth).sum() - loss * (alert & ~truth).sum())
