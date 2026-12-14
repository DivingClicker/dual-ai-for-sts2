"""Core cross-module data contracts for Toy Spire.

Zero imports from torch or agents.
"""
from __future__ import annotations

from dataclasses import dataclass

# Combat action space (size = 37)
MAX_HAND_SIZE = 10
MAX_ENEMIES = 3
MAX_POTION_SLOTS = 2
NUM_COMBAT_ACTIONS = 37
END_TURN_ACTION = 36

# Player base constants
BASE_MAX_HP = 70
BASE_ENERGY = 3
BASE_DRAW = 5
BURNING_BLOOD_HEAL = 6

# Shadow price bounds
W_HP_MIN, W_HP_MAX = 0.005, 0.25
W_POT_MIN, W_POT_MAX = 0.05, 0.50
W_RISK_MIN, W_RISK_MAX = 1.0, 10.0

# Encounter IDs
ENC_CULTIST = 0
ENC_JAW_WORM = 1
ENC_TWO_LOUSES = 2
ENC_GREMLIN_NOB = 3
ENC_MINI_GUARDIAN = 4
NUM_ENCOUNTERS = 5

ENCOUNTER_NAMES = (
    "Cultist",
    "Jaw Worm",
    "Two Louses",
    "Gremlin Nob",
    "Mini Guardian",
)


@dataclass(slots=True)
class ShadowPrice:
    w_hp: float      # Penalty weight per HP lost, range [0.005, 0.25]
    w_pot: float     # Penalty weight per potion consumed, range [0.05, 0.50]
    w_risk: float    # Death penalty weight (tail-risk aversion), range [1.0, 10.0]

    def clamped(self) -> ShadowPrice:
        return ShadowPrice(
            w_hp=min(W_HP_MAX, max(W_HP_MIN, float(self.w_hp))),
            w_pot=min(W_POT_MAX, max(W_POT_MIN, float(self.w_pot))),
            w_risk=min(W_RISK_MAX, max(W_RISK_MIN, float(self.w_risk))),
        )


@dataclass(slots=True)
class CombatTelemetry:
    win_prob: float       # Estimated win probability in [0, 1]
    mean_hp_loss: float   # Expected effective HP lost
    p90_hp_loss: float    # 90th-percentile worst-case HP loss
    mean_pot_used: float  # Expected potions consumed


def burning_blood_heal_for(ascension: int = 0) -> int:
    """A5+ tightens Burning Blood post-combat heal from 6 to 4."""
    return 4 if ascension >= 5 else BURNING_BLOOD_HEAL


def compute_combat_reward(
    shadow_price: ShadowPrice,
    hp_start: int,
    hp_end: int,
    max_hp: int,
    potions_used: int,
    is_dead: bool,
    has_burning_blood: bool = True,
    ascension: int = 0,
) -> float:
    """Compute exact terminal combat reward per AGENTS.md contract.

    effective_hp_loss = max(0, min(max_hp, hp_start + post_combat_heal) - hp_end)
    when alive; equals hp_start when dead.
    """
    if is_dead:
        effective_hp_loss = float(hp_start)
    else:
        post_heal = burning_blood_heal_for(ascension) if has_burning_blood else 0
        potential_hp = min(max_hp, hp_start + post_heal)
        effective_hp_loss = float(max(0, potential_hp - hp_end))
    return (
        -shadow_price.w_hp * effective_hp_loss
        - shadow_price.w_pot * float(potions_used)
        - shadow_price.w_risk * float(is_dead)
    )
