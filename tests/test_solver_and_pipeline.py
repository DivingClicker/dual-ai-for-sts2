"""Tests for 1-turn lethal solver, ordering error tracker, and end-to-end smoke gate."""
from __future__ import annotations

import numpy as np
import pytest

from env import (
    BASH,
    BLOODLETTING,
    BODY_SLAM,
    DEFEND,
    DOUBLE_TAP,
    ENC_CULTIST,
    ENC_TWO_LOUSES,
    END_TURN_ACTION,
    FLEX,
    HEAVY_BLADE,
    POTION_FIRE,
    POTION_NONE,
    SHRUG_IT_OFF,
    STRIKE,
    ShadowPrice,
    create_combat_state,
    encode_card,
    step_combat,
)
from agents.solver.lethal_solver import (
    TurnOrderingTracker,
    find_deterministic_1turn_lethal,
    select_lethal_action_with_shadow_price,
)


def test_lethal_solver_finds_flex_bash_heavy_blade_order():
    rng = np.random.default_rng(1)
    s = create_combat_state(ENC_CULTIST, deck=[encode_card(STRIKE)] * 5, rng=rng)
    s.enemies[0].hp = 40
    # Need Flex (+3 Str) -> Bash (8+3=11 dmg, 2 Vuln) -> Heavy Blade (floor((14+9)*1.5)=34 dmg; total 45 >= 40)
    # Wrong order (Heavy Blade first) only deals 14 + 8 = 22 < 40!
    s.hand = [
        encode_card(HEAVY_BLADE, False), # idx 0, cost 2
        encode_card(STRIKE, False),      # idx 1, cost 1
        encode_card(BASH, False),        # idx 2, cost 2
        encode_card(FLEX, False),        # idx 3, cost 0
    ]
    s.energy = 4
    seq = find_deterministic_1turn_lethal(s, allow_potions=False, allow_bloodletting=False)
    assert seq is not None
    # Execute found sequence and verify lethal win
    sim = s.clone()
    for a in seq:
        step_combat(sim, a, rng)
    assert sim.done and sim.won


def test_lethal_solver_excludes_potion_and_bloodletting_by_default():
    rng = np.random.default_rng(2)
    s = create_combat_state(ENC_CULTIST, deck=[encode_card(STRIKE)] * 5, rng=rng)
    s.enemies[0].hp = 20
    s.hand = [encode_card(BLOODLETTING, False), encode_card(STRIKE, False)]
    s.potions = [POTION_FIRE, POTION_NONE]
    s.energy = 0
    # Without potions or bloodletting, cannot kill
    assert find_deterministic_1turn_lethal(s, allow_potions=False, allow_bloodletting=False) is None
    # With potions, Fire Potion kills!
    seq_pot = find_deterministic_1turn_lethal(s, allow_potions=True, allow_bloodletting=False)
    assert seq_pot == [30]


def test_lethal_solver_respects_shadow_price_for_potions():
    rng = np.random.default_rng(3)
    s = create_combat_state(ENC_CULTIST, deck=[encode_card(STRIKE)] * 5, hp=50, rng=rng)
    s.enemies[0].hp = 18
    s.hand = [encode_card(DEFEND, False)]
    s.potions = [POTION_FIRE, POTION_NONE]
    s.energy = 0
    # Cultist T1 intends Incantation (0 dmg) -> should NOT waste Fire Potion when w_pot=0.30!
    sp_save = ShadowPrice(w_hp=0.05, w_pot=0.30, w_risk=4.0)
    assert select_lethal_action_with_shadow_price(s, sp_save) is None

    # If Cultist intends 25 dmg (w_hp * 25 = 2.5 > w_pot = 0.20) -> SHOULD use Fire Potion!
    s.enemies[0].intent_damage = 25
    s.enemies[0].intent_hits = 1
    sp_spend = ShadowPrice(w_hp=0.10, w_pot=0.20, w_risk=4.0)
    assert select_lethal_action_with_shadow_price(s, sp_spend) == 30


def test_ordering_error_tracker_catches_all_three_mistakes():
    rng = np.random.default_rng(4)
    tracker = TurnOrderingTracker()

    # Mistake 1: Strike before Flex
    s = create_combat_state(ENC_CULTIST, deck=[encode_card(STRIKE)] * 5, rng=rng)
    s.hand = [encode_card(STRIKE, False), encode_card(FLEX, False)]
    s.energy = 3
    tracker.record_action(s, 0 * 3 + 0)  # Strike
    step_combat(s, 0 * 3 + 0, rng)
    tracker.record_action(s, 0 * 3 + 0)  # Flex
    step_combat(s, 0 * 3 + 0, rng)
    tracker.record_action(s, END_TURN_ACTION)
    assert tracker.ordering_errors == 1

    # Mistake 2: Body Slam before Shrug It Off
    s2 = create_combat_state(ENC_CULTIST, deck=[encode_card(DEFEND)] * 5, rng=rng)
    s2.hand = [encode_card(BODY_SLAM, False), encode_card(SHRUG_IT_OFF, False)]
    s2.energy = 3
    tracker.record_action(s2, 0 * 3 + 0)  # Body Slam
    step_combat(s2, 0 * 3 + 0, rng)
    tracker.record_action(s2, 0 * 3 + 0)  # Shrug It Off
    step_combat(s2, 0 * 3 + 0, rng)
    tracker.record_action(s2, END_TURN_ACTION)
    assert tracker.ordering_errors == 2

    # Mistake 3: Strike then Double Tap, then End Turn with unconsumed Double Tap
    s3 = create_combat_state(ENC_CULTIST, deck=[encode_card(STRIKE)] * 5, rng=rng)
    s3.hand = [encode_card(STRIKE, False), encode_card(DOUBLE_TAP, False)]
    s3.energy = 3
    tracker.record_action(s3, 0 * 3 + 0)  # Strike
    step_combat(s3, 0 * 3 + 0, rng)
    tracker.record_action(s3, 0 * 3 + 0)  # Double Tap
    step_combat(s3, 0 * 3 + 0, rng)
    tracker.record_action(s3, END_TURN_ACTION)
    assert tracker.ordering_errors == 3
    assert tracker.total_turns == 3


def test_macro_sp_net_receives_rl_gradients():
    """Verify MacroPolicy.sp_net is genuinely updated via RL gradients in Phase 2."""
    import torch
    from agents.macro.policy import MacroPolicy, train_macro_with_surrogate
    from agents.surrogate.model import SurrogateModel

    torch.manual_seed(0)
    surrogate = SurrogateModel()
    macro = MacroPolicy()
    before = [p.detach().clone() for p in macro.sp_net.parameters()]
    train_macro_with_surrogate(macro, surrogate, num_episodes=40, lr=1e-2, seed=0)
    after = list(macro.sp_net.parameters())
    total_delta = sum(float((a - b).abs().sum().item()) for a, b in zip(after, before))
    assert total_delta > 1e-4, f"sp_net weights did not update! delta={total_delta}"

