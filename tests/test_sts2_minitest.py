"""Unit tests verifying authentic STS2 Act 1a Overgrowth mechanics."""
from __future__ import annotations

import numpy as np
from sts2_minitest.env_sts2 import (
    S2_ANGER,
    S2_BASH,
    S2_BREAKTHROUGH,
    S2_DEFEND,
    S2_ENC_BYGONE_EFFIGY,
    S2_ENC_NIBBIT_PAIR,
    S2_ENC_VANTOM,
    S2_HEAVY_BLADE,
    S2_MOLTEN_FIST,
    S2_STRIKE,
    S2_SWORD_BOOMERANG,
    S2_TREMBLE,
    S2_WOUND,
    S2RunEnv,
    create_s2_combat,
    s2_action_mask,
    s2_encode,
    step_s2_combat,
)
from env import END_TURN_ACTION


def test_vantom_slippery_caps_damage_and_dismember_adds_3_wounds():
    rng = np.random.default_rng(1)
    s = create_s2_combat(S2_ENC_VANTOM, deck=[s2_encode(S2_STRIKE)] * 10, rng=rng, ascension=0)
    v = s.enemies[0]
    assert v.hp == 173
    assert v.slippery == 8

    # Playing Heavy Blade (14 dmg) into Slippery 8 deals ONLY 1 HP and strips 1 Slippery!
    s.hand = [s2_encode(S2_HEAVY_BLADE), s2_encode(S2_SWORD_BOOMERANG, True)]
    s.energy = 3
    step_s2_combat(s, 0, rng)  # Heavy Blade -> 1 dmg
    assert v.hp == 172 and v.slippery == 7

    # Sword Boomerang+ (4 hits) strips 4 Slippery stacks!
    step_s2_combat(s, 0, rng)
    assert v.hp == 168 and v.slippery == 3

    # Exact 4-move cycle: T1 Ink Blot (7) -> T2 Inky Lance (6x2) -> T3 Dismember (26 + 3 Wounds) -> T4 Prepare (+2 Str)
    hp0 = s.player_hp
    step_s2_combat(s, END_TURN_ACTION, rng)  # Ink Blot 7
    assert s.player_hp == hp0 - 7
    step_s2_combat(s, END_TURN_ACTION, rng)  # Inky Lance 12
    assert s.player_hp == hp0 - 19
    wounds_before = sum(1 for c in (s.hand + s.draw_pile + s.discard_pile) if (c >> 1) == S2_WOUND)
    step_s2_combat(s, END_TURN_ACTION, rng)  # Dismember 26 + 3 Wounds
    assert s.player_hp == hp0 - 45
    wounds_after = sum(1 for c in (s.hand + s.draw_pile + s.discard_pile) if (c >> 1) == S2_WOUND)
    assert wounds_after == wounds_before + 3
    step_s2_combat(s, END_TURN_ACTION, rng)  # Prepare +2 Str
    assert v.strength == 2


def test_bygone_effigy_slow_multiplies_later_attacks():
    rng = np.random.default_rng(2)
    s = create_s2_combat(S2_ENC_BYGONE_EFFIGY, deck=[s2_encode(S2_STRIKE)] * 10, rng=rng)
    e = s.enemies[0]
    assert e.hp == 127 and e.has_slow and e.slow_stacks == 0

    # Play 2 Angers (0-cost, adds copy to discard) + 1 Defend -> 3 Slow stacks (+30% dmg), then Heavy Blade (14 * 1.3 = 18)!
    s.hand = [s2_encode(S2_ANGER), s2_encode(S2_ANGER), s2_encode(S2_DEFEND), s2_encode(S2_HEAVY_BLADE)]
    s.energy = 3
    step_s2_combat(s, 0, rng)  # Anger 1: 6 dmg -> Slow=1
    assert e.hp == 121 and e.slow_stacks == 1
    step_s2_combat(s, 0, rng)  # Anger 2: floor(6 * 1.1) = 6 -> Slow=2
    assert e.hp == 115 and e.slow_stacks == 2
    step_s2_combat(s, 0, rng)  # Defend: Slow=3
    assert e.slow_stacks == 3
    step_s2_combat(s, 0, rng)  # Heavy Blade: floor(14 * 1.3) = 18
    assert e.hp == 115 - 18
    # Anger added 2 copies + played 2 copies = 4 Angers in discard
    assert s.discard_pile.count(s2_encode(S2_ANGER)) == 4


def test_breakthrough_molten_fist_tremble_and_wound_unplayable():
    rng = np.random.default_rng(3)
    s = create_s2_combat(S2_ENC_NIBBIT_PAIR, deck=[s2_encode(S2_STRIKE)] * 10, rng=rng)
    s.hand = [
        s2_encode(S2_TREMBLE),         # idx 0: 3 vuln, exhaust
        s2_encode(S2_MOLTEN_FIST),     # idx 1: 10 dmg (*1.5 = 15), doubles vuln 3->6, exhaust
        s2_encode(S2_BREAKTHROUGH, True),  # idx 2: -1 HP, 13 AoE
        s2_encode(S2_WOUND),           # idx 3: unplayable!
    ]
    s.energy = 3
    mask = s2_action_mask(s)
    assert not mask[3 * 3]  # Wound cannot be played

    hp_before = s.player_hp
    step_s2_combat(s, 0 * 3 + 0, rng)  # Tremble -> slot 0 (3 vuln)
    assert s.enemies[0].vulnerable == 3
    step_s2_combat(s, 0 * 3 + 0, rng)  # Molten Fist -> slot 0 (15 dmg, vuln 3->6)
    assert s.enemies[0].hp == 42 - 15
    assert s.enemies[0].vulnerable == 6
    step_s2_combat(s, 0 * 3 + 0, rng)  # Breakthrough+ (-1 HP, 13 AoE -> 19 to vuln slot 0, 13 to slot 1)
    assert s.player_hp == hp_before - 1
    assert s.enemies[0].hp == 42 - 15 - 19
    assert s.enemies[1].hp == 42 - 13


def test_sts2_run_env_completes():
    rng = np.random.default_rng(4)
    env = S2RunEnv(rng, ascension=0)
    s = env.reset()
    steps = 0
    while not s.done and steps < 1500:
        mask = env.action_mask()
        legal = np.flatnonzero(mask)
        act = 4 if s.phase == 4 else int(legal[0])
        env.step(act)
        steps += 1
    assert s.done
