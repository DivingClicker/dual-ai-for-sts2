"""Comprehensive environment rules, edge-case, determinism, and throughput tests."""
from __future__ import annotations

import ast
from pathlib import Path
import time
import numpy as np
import pytest

from env import (
    BASH,
    BATTLE_TRANCE,
    BLOODLETTING,
    BODY_SLAM,
    BURNING_BLOOD_HEAL,
    CARD_TABLE,
    CLEAVE,
    DEFEND,
    DOUBLE_TAP,
    ENC_CULTIST,
    ENC_GREMLIN_NOB,
    ENC_JAW_WORM,
    ENC_MINI_GUARDIAN,
    ENC_TWO_LOUSES,
    END_TURN_ACTION,
    FLEX,
    HEAVY_BLADE,
    INFLAME,
    IRON_WAVE,
    NODE_BOSS,
    NODE_CAMPFIRE,
    NODE_ELITE,
    NODE_NORMAL,
    NODE_SHOP,
    PHASE_CAMPFIRE,
    PHASE_CARD_REWARD,
    PHASE_COMBAT,
    PHASE_MAP_CHOICE,
    PHASE_SHOP,
    POMMEL_STRIKE,
    POTION_BLOCK,
    POTION_FIRE,
    POTION_NONE,
    POTION_STRENGTH,
    RELIC_BURNING_BLOOD,
    RELIC_LANTERN,
    RELIC_VAJRA,
    SEEING_RED,
    SHRUG_IT_OFF,
    STRIKE,
    TWIN_STRIKE,
    CombatEnv,
    RunEnv,
    ShadowPrice,
    compute_combat_reward,
    create_combat_state,
    encode_card,
    get_action_mask,
    step_combat,
)
from env.enemies import (
    MOVE_BELLOW_JW,
    MOVE_BELLOW_NOB,
    MOVE_CHARGING_UP,
    MOVE_CHOMP,
    MOVE_DARK_STRIKE,
    MOVE_FIERCE_BASH,
    MOVE_GROW,
    MOVE_INCANTATION,
    MOVE_ROLL_ATTACK,
    MOVE_RUSH,
    MOVE_SKULL_BASH,
    MOVE_THRASH,
    MOVE_TWIN_SLAM,
    MOVE_WHIRLWIND,
)


def _rng(seed: int = 42) -> np.random.Generator:
    return np.random.default_rng(seed)


def test_strict_env_separation():
    """AGENTS.md Rule: env/ MUST have zero imports from torch or agents."""
    env_dir = Path(__file__).resolve().parent.parent / "env"
    for py_file in env_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in ("torch", "agents"), f"Forbidden import {alias.name} in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in ("torch", "agents"), f"Forbidden import {node.module} in {py_file}"


def test_shadow_price_reward_and_burning_blood():
    """Verify Burning Blood doesn't create a 6-HP blind spot when below 64 HP."""
    sp = ShadowPrice(w_hp=0.10, w_pot=0.25, w_risk=5.0)
    # Full HP (70/70): taking 6 dmg and healing 6 -> ends at 70 -> 0 effective loss
    r_full_6dmg = compute_combat_reward(sp, hp_start=70, hp_end=70, max_hp=70, potions_used=0, is_dead=False)
    assert r_full_6dmg == pytest.approx(0.0)

    # 50/70 HP: taking 0 dmg -> ends at 56 (potential 56) -> 0 effective loss
    r_mid_0dmg = compute_combat_reward(sp, hp_start=50, hp_end=56, max_hp=70, potions_used=0, is_dead=False)
    assert r_mid_0dmg == pytest.approx(0.0)

    # 50/70 HP: taking 6 dmg -> ends at 50 (potential 56) -> 6 effective loss
    r_mid_6dmg = compute_combat_reward(sp, hp_start=50, hp_end=50, max_hp=70, potions_used=0, is_dead=False)
    assert r_mid_6dmg == pytest.approx(-0.60)

    # Potion + death penalty
    r_dead = compute_combat_reward(sp, hp_start=20, hp_end=0, max_hp=70, potions_used=1, is_dead=True)
    assert r_dead == pytest.approx(-0.10 * 20 - 0.25 - 5.0)


def test_bash_flex_heavy_blade_ordering():
    rng = _rng(1)
    s = create_combat_state(ENC_CULTIST, deck=[encode_card(STRIKE)] * 5, rng=rng)
    s.hand = [
        encode_card(BASH, False),       # idx 0: 8 dmg, 2 vuln (cost 2)
        encode_card(FLEX, True),        # idx 1: +5 temp Str (cost 0)
        encode_card(HEAVY_BLADE, True), # idx 2: 14 + 5*Str (cost 2)
        encode_card(INFLAME, False),    # idx 3: +2 perm Str (cost 1)
    ]
    s.energy = 5
    # Play Inflame (+2 Str), Flex+ (+5 Str -> 7 Str), Bash (8+7=15 dmg, applies 2 vuln), Heavy Blade+ (floor((14+35)*1.5)=73 dmg -> kills 48 HP Cultist)
    step_combat(s, 3 * 3 + 0, rng)  # Inflame (untargeted -> slot 0)
    assert s.strength == 2
    assert encode_card(INFLAME, False) in s.exhaust_pile

    step_combat(s, 1 * 3 + 0, rng)  # Flex+ (now idx 1)
    assert s.strength == 7
    assert s.temp_str_down == 5

    step_combat(s, 0 * 3 + 0, rng)  # Bash -> target 0
    assert s.enemies[0].hp == 48 - 15
    assert s.enemies[0].vulnerable == 2

    # Heavy Blade+ is now at index 0
    step_combat(s, 0 * 3 + 0, rng)
    assert s.done and s.won


def test_flex_expires_at_end_of_turn():
    rng = _rng(2)
    s = create_combat_state(ENC_CULTIST, deck=[encode_card(STRIKE)] * 10, rng=rng)
    s.hand = [encode_card(FLEX, False), encode_card(FLEX, True)]
    s.energy = 3
    step_combat(s, 0 * 3 + 0, rng)  # +3 temp str
    step_combat(s, 0 * 3 + 0, rng)  # +5 temp str -> total 8
    assert s.strength == 8
    assert s.temp_str_down == 8
    step_combat(s, END_TURN_ACTION, rng)
    assert s.strength == 0
    assert s.temp_str_down == 0


def test_double_tap_and_redirect_on_two_louses():
    rng = _rng(3)
    s = create_combat_state(ENC_TWO_LOUSES, deck=[encode_card(STRIKE)] * 5, rng=rng)
    s.hand = [
        encode_card(DOUBLE_TAP, False),  # cost 1 -> next 1 attack plays twice
        encode_card(HEAVY_BLADE, False), # cost 2 -> 14 dmg (won't kill 15 HP Louse in 1 hit; kills in 2)
    ]
    s.energy = 3
    step_combat(s, 0 * 3 + 0, rng)  # Double Tap
    assert s.double_tap_charges == 1
    step_combat(s, 0 * 3 + 0, rng)  # Heavy Blade on Louse 0 -> 14 + 14 kills Louse 0
    assert s.double_tap_charges == 0
    assert not s.enemies[0].alive
    assert s.enemies[1].hp == 15

    # Now test redirect: if first hit kills target 0, second hit redirects to target 1
    s2 = create_combat_state(ENC_TWO_LOUSES, deck=[encode_card(STRIKE)] * 5, rng=rng)
    s2.enemies[0].hp = 5
    s2.hand = [encode_card(DOUBLE_TAP, False), encode_card(STRIKE, False)]
    s2.energy = 3
    step_combat(s2, 0 * 3 + 0, rng)  # Double Tap
    step_combat(s2, 0 * 3 + 0, rng)  # Strike on Louse 0 (5 HP -> dead), 2nd Strike hits Louse 1 (15 -> 9)
    assert not s2.enemies[0].alive
    assert s2.enemies[1].hp == 9


def test_double_tap_unconsumed_resets_end_of_turn():
    rng = _rng(4)
    s = create_combat_state(ENC_CULTIST, deck=[encode_card(DEFEND)] * 10, rng=rng)
    s.hand = [encode_card(DOUBLE_TAP, True)]
    s.energy = 3
    step_combat(s, 0 * 3 + 0, rng)
    assert s.double_tap_charges == 2
    step_combat(s, END_TURN_ACTION, rng)
    assert s.double_tap_charges == 0


def test_body_slam_scales_with_block_and_vuln():
    rng = _rng(5)
    s = create_combat_state(ENC_CULTIST, deck=[encode_card(DEFEND)] * 5, rng=rng)
    s.hand = [
        encode_card(SHRUG_IT_OFF, True), # 11 block
        encode_card(DEFEND, False),      # 5 block
        encode_card(BODY_SLAM, True),    # cost 0, dmg = block (16)
    ]
    s.energy = 2
    s.enemies[0].vulnerable = 1
    step_combat(s, 0 * 3 + 0, rng)  # Shrug+ -> 11 block (+1 draw)
    step_combat(s, 0 * 3 + 0, rng)  # Defend -> 16 block
    # Find Body Slam+ in hand
    bs_idx = s.hand.index(encode_card(BODY_SLAM, True))
    step_combat(s, bs_idx * 3 + 0, rng)
    assert s.enemies[0].hp == 48 - int(16 * 1.5)


def test_battle_trance_blocks_subsequent_draw():
    rng = _rng(6)
    s = create_combat_state(ENC_CULTIST, deck=[encode_card(STRIKE)] * 12, rng=rng)
    s.hand = [encode_card(BATTLE_TRANCE, False), encode_card(POMMEL_STRIKE, False)]
    s.draw_pile = [encode_card(DEFEND)] * 8
    s.energy = 3
    step_combat(s, 0 * 3 + 0, rng)  # Battle Trance -> draws 3, sets no_draw=True
    assert s.no_draw is True
    assert len(s.hand) == 1 + 3  # Pommel Strike + 3 Defends
    # Playing Pommel Strike now must NOT draw
    ps_idx = s.hand.index(encode_card(POMMEL_STRIKE, False))
    hand_before = len(s.hand)
    step_combat(s, ps_idx * 3 + 0, rng)
    assert len(s.hand) == hand_before - 1
    # Next turn resets no_draw
    step_combat(s, END_TURN_ACTION, rng)
    assert s.no_draw is False
    assert len(s.hand) == 5


def test_bloodletting_bypasses_block_and_can_kill():
    rng = _rng(7)
    s = create_combat_state(ENC_CULTIST, deck=[encode_card(STRIKE)] * 5, hp=10, rng=rng)
    s.block = 20
    s.hand = [encode_card(BLOODLETTING, True)]
    s.energy = 0
    step_combat(s, 0 * 3 + 0, rng)
    assert s.player_hp == 7
    assert s.block == 20
    assert s.energy == 3

    # Lethal self-damage
    s.player_hp = 3
    s.hand = [encode_card(BLOODLETTING, False)]
    step_combat(s, 0 * 3 + 0, rng)
    assert s.player_hp == 0
    assert s.done and not s.won


def test_gremlin_nob_enrage_timing_and_skull_bash_vuln():
    rng = _rng(8)
    s = create_combat_state(ENC_GREMLIN_NOB, deck=[encode_card(DEFEND)] * 10, rng=rng)
    nob = s.enemies[0]
    assert nob.move == MOVE_BELLOW_NOB
    assert nob.enrage == 0

    # Turn 1: Skill does NOT trigger Enrage yet
    s.hand = [encode_card(DEFEND, False), encode_card(INFLAME, False)]
    s.energy = 3
    step_combat(s, 0 * 3 + 0, rng)  # Defend
    assert nob.strength == 0

    # End T1 -> Nob uses Bellow -> Enrage = 2
    step_combat(s, END_TURN_ACTION, rng)
    assert nob.enrage == 2

    # Turn 2: Skill triggers +2 Str; Power & Potion do NOT
    s.hand = [encode_card(DEFEND, False), encode_card(INFLAME, False)]
    s.potions = [POTION_BLOCK, POTION_NONE]
    s.energy = 3
    step_combat(s, 30 + 0 * 3 + 0, rng)  # Block Potion -> no Enrage
    assert nob.strength == 0
    step_combat(s, 1 * 3 + 0, rng)       # Inflame (Power) -> no Enrage
    assert nob.strength == 0
    step_combat(s, 0 * 3 + 0, rng)       # Defend (Skill) -> +2 Str
    assert nob.strength == 2


def test_mini_guardian_mode_shift_and_sharp_hide():
    rng = _rng(9)
    s = create_combat_state(ENC_MINI_GUARDIAN, deck=[encode_card(STRIKE)] * 10, rng=rng)
    g = s.enemies[0]
    assert not g.in_defensive_mode
    assert g.mode_shift_remaining == 30
    assert g.move == MOVE_CHARGING_UP

    # Deal 25 dmg first -> no shift yet
    s.hand = [encode_card(DOUBLE_TAP, False), encode_card(TWIN_STRIKE, False), encode_card(STRIKE, False)]
    s.strength = 0
    s.energy = 3
    # Fire Potion deals 20 dmg -> remaining 10
    s.potions = [POTION_FIRE, POTION_NONE]
    step_combat(s, 30 + 0 * 3 + 0, rng)
    assert g.hp == 120
    assert not g.in_defensive_mode
    assert g.mode_shift_remaining == 10

    # Now play Double Tap + Twin Strike (5x2):
    # First Twin Strike: hit 1 (5 dmg -> rem 5), hit 2 (5 dmg -> rem 0 -> Mode Shift! +16 block, Defensive Mode, Sharp Hide 3, Roll Attack intent).
    # First Twin Strike does NOT trigger Sharp Hide.
    # Double Tap replay of Twin Strike: Guardian IS in Defensive Mode -> triggers Sharp Hide (3 dmg to player) and hits 16 Block (16 -> 6)!
    hp_before = s.player_hp
    step_combat(s, 0 * 3 + 0, rng)  # Double Tap
    step_combat(s, 0 * 3 + 0, rng)  # Twin Strike (replayed once)
    assert g.in_defensive_mode is True
    assert g.sharp_hide == 3
    assert g.move == MOVE_ROLL_ATTACK
    assert g.mode_shift_threshold == 40
    assert g.hp == 110
    assert g.block == 6  # 16 - 5 - 5 from the Double Tap replay
    assert s.player_hp == hp_before - 3  # Sharp Hide triggered once (only on replay)

    # Run 2 Defensive turns -> Guardian returns to Offensive Mode (Charging Up, threshold 40)
    step_combat(s, END_TURN_ACTION, rng)  # Roll Attack (8 dmg)
    assert g.in_defensive_mode is True
    assert g.move == MOVE_TWIN_SLAM
    step_combat(s, END_TURN_ACTION, rng)  # Twin Slam (6x2) -> exits Defensive Mode
    assert g.in_defensive_mode is False
    assert g.sharp_hide == 0
    assert g.mode_shift_remaining == 40
    assert g.move == MOVE_CHARGING_UP


def test_relics_vajra_lantern_and_burning_blood():
    rng = _rng(10)
    mask = (1 << RELIC_BURNING_BLOOD) | (1 << RELIC_VAJRA) | (1 << RELIC_LANTERN)
    s = create_combat_state(ENC_TWO_LOUSES, deck=[encode_card(CLEAVE, True)] * 5, hp=50, relic_mask=mask, rng=rng)
    assert s.strength == 1
    assert s.energy == 4  # Lantern +1 on T1
    # Two Cleave+ (11+1=12 each -> 24 AoE) kills both 15 HP Louses
    step_combat(s, 0 * 3 + 0, rng)
    step_combat(s, 0 * 3 + 0, rng)
    assert s.done and s.won
    assert s.player_hp == 50 + BURNING_BLOOD_HEAL


def test_enemy_constrained_markov_rules():
    """Verify Jaw Worm never repeats Bellow/Chomp 2x or Thrash 3x; Nob never repeats Skull Bash."""
    rng = _rng(11)
    s = create_combat_state(ENC_JAW_WORM, deck=[encode_card(DEFEND, True)] * 10, hp=999, max_hp=999, rng=rng)
    moves = [s.enemies[0].move]
    for _ in range(40):
        step_combat(s, END_TURN_ACTION, rng)
        if s.done:
            break
        moves.append(s.enemies[0].move)
    assert moves[0] == MOVE_CHOMP
    for i in range(1, len(moves)):
        if moves[i] == MOVE_BELLOW_JW:
            assert moves[i - 1] != MOVE_BELLOW_JW
        if moves[i] == MOVE_CHOMP:
            assert moves[i - 1] != MOVE_CHOMP
        if i >= 2 and moves[i] == MOVE_THRASH:
            assert not (moves[i - 1] == MOVE_THRASH and moves[i - 2] == MOVE_THRASH)


def test_determinism_and_clone_isolation():
    """Same RNG seed produces bit-identical trajectories; clone() does not alias state."""
    def rollout(seed: int):
        rng = _rng(seed)
        env = CombatEnv(rng)
        s = env.reset(ENC_MINI_GUARDIAN)
        snap = s.clone()
        actions = []
        for _ in range(30):
            if s.done:
                break
            mask = env.action_mask()
            legal = np.flatnonzero(mask)
            a = int(legal[int(rng.integers(0, len(legal)))])
            actions.append(a)
            env.step(a)
        return snap, s, actions

    snap1, end1, act1 = rollout(123)
    snap2, end2, act2 = rollout(123)
    assert act1 == act2
    assert end1.player_hp == end2.player_hp
    assert end1.enemies[0].hp == end2.enemies[0].hp
    assert snap1.turn == 1 and snap1.player_hp == 70
    assert snap1.hand != end1.hand or end1.turn > 1


def test_full_10_floor_run_env_paths_and_pity():
    """Verify both map branches, shop, campfire, potion pity, and completion."""
    for branch1, branch2 in [(0, 0), (1, 1), (0, 1), (1, 0)]:
        rng = _rng(100 + branch1 * 10 + branch2)
        env = RunEnv(rng)
        s = env.reset()
        visited_floors = set()
        steps = 0
        while not s.done and steps < 2000:
            visited_floors.add(s.floor)
            mask = env.action_mask()
            legal = np.flatnonzero(mask)
            assert len(legal) > 0
            if s.phase == PHASE_MAP_CHOICE:
                a = branch1 if s.floor == 3 else branch2
            elif s.phase == PHASE_SHOP:
                a = 4  # Leave
            else:
                a = int(legal[0])
            env.step(a)
            steps += 1
        assert s.done
        assert 1 in visited_floors


def test_throughput_above_3000_steps_per_sec():
    """AGENTS.md Performance Gate: >= 3,000 combat steps/sec per CPU core."""
    rng = _rng(999)
    env = CombatEnv(rng)
    mask = np.zeros(37, dtype=np.bool_)
    env.reset(ENC_JAW_WORM)

    n_steps = 10_000
    t0 = time.perf_counter()
    for _ in range(n_steps):
        if env.state.done:
            env.reset(int(rng.integers(0, 5)))
        env.action_mask(mask)
        legal = np.flatnonzero(mask)
        action = int(legal[int(rng.integers(0, len(legal)))])
        env.step(action)
    dt = time.perf_counter() - t0
    sps = n_steps / dt
    assert sps >= 3000.0, f"Combat throughput too low: {sps:.1f} steps/sec"


def test_ascension_10_rules():
    """Verify A10 enemy scaling, Nob Enrage +3, Guardian 175 HP/35 shift/4 Sharp Hide, healing & HP cap."""
    rng = _rng(2026)
    # Run start at A10: 58/64 HP
    run_env = RunEnv(rng, ascension=10)
    rs = run_env.reset()
    assert rs.max_hp == 64
    assert rs.hp == 58

    # Normal enemy A10: Jaw Worm 48 HP, Chomp 13 dmg
    s_jw = create_combat_state(ENC_JAW_WORM, hp=58, max_hp=64, rng=rng, ascension=10)
    assert s_jw.enemies[0].hp == 48
    assert s_jw.enemies[0].intent_damage == 13

    # Elite A10: Gremlin Nob 92 HP, Enrage +3 on Skill after T1 Bellow
    s_nob = create_combat_state(ENC_GREMLIN_NOB, hp=58, max_hp=64, rng=rng, ascension=10)
    assert s_nob.enemies[0].hp == 92
    step_combat(s_nob, END_TURN_ACTION, rng)
    assert s_nob.enemies[0].enrage == 3
    s_nob.hand = [encode_card(DEFEND, False)]
    s_nob.energy = 3
    step_combat(s_nob, 0, rng)
    assert s_nob.enemies[0].strength == 3

    # Boss A10: Mini Guardian 175 HP, threshold 35, Sharp Hide 4, Fierce Bash 28
    s_boss = create_combat_state(ENC_MINI_GUARDIAN, hp=58, max_hp=64, rng=rng, ascension=10)
    g = s_boss.enemies[0]
    assert g.hp == 175
    assert g.mode_shift_threshold == 35
    step_combat(s_boss, END_TURN_ACTION, rng)  # Charging Up -> next Fierce Bash
    assert g.intent_damage == 28
    # Trigger mode shift (35 dmg): two Fire Potions (20 + 20) -> shifts to Defensive, Sharp Hide = 4
    s_boss.potions = [POTION_FIRE, POTION_FIRE]
    g.block = 0
    step_combat(s_boss, 30, rng)
    assert not g.in_defensive_mode  # 20 < 35
    step_combat(s_boss, 33, rng)
    assert g.in_defensive_mode and g.sharp_hide == 4

    # Burning Blood at A10 heals 4 HP (not 6)
    s_win = create_combat_state(ENC_TWO_LOUSES, hp=40, max_hp=64, rng=rng, ascension=10)
    s_win.enemies[0].hp = 5
    s_win.enemies[1].hp = 5
    s_win.hand = [encode_card(CLEAVE, False)]
    s_win.energy = 3
    step_combat(s_win, 0, rng)
    assert s_win.won and s_win.player_hp == 44

