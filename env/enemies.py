"""Enemy constrained-Markov state machines for Toy Spire.

Zero imports from torch or agents.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .contracts import (
    ENC_CULTIST,
    ENC_JAW_WORM,
    ENC_TWO_LOUSES,
    ENC_GREMLIN_NOB,
    ENC_MINI_GUARDIAN,
)

# Enemy Kind IDs
ENEMY_CULTIST = 0
ENEMY_JAW_WORM = 1
ENEMY_LOUSE = 2
ENEMY_GREMLIN_NOB = 3
ENEMY_MINI_GUARDIAN = 4
NUM_ENEMY_KINDS = 5

# Intent Type IDs (for observations & execution)
INTENT_ATTACK = 0
INTENT_DEFEND = 1
INTENT_BUFF = 2
INTENT_ATTACK_DEFEND = 3
INTENT_ATTACK_DEBUFF = 4
INTENT_DEFEND_BUFF = 5
NUM_INTENT_TYPES = 6

# Move IDs (unique per enemy behavior)
MOVE_NONE = -1
# Cultist
MOVE_INCANTATION = 0
MOVE_DARK_STRIKE = 1
# Jaw Worm
MOVE_CHOMP = 2
MOVE_BELLOW_JW = 3
MOVE_THRASH = 4
# Louse
MOVE_BITE = 5
MOVE_GROW = 6
# Gremlin Nob
MOVE_BELLOW_NOB = 7
MOVE_RUSH = 8
MOVE_SKULL_BASH = 9
# Mini Guardian
MOVE_CHARGING_UP = 10
MOVE_FIERCE_BASH = 11
MOVE_WHIRLWIND = 12
MOVE_ROLL_ATTACK = 13
MOVE_TWIN_SLAM = 14


@dataclass(slots=True)
class EnemyState:
    kind: int
    hp: int
    max_hp: int
    block: int = 0
    strength: int = 0
    vulnerable: int = 0
    ritual: int = 0
    ritual_skip_first: bool = False
    enrage: int = 0
    # Mini Guardian fields
    in_defensive_mode: bool = False
    sharp_hide: int = 0
    mode_shift_threshold: int = 0
    mode_shift_remaining: int = 0
    cycle_step: int = 0
    # Intent & history
    move: int = MOVE_NONE
    last_move: int = MOVE_NONE
    last_move2: int = MOVE_NONE
    intent_type: int = INTENT_BUFF
    intent_damage: int = 0
    intent_hits: int = 0
    intent_block: int = 0
    intent_vuln: int = 0
    turn_count: int = 0
    ascension: int = 0

    def clone(self) -> EnemyState:
        return EnemyState(
            kind=self.kind,
            hp=self.hp,
            max_hp=self.max_hp,
            block=self.block,
            strength=self.strength,
            vulnerable=self.vulnerable,
            ritual=self.ritual,
            ritual_skip_first=self.ritual_skip_first,
            enrage=self.enrage,
            in_defensive_mode=self.in_defensive_mode,
            sharp_hide=self.sharp_hide,
            mode_shift_threshold=self.mode_shift_threshold,
            mode_shift_remaining=self.mode_shift_remaining,
            cycle_step=self.cycle_step,
            move=self.move,
            last_move=self.last_move,
            last_move2=self.last_move2,
            intent_type=self.intent_type,
            intent_damage=self.intent_damage,
            intent_hits=self.intent_hits,
            intent_block=self.intent_block,
            intent_vuln=self.intent_vuln,
            turn_count=self.turn_count,
            ascension=self.ascension,
        )

    @property
    def alive(self) -> bool:
        return self.hp > 0


def set_enemy_move(enemy: EnemyState, move: int) -> None:
    """Populate intent fields from a chosen move ID (respecting enemy.ascension)."""
    enemy.move = move
    enemy.intent_damage = 0
    enemy.intent_hits = 0
    enemy.intent_block = 0
    enemy.intent_vuln = 0
    asc = enemy.ascension
    norm_dmg_bonus = 2 if asc >= 2 else 0
    elite_dmg_bonus = 2 if asc >= 4 else 0

    if move == MOVE_INCANTATION:
        enemy.intent_type = INTENT_BUFF
    elif move == MOVE_DARK_STRIKE:
        enemy.intent_type = INTENT_ATTACK
        enemy.intent_damage = 6 + norm_dmg_bonus
        enemy.intent_hits = 1
    elif move == MOVE_CHOMP:
        enemy.intent_type = INTENT_ATTACK
        enemy.intent_damage = 11 + norm_dmg_bonus
        enemy.intent_hits = 1
    elif move == MOVE_BELLOW_JW:
        enemy.intent_type = INTENT_DEFEND_BUFF
        enemy.intent_block = 6
    elif move == MOVE_THRASH:
        enemy.intent_type = INTENT_ATTACK_DEFEND
        enemy.intent_damage = 7 + norm_dmg_bonus
        enemy.intent_hits = 1
        enemy.intent_block = 5
    elif move == MOVE_BITE:
        enemy.intent_type = INTENT_ATTACK
        enemy.intent_damage = 6 + norm_dmg_bonus
        enemy.intent_hits = 1
    elif move == MOVE_GROW:
        enemy.intent_type = INTENT_BUFF
    elif move == MOVE_BELLOW_NOB:
        enemy.intent_type = INTENT_BUFF
    elif move == MOVE_RUSH:
        enemy.intent_type = INTENT_ATTACK
        enemy.intent_damage = 14 + elite_dmg_bonus
        enemy.intent_hits = 1
    elif move == MOVE_SKULL_BASH:
        enemy.intent_type = INTENT_ATTACK_DEBUFF
        enemy.intent_damage = 6 + elite_dmg_bonus
        enemy.intent_hits = 1
        enemy.intent_vuln = 2
    elif move == MOVE_CHARGING_UP:
        enemy.intent_type = INTENT_DEFEND
        enemy.intent_block = 9
    elif move == MOVE_FIERCE_BASH:
        enemy.intent_type = INTENT_ATTACK
        enemy.intent_damage = 28 if asc >= 8 else 24
        enemy.intent_hits = 1
    elif move == MOVE_WHIRLWIND:
        enemy.intent_type = INTENT_ATTACK
        enemy.intent_damage = 6 if asc >= 8 else 5
        enemy.intent_hits = 2
    elif move == MOVE_ROLL_ATTACK:
        enemy.intent_type = INTENT_ATTACK
        enemy.intent_damage = 10 if asc >= 8 else 8
        enemy.intent_hits = 1
    elif move == MOVE_TWIN_SLAM:
        enemy.intent_type = INTENT_ATTACK
        enemy.intent_damage = 7 if asc >= 8 else 6
        enemy.intent_hits = 2
    else:
        raise ValueError(f"Unknown move id: {move}")


def roll_next_intent(enemy: EnemyState, rng: np.random.Generator) -> None:
    """Choose next move following constrained-Markov rules and reveal intent."""
    if not enemy.alive:
        return
    kind = enemy.kind
    t = enemy.turn_count

    if kind == ENEMY_CULTIST:
        move = MOVE_INCANTATION if t == 0 else MOVE_DARK_STRIKE
        set_enemy_move(enemy, move)
        return

    if kind == ENEMY_JAW_WORM:
        if t == 0:
            set_enemy_move(enemy, MOVE_CHOMP)
            return
        candidates: list[int] = []
        weights: list[float] = []
        if enemy.last_move != MOVE_BELLOW_JW:
            candidates.append(MOVE_BELLOW_JW)
            weights.append(0.45)
        if not (enemy.last_move == MOVE_THRASH and enemy.last_move2 == MOVE_THRASH):
            candidates.append(MOVE_THRASH)
            weights.append(0.30)
        if enemy.last_move != MOVE_CHOMP:
            candidates.append(MOVE_CHOMP)
            weights.append(0.25)
        total = sum(weights)
        r = float(rng.random()) * total
        acc = 0.0
        chosen = candidates[-1]
        for m, w in zip(candidates, weights):
            acc += w
            if r < acc:
                chosen = m
                break
        set_enemy_move(enemy, chosen)
        return

    if kind == ENEMY_LOUSE:
        if enemy.last_move == MOVE_GROW:
            set_enemy_move(enemy, MOVE_BITE)
        else:
            chosen = MOVE_BITE if float(rng.random()) < 0.75 else MOVE_GROW
            set_enemy_move(enemy, chosen)
        return

    if kind == ENEMY_GREMLIN_NOB:
        if t == 0:
            set_enemy_move(enemy, MOVE_BELLOW_NOB)
            return
        if enemy.last_move == MOVE_SKULL_BASH:
            set_enemy_move(enemy, MOVE_RUSH)
        else:
            chosen = MOVE_RUSH if float(rng.random()) < 0.67 else MOVE_SKULL_BASH
            set_enemy_move(enemy, chosen)
        return

    if kind == ENEMY_MINI_GUARDIAN:
        if enemy.in_defensive_mode:
            move = MOVE_ROLL_ATTACK if enemy.cycle_step == 0 else MOVE_TWIN_SLAM
        else:
            step = enemy.cycle_step % 3
            if step == 0:
                move = MOVE_CHARGING_UP
            elif step == 1:
                move = MOVE_FIERCE_BASH
            else:
                move = MOVE_WHIRLWIND
        set_enemy_move(enemy, move)
        return

    raise ValueError(f"Unknown enemy kind: {kind}")


def trigger_guardian_mode_shift(enemy: EnemyState) -> None:
    """Immediately interrupt Mini Guardian into Defensive Mode."""
    enemy.in_defensive_mode = True
    enemy.sharp_hide = 4 if enemy.ascension >= 7 else 3
    enemy.block += 16
    enemy.mode_shift_threshold += 10
    enemy.mode_shift_remaining = 0
    enemy.cycle_step = 0
    set_enemy_move(enemy, MOVE_ROLL_ATTACK)


def build_encounter(
    encounter_id: int,
    rng: np.random.Generator,
    ascension: int = 0,
) -> list[EnemyState]:
    """Instantiate enemies for an encounter at given Ascension (0..10) and roll Turn 1 intents."""
    if encounter_id == ENC_CULTIST:
        hp = 55 if ascension >= 1 else 48
        enemies = [EnemyState(kind=ENEMY_CULTIST, hp=hp, max_hp=hp, ascension=ascension)]
    elif encounter_id == ENC_JAW_WORM:
        hp = 48 if ascension >= 1 else 42
        enemies = [EnemyState(kind=ENEMY_JAW_WORM, hp=hp, max_hp=hp, ascension=ascension)]
    elif encounter_id == ENC_TWO_LOUSES:
        hp = 18 if ascension >= 1 else 15
        enemies = [
            EnemyState(kind=ENEMY_LOUSE, hp=hp, max_hp=hp, ascension=ascension),
            EnemyState(kind=ENEMY_LOUSE, hp=hp, max_hp=hp, ascension=ascension),
        ]
    elif encounter_id == ENC_GREMLIN_NOB:
        hp = 92 if ascension >= 3 else 76
        enemies = [EnemyState(kind=ENEMY_GREMLIN_NOB, hp=hp, max_hp=hp, ascension=ascension)]
    elif encounter_id == ENC_MINI_GUARDIAN:
        hp = 175 if ascension >= 7 else 140
        thresh = 35 if ascension >= 7 else 30
        enemies = [
            EnemyState(
                kind=ENEMY_MINI_GUARDIAN,
                hp=hp,
                max_hp=hp,
                mode_shift_threshold=thresh,
                mode_shift_remaining=thresh,
                cycle_step=0,
                ascension=ascension,
            )
        ]
    else:
        raise ValueError(f"Unknown encounter_id: {encounter_id}")

    for e in enemies:
        roll_next_intent(e, rng)
    return enemies
