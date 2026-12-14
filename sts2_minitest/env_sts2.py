"""Slay the Spire 2 (Act 1a: Overgrowth) Real-Data MiniTest Environment.

Authentic STS2 Ironclad stats & Act 1a Overgrowth encounters:
- Ironclad: 80 Max HP, Burning Blood (+6 HP on win), 5x Strike, 4x Defend, 1x Bash
- Real STS2 cards including Breakthrough, Molten Fist, Tremble, Sword Boomerang, Anger + Wound status
- Real STS2 enemies:
  0: Fuzzy Wurm Crawler (Normal, 52 HP)
  1: Lone Nibbit (Normal, 44 HP; Slice + Hiss)
  2: Pair of Nibbits (Normal, 2x 42 HP)
  3: Bygone Effigy (Elite, 127 HP [132 A9]; 2-turn sleep + Slow +10%/card + heavy strikes)
  4: Vantom (Boss, 173 HP [183 A9]; Slippery 8 [9 A9], exact 4-move cycle:
     Ink Blot 7 [8] -> Inky Lance 6x2 [7x2] -> Dismember 26 [30] + 3 Wounds -> Prepare +2 [+3] Str)
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from env.contracts import (
    BASE_DRAW,
    BASE_ENERGY,
    END_TURN_ACTION,
    MAX_ENEMIES,
    MAX_HAND_SIZE,
    MAX_POTION_SLOTS,
    NUM_COMBAT_ACTIONS,
    ShadowPrice,
    W_HP_MAX,
    W_HP_MIN,
    W_POT_MAX,
    W_RISK_MAX,
)
from env.potions_relics import (
    NUM_POTION_TYPES,
    POOL_RELICS,
    POTION_BLOCK,
    POTION_FIRE,
    POTION_NONE,
    POTION_STRENGTH,
    POTION_TARGETED,
    RELIC_BURNING_BLOOD,
    RELIC_LANTERN,
    RELIC_VAJRA,
)

# Card types
S2_ATTACK = 0
S2_SKILL = 1
S2_POWER = 2
S2_STATUS = 3

# 17 real STS2 Ironclad cards + 1 Status (Wound) = 18 card IDs -> 36 codes (0..35)
S2_STRIKE = 0
S2_DEFEND = 1
S2_BASH = 2
S2_BREAKTHROUGH = 3     # STS2 New: 1E, Lose 1 HP, 9 [13] AoE
S2_MOLTEN_FIST = 4      # STS2 New: 1E, 10 [14] dmg, Double enemy Vulnerable, Exhaust
S2_TREMBLE = 5          # STS2 New: 1E, Apply 3 [4] Vulnerable, Exhaust
S2_SWORD_BOOMERANG = 6  # STS2: 1E, 3 dmg x 3 [4] random enemy hits
S2_ANGER = 7            # STS2: 0E, 6 [8] dmg, add copy to discard pile
S2_POMMEL_STRIKE = 8    # 1E, 9 [10] dmg, draw 1 [2]
S2_TWIN_STRIKE = 9      # 1E, 5x2 [7x2] dmg
S2_SHRUG_IT_OFF = 10    # 1E, 8 [11] blk, draw 1
S2_IRON_WAVE = 11       # 1E, 5 [7] dmg, 5 [7] blk
S2_INFLAME = 12         # 1E, +2 [+3] perm Str, Exhaust
S2_HEAVY_BLADE = 13     # 2E, 14 dmg, Str 3x [5x]
S2_BODY_SLAM = 14       # 1 [0]E, dmg = Block
S2_BATTLE_TRANCE = 15   # 0E, draw 3 [4], no_draw
S2_BLOODLETTING = 16    # 0E, lose 3 HP, +2 [+3] Energy
S2_WOUND = 17           # Unplayable Status (shuffled by Vantom's Dismember)

S2_NUM_CARD_IDS = 18
S2_NUM_CARD_CODES = 36
S2_REWARD_CARD_IDS = tuple(range(3, 17))
S2_HAND_PAD_ID = S2_NUM_CARD_CODES  # 36

S2_IRONCLAD_MAX_HP = 80

# Encounters (Overgrowth Act 1a)
S2_ENC_WURM = 0
S2_ENC_NIBBIT = 1
S2_ENC_NIBBIT_PAIR = 2
S2_ENC_BYGONE_EFFIGY = 3
S2_ENC_VANTOM = 4
S2_NUM_ENCOUNTERS = 5
S2_ENCOUNTER_NAMES = (
    "Fuzzy Wurm Crawler",
    "Lone Nibbit",
    "Pair of Nibbits",
    "Bygone Effigy",
    "Vantom",
)

# Move IDs
M_WURM_GOOP = 0
M_WURM_INHALE = 1
M_NIBBIT_SLICE = 2
M_NIBBIT_HISS = 3
M_EFFIGY_SLEEP = 4
M_EFFIGY_SLAM = 5
M_VANTOM_INK_BLOT = 6
M_VANTOM_INKY_LANCE = 7
M_VANTOM_DISMEMBER = 8
M_VANTOM_PREPARE = 9

# Intent types (6)
I_ATK = 0
I_DEF = 1
I_BUFF = 2
I_ATK_DEF = 3
I_ATK_DEBUFF = 4
I_SLEEP = 5
S2_NUM_INTENT_TYPES = 6


def s2_encode(cid: int, upg: bool = False) -> int:
    return (cid << 1) | (1 if upg else 0)


def s2_cid(code: int) -> int:
    return code >> 1


def s2_is_upg(code: int) -> bool:
    return bool(code & 1)


def s2_upgrade(code: int) -> int:
    return code | 1


@dataclass(slots=True, frozen=True)
class S2CardSpec:
    code: int
    card_id: int
    upgraded: bool
    name: str
    card_type: int
    cost: int
    targeted: bool
    exhausts: bool
    playable: bool = True
    base_damage: int = 0
    hits: int = 1
    str_mult: int = 1
    base_block: int = 0
    draw: int = 0
    vuln: int = 0
    double_vuln: bool = False
    random_target: bool = False
    add_copy_discard: bool = False
    perm_str: int = 0
    energy_gain: int = 0
    hp_loss: int = 0
    aoe: bool = False
    is_body_slam: bool = False
    sets_no_draw: bool = False


def _build_s2_cards() -> tuple[S2CardSpec, ...]:
    defs = [
        (S2_STRIKE, "Strike", S2_ATTACK, (1, 1), True, False, True, {"base_damage": 6}, {"base_damage": 9}),
        (S2_DEFEND, "Defend", S2_SKILL, (1, 1), False, False, True, {"base_block": 5}, {"base_block": 8}),
        (S2_BASH, "Bash", S2_ATTACK, (2, 2), True, False, True, {"base_damage": 8, "vuln": 2}, {"base_damage": 10, "vuln": 3}),
        (S2_BREAKTHROUGH, "Breakthrough", S2_ATTACK, (1, 1), False, False, True,
         {"base_damage": 9, "aoe": True, "hp_loss": 1}, {"base_damage": 13, "aoe": True, "hp_loss": 1}),
        (S2_MOLTEN_FIST, "Molten Fist", S2_ATTACK, (1, 1), True, True, True,
         {"base_damage": 10, "double_vuln": True}, {"base_damage": 14, "double_vuln": True}),
        (S2_TREMBLE, "Tremble", S2_SKILL, (1, 1), True, True, True, {"vuln": 3}, {"vuln": 4}),
        (S2_SWORD_BOOMERANG, "Sword Boomerang", S2_ATTACK, (1, 1), False, False, True,
         {"base_damage": 3, "hits": 3, "random_target": True}, {"base_damage": 3, "hits": 4, "random_target": True}),
        (S2_ANGER, "Anger", S2_ATTACK, (0, 0), True, False, True,
         {"base_damage": 6, "add_copy_discard": True}, {"base_damage": 8, "add_copy_discard": True}),
        (S2_POMMEL_STRIKE, "Pommel Strike", S2_ATTACK, (1, 1), True, False, True,
         {"base_damage": 9, "draw": 1}, {"base_damage": 10, "draw": 2}),
        (S2_TWIN_STRIKE, "Twin Strike", S2_ATTACK, (1, 1), True, False, True,
         {"base_damage": 5, "hits": 2}, {"base_damage": 7, "hits": 2}),
        (S2_SHRUG_IT_OFF, "Shrug It Off", S2_SKILL, (1, 1), False, False, True,
         {"base_block": 8, "draw": 1}, {"base_block": 11, "draw": 1}),
        (S2_IRON_WAVE, "Iron Wave", S2_ATTACK, (1, 1), True, False, True,
         {"base_damage": 5, "base_block": 5}, {"base_damage": 7, "base_block": 7}),
        (S2_INFLAME, "Inflame", S2_POWER, (1, 1), False, True, True, {"perm_str": 2}, {"perm_str": 3}),
        (S2_HEAVY_BLADE, "Heavy Blade", S2_ATTACK, (2, 2), True, False, True,
         {"base_damage": 14, "str_mult": 3}, {"base_damage": 14, "str_mult": 5}),
        (S2_BODY_SLAM, "Body Slam", S2_ATTACK, (1, 0), True, False, True,
         {"is_body_slam": True}, {"is_body_slam": True}),
        (S2_BATTLE_TRANCE, "Battle Trance", S2_SKILL, (0, 0), False, False, True,
         {"draw": 3, "sets_no_draw": True}, {"draw": 4, "sets_no_draw": True}),
        (S2_BLOODLETTING, "Bloodletting", S2_SKILL, (0, 0), False, False, True,
         {"hp_loss": 3, "energy_gain": 2}, {"hp_loss": 3, "energy_gain": 3}),
        (S2_WOUND, "Wound", S2_STATUS, (99, 99), False, False, False, {}, {}),
    ]
    tbl: list[S2CardSpec] = [None] * S2_NUM_CARD_CODES  # type: ignore
    for cid, name, ctype, costs, targeted, exhausts, playable, kw0, kw1 in defs:
        c0 = s2_encode(cid, False)
        c1 = s2_encode(cid, True)
        tbl[c0] = S2CardSpec(c0, cid, False, name, ctype, costs[0], targeted, exhausts, playable, **kw0)
        tbl[c1] = S2CardSpec(c1, cid, True, f"{name}+", ctype, costs[1], targeted, exhausts, playable, **kw1)
    return tuple(tbl)


S2_CARD_TABLE: tuple[S2CardSpec, ...] = _build_s2_cards()


def s2_starter_deck() -> list[int]:
    return [s2_encode(S2_STRIKE)] * 5 + [s2_encode(S2_DEFEND)] * 4 + [s2_encode(S2_BASH)]


@dataclass(slots=True)
class S2Enemy:
    kind: int
    hp: int
    max_hp: int
    block: int = 0
    strength: int = 0
    vulnerable: int = 0
    slippery: int = 0          # Vantom: next N damage hits reduced to 1 HP!
    has_slow: bool = False     # Bygone Effigy: +10% incoming attack dmg per card played this turn
    slow_stacks: int = 0
    move: int = 0
    cycle_step: int = 0
    intent_type: int = I_ATK
    intent_damage: int = 0
    intent_hits: int = 0
    intent_block: int = 0
    ascension: int = 0

    def clone(self) -> S2Enemy:
        return S2Enemy(
            kind=self.kind, hp=self.hp, max_hp=self.max_hp, block=self.block,
            strength=self.strength, vulnerable=self.vulnerable,
            slippery=self.slippery, has_slow=self.has_slow, slow_stacks=self.slow_stacks,
            move=self.move, cycle_step=self.cycle_step, intent_type=self.intent_type,
            intent_damage=self.intent_damage, intent_hits=self.intent_hits,
            intent_block=self.intent_block, ascension=self.ascension,
        )

    @property
    def alive(self) -> bool:
        return self.hp > 0


def _set_s2_intent(e: S2Enemy, move: int) -> None:
    e.move = move
    e.intent_damage = 0
    e.intent_hits = 0
    e.intent_block = 0
    high = e.ascension >= 9
    if move == M_WURM_GOOP:
        e.intent_type = I_ATK
        e.intent_damage = 8 if high else 6
        e.intent_hits = 1
    elif move == M_WURM_INHALE:
        e.intent_type = I_BUFF
        e.intent_block = 5
    elif move == M_NIBBIT_SLICE:
        e.intent_type = I_ATK_DEF
        e.intent_damage = 7 if high else 6
        e.intent_hits = 1
        e.intent_block = 6 if high else 5
    elif move == M_NIBBIT_HISS:
        e.intent_type = I_BUFF
    elif move == M_EFFIGY_SLEEP:
        e.intent_type = I_SLEEP
    elif move == M_EFFIGY_SLAM:
        e.intent_type = I_ATK
        e.intent_damage = 18 if high else 15
        e.intent_hits = 1
    elif move == M_VANTOM_INK_BLOT:
        e.intent_type = I_ATK
        e.intent_damage = 8 if high else 7
        e.intent_hits = 1
    elif move == M_VANTOM_INKY_LANCE:
        e.intent_type = I_ATK
        e.intent_damage = 7 if high else 6
        e.intent_hits = 2
    elif move == M_VANTOM_DISMEMBER:
        e.intent_type = I_ATK_DEBUFF
        e.intent_damage = 30 if high else 26
        e.intent_hits = 1
    elif move == M_VANTOM_PREPARE:
        e.intent_type = I_BUFF


def _roll_s2_intent(e: S2Enemy, rng: np.random.Generator) -> None:
    if not e.alive:
        return
    k = e.kind
    if k == S2_ENC_WURM:
        # Cycle: Acid Goop -> Acid Goop -> Inhale (+2 Str, 5 blk)
        m = M_WURM_INHALE if (e.cycle_step % 3 == 2) else M_WURM_GOOP
        _set_s2_intent(e, m)
    elif k in (S2_ENC_NIBBIT, S2_ENC_NIBBIT_PAIR):
        # Fast T1 Slice, then alternates / weighted Slice (65%) & Hiss (35%, no 2x Hiss)
        if e.cycle_step == 0:
            _set_s2_intent(e, M_NIBBIT_SLICE)
        elif e.move == M_NIBBIT_HISS:
            _set_s2_intent(e, M_NIBBIT_SLICE)
        else:
            _set_s2_intent(e, M_NIBBIT_SLICE if float(rng.random()) < 0.65 else M_NIBBIT_HISS)
    elif k == S2_ENC_BYGONE_EFFIGY:
        # Asleep for first 2 turns (grace window), then wakes up with heavy 15 [18] + Str strikes!
        _set_s2_intent(e, M_EFFIGY_SLEEP if e.cycle_step < 2 else M_EFFIGY_SLAM)
    elif k == S2_ENC_VANTOM:
        # Exact verified STS2 4-move repeating pattern: Ink Blot -> Inky Lance -> Dismember (+3 Wounds) -> Prepare (+2/3 Str)
        seq = (M_VANTOM_INK_BLOT, M_VANTOM_INKY_LANCE, M_VANTOM_DISMEMBER, M_VANTOM_PREPARE)
        _set_s2_intent(e, seq[e.cycle_step % 4])


def build_s2_encounter(enc_id: int, rng: np.random.Generator, ascension: int = 0) -> list[S2Enemy]:
    high = ascension >= 9
    if enc_id == S2_ENC_WURM:
        hp = 56 if high else 52
        enemies = [S2Enemy(kind=S2_ENC_WURM, hp=hp, max_hp=hp, ascension=ascension)]
    elif enc_id == S2_ENC_NIBBIT:
        hp = 48 if high else 44
        enemies = [S2Enemy(kind=S2_ENC_NIBBIT, hp=hp, max_hp=hp, ascension=ascension)]
    elif enc_id == S2_ENC_NIBBIT_PAIR:
        hp = 45 if high else 42
        enemies = [
            S2Enemy(kind=S2_ENC_NIBBIT_PAIR, hp=hp, max_hp=hp, ascension=ascension),
            S2Enemy(kind=S2_ENC_NIBBIT_PAIR, hp=hp, max_hp=hp, ascension=ascension),
        ]
    elif enc_id == S2_ENC_BYGONE_EFFIGY:
        hp = 132 if high else 127
        enemies = [S2Enemy(kind=S2_ENC_BYGONE_EFFIGY, hp=hp, max_hp=hp, has_slow=True, ascension=ascension)]
    elif enc_id == S2_ENC_VANTOM:
        hp = 183 if high else 173
        slip = 9 if high else 8
        enemies = [S2Enemy(kind=S2_ENC_VANTOM, hp=hp, max_hp=hp, slippery=slip, ascension=ascension)]
    else:
        raise ValueError(f"Unknown STS2 encounter {enc_id}")
    for e in enemies:
        _roll_s2_intent(e, rng)
    return enemies


@dataclass(slots=True)
class S2CombatState:
    encounter_id: int
    turn: int
    player_hp: int
    player_max_hp: int
    hp_start: int
    energy: int
    block: int
    strength: int
    vulnerable: int
    no_draw: bool
    hand: list[int]
    draw_pile: list[int]
    discard_pile: list[int]
    exhaust_pile: list[int]
    potions: list[int]
    relic_mask: int
    enemies: list[S2Enemy]
    potions_used: int
    done: bool
    won: bool
    ascension: int = 0

    def clone(self) -> S2CombatState:
        return S2CombatState(
            encounter_id=self.encounter_id, turn=self.turn,
            player_hp=self.player_hp, player_max_hp=self.player_max_hp, hp_start=self.hp_start,
            energy=self.energy, block=self.block, strength=self.strength,
            vulnerable=self.vulnerable, no_draw=self.no_draw,
            hand=self.hand.copy(), draw_pile=self.draw_pile.copy(),
            discard_pile=self.discard_pile.copy(), exhaust_pile=self.exhaust_pile.copy(),
            potions=self.potions.copy(), relic_mask=self.relic_mask,
            enemies=[e.clone() for e in self.enemies],
            potions_used=self.potions_used, done=self.done, won=self.won,
            ascension=self.ascension,
        )

    @property
    def has_burning_blood(self) -> bool:
        return bool(self.relic_mask & (1 << RELIC_BURNING_BLOOD))

    def effective_hp_loss(self) -> int:
        if not self.won:
            return self.hp_start
        heal = 6 if self.has_burning_blood else 0
        return max(0, min(self.player_max_hp, self.hp_start + heal) - self.player_hp)


def _shuffle(pile: list[int], rng: np.random.Generator) -> None:
    for i in range(len(pile) - 1, 0, -1):
        j = int(rng.integers(0, i + 1))
        pile[i], pile[j] = pile[j], pile[i]


def _s2_draw(state: S2CombatState, count: int, rng: np.random.Generator) -> None:
    if state.no_draw or count <= 0:
        return
    for _ in range(count):
        if len(state.hand) >= MAX_HAND_SIZE:
            break
        if not state.draw_pile:
            if not state.discard_pile:
                break
            state.draw_pile.extend(state.discard_pile)
            state.discard_pile.clear()
            _shuffle(state.draw_pile, rng)
        state.hand.append(state.draw_pile.pop())


def create_s2_combat(
    encounter_id: int,
    deck: list[int] | None = None,
    hp: int = S2_IRONCLAD_MAX_HP,
    max_hp: int = S2_IRONCLAD_MAX_HP,
    potions: list[int] | None = None,
    relic_mask: int = 1 << RELIC_BURNING_BLOOD,
    rng: np.random.Generator | None = None,
    ascension: int = 0,
) -> S2CombatState:
    if rng is None:
        raise ValueError("Explicit rng required")
    draw_pile = list(deck) if deck is not None else s2_starter_deck()
    _shuffle(draw_pile, rng)
    pots = [POTION_NONE] * MAX_POTION_SLOTS
    if potions:
        for i in range(min(MAX_POTION_SLOTS, len(potions))):
            pots[i] = int(potions[i])
    start_str = 1 if (relic_mask & (1 << RELIC_VAJRA)) else 0
    start_e = BASE_ENERGY + (1 if (relic_mask & (1 << RELIC_LANTERN)) else 0)
    enemies = build_s2_encounter(encounter_id, rng, ascension=ascension)
    s = S2CombatState(
        encounter_id=encounter_id, turn=1,
        player_hp=hp, player_max_hp=max_hp, hp_start=hp,
        energy=start_e, block=0, strength=start_str, vulnerable=0, no_draw=False,
        hand=[], draw_pile=draw_pile, discard_pile=[], exhaust_pile=[],
        potions=pots, relic_mask=relic_mask, enemies=enemies,
        potions_used=0, done=False, won=False, ascension=ascension,
    )
    _s2_draw(s, BASE_DRAW, rng)
    return s


def s2_action_mask(state: S2CombatState, out: np.ndarray | None = None) -> np.ndarray:
    mask = np.zeros(NUM_COMBAT_ACTIONS, dtype=np.bool_) if out is None else out
    if out is not None:
        mask.fill(False)
    if state.done:
        return mask
    n_e = len(state.enemies)
    a0 = n_e > 0 and state.enemies[0].alive
    a1 = n_e > 1 and state.enemies[1].alive
    a2 = n_e > 2 and state.enemies[2].alive
    for i, code in enumerate(state.hand):
        spec = S2_CARD_TABLE[code]
        if not spec.playable or state.energy < spec.cost:
            continue
        base = i * 3
        if spec.targeted:
            if a0: mask[base] = True
            if a1: mask[base + 1] = True
            if a2: mask[base + 2] = True
        else:
            mask[base] = True
    for p in range(MAX_POTION_SLOTS):
        pot = state.potions[p]
        if pot != POTION_NONE:
            base = 30 + p * 3
            if POTION_TARGETED[pot]:
                if a0: mask[base] = True
                if a1: mask[base + 1] = True
                if a2: mask[base + 2] = True
            else:
                mask[base] = True
    mask[END_TURN_ACTION] = True
    return mask


def _s2_attack_damage(base: int, strength: int, e: S2Enemy, str_mult: int = 1) -> int:
    raw = base + strength * str_mult
    if raw <= 0:
        return 0
    mult = 1.0
    if e.vulnerable > 0:
        mult *= 1.5
    if e.has_slow and e.slow_stacks > 0:
        mult *= 1.0 + 0.1 * e.slow_stacks
    return int(math.floor(raw * mult + 1e-9))


def _s2_hit_enemy(e: S2Enemy, dmg: int) -> None:
    if not e.alive or dmg <= 0:
        return
    # Vantom Slippery: reduces damage of the hit to 1 HP and strips 1 Slippery stack!
    if e.slippery > 0:
        e.slippery -= 1
        dmg = 1
    if e.block > 0:
        blk = min(e.block, dmg)
        e.block -= blk
        dmg -= blk
    if dmg > 0:
        e.hp = max(0, e.hp - dmg)


def _s2_hit_player(state: S2CombatState, dmg: int, bypass_block: bool = False) -> None:
    if state.done or dmg <= 0:
        return
    if not bypass_block and state.block > 0:
        blk = min(state.block, dmg)
        state.block -= blk
        dmg -= blk
    if dmg > 0:
        state.player_hp = max(0, state.player_hp - dmg)
        if state.player_hp <= 0:
            state.done = True
            state.won = False


def _s2_check_win(state: S2CombatState) -> bool:
    if state.done:
        return state.won
    if any(e.alive for e in state.enemies):
        return False
    state.done = True
    state.won = True
    if state.has_burning_blood:
        state.player_hp = min(state.player_max_hp, state.player_hp + 6)
    return True


def step_s2_combat(state: S2CombatState, action: int, rng: np.random.Generator) -> None:
    if state.done:
        raise ValueError("Cannot step finished S2CombatState")

    if action == END_TURN_ACTION:
        state.no_draw = False
        if state.hand:
            state.discard_pile.extend(state.hand)
            state.hand.clear()

        for e in state.enemies:
            if not e.alive:
                continue
            e.block = 0
            e.slow_stacks = 0  # Slow resets every turn
            m = e.move
            high = e.ascension >= 9
            if m == M_WURM_GOOP:
                _s2_hit_player(state, max(0, e.intent_damage + e.strength))
            elif m == M_WURM_INHALE:
                e.strength += 2
                e.block += 5
            elif m == M_NIBBIT_SLICE:
                _s2_hit_player(state, max(0, e.intent_damage + e.strength))
                e.block += e.intent_block
            elif m == M_NIBBIT_HISS:
                e.strength += 3 if high else 2
            elif m == M_EFFIGY_SLEEP:
                pass
            elif m == M_EFFIGY_SLAM:
                _s2_hit_player(state, max(0, e.intent_damage + e.strength))
                e.strength += 2  # escalating wake-up threat
            elif m == M_VANTOM_INK_BLOT:
                _s2_hit_player(state, max(0, e.intent_damage + e.strength))
            elif m == M_VANTOM_INKY_LANCE:
                for _ in range(2):
                    if state.done:
                        break
                    _s2_hit_player(state, max(0, e.intent_damage + e.strength))
            elif m == M_VANTOM_DISMEMBER:
                _s2_hit_player(state, max(0, e.intent_damage + e.strength))
                if not state.done:
                    # Shuffles 3 Wounds into discard pile (exact STS2 Vantom Dismember!)
                    wound = s2_encode(S2_WOUND, False)
                    state.discard_pile.extend([wound, wound, wound])
            elif m == M_VANTOM_PREPARE:
                e.strength += 3 if high else 2

            if state.done:
                return
            e.cycle_step += 1

        for e in state.enemies:
            if e.alive and e.vulnerable > 0:
                e.vulnerable -= 1

        state.turn += 1
        if state.turn > 80:
            state.done = True
            state.won = False
            return

        state.block = 0
        state.energy = BASE_ENERGY
        for e in state.enemies:
            if e.alive:
                _roll_s2_intent(e, rng)
        _s2_draw(state, BASE_DRAW, rng)
        return

    if 0 <= action < 30:
        hi = action // 3
        ti = action % 3
        code = state.hand[hi]
        spec = S2_CARD_TABLE[code]
        if not spec.playable or state.energy < spec.cost:
            raise ValueError(f"Illegal card play {spec.name}")
        state.energy -= spec.cost
        state.hand.pop(hi)

        if spec.hp_loss > 0:
            _s2_hit_player(state, spec.hp_loss, bypass_block=True)
            if state.done:
                return
        if spec.energy_gain > 0:
            state.energy += spec.energy_gain
        if spec.base_block > 0:
            state.block += spec.base_block
        if spec.perm_str > 0:
            state.strength += spec.perm_str

        if spec.is_body_slam:
            e = state.enemies[ti]
            _s2_hit_enemy(e, _s2_attack_damage(state.block, state.strength, e, 1))
        elif spec.aoe and spec.base_damage > 0:
            for e in state.enemies:
                if e.alive:
                    _s2_hit_enemy(e, _s2_attack_damage(spec.base_damage, state.strength, e, 1))
        elif spec.random_target and spec.base_damage > 0:
            for _ in range(spec.hits):
                living = [e for e in state.enemies if e.alive]
                if not living:
                    break
                e = living[0] if len(living) == 1 else living[int(rng.integers(0, len(living)))]
                _s2_hit_enemy(e, _s2_attack_damage(spec.base_damage, state.strength, e, spec.str_mult))
        elif spec.base_damage > 0:
            e = state.enemies[ti]
            for _ in range(spec.hits):
                if not e.alive:
                    break
                _s2_hit_enemy(e, _s2_attack_damage(spec.base_damage, state.strength, e, spec.str_mult))
            if e.alive:
                if spec.double_vuln and e.vulnerable > 0:
                    e.vulnerable *= 2
                if spec.vuln > 0:
                    e.vulnerable += spec.vuln
        elif spec.vuln > 0:
            e = state.enemies[ti]
            if e.alive:
                e.vulnerable += spec.vuln

        # Bygone Effigy Slow: increments by +1 AFTER each played card resolves
        for e in state.enemies:
            if e.alive and e.has_slow:
                e.slow_stacks += 1

        if spec.add_copy_discard:
            state.discard_pile.append(code)
        if spec.exhausts:
            state.exhaust_pile.append(code)
        else:
            state.discard_pile.append(code)

        if _s2_check_win(state):
            return
        if spec.draw > 0:
            _s2_draw(state, spec.draw, rng)
        if spec.sets_no_draw:
            state.no_draw = True
        return

    if 30 <= action < 36:
        ps = (action - 30) // 3
        ti = (action - 30) % 3
        pot = state.potions[ps]
        if pot == POTION_NONE:
            raise ValueError("Empty potion slot")
        state.potions[ps] = POTION_NONE
        state.potions_used += 1
        if pot == POTION_FIRE:
            _s2_hit_enemy(state.enemies[ti], 20)
            _s2_check_win(state)
        elif pot == POTION_BLOCK:
            state.block += 12
        elif pot == POTION_STRENGTH:
            state.strength += 2
        return

    raise ValueError(f"Action out of range {action}")


# --- Compact 10-Floor Overgrowth Run Environment ---
S2_PHASE_COMBAT = 0
S2_PHASE_REWARD = 1
S2_PHASE_MAP = 2
S2_PHASE_CAMP = 3
S2_PHASE_SHOP = 4
S2_PHASE_DONE = 5


@dataclass(slots=True)
class S2RunState:
    floor: int
    phase: int
    branch1: int
    branch2: int
    hp: int
    max_hp: int
    gold: int
    deck: list[int]
    potions: list[int]
    relic_mask: int
    potion_pity: float
    combat: S2CombatState | None
    reward_cards: list[int]
    shop_cards: list[int]
    shop_potion: int
    shop_removed: bool
    done: bool
    won: bool
    ascension: int = 0

    def node_type(self, floor: int) -> int:
        # 0=Normal, 1=Elite(Bygone Effigy), 2=Shop, 3=Campfire, 4=Boss(Vantom)
        if floor in (1, 2, 3, 7): return 0
        if floor == 4: return 0 if self.branch1 == 0 else 2
        if floor == 5: return 1 if self.branch1 == 0 else 0
        if floor == 6: return 3
        if floor == 8: return 1 if self.branch2 == 0 else 2
        if floor == 9: return 3
        return 4


class S2RunEnv:
    """10-Floor STS2 Act 1a (Overgrowth) Ironclad run environment."""

    def __init__(self, rng: np.random.Generator, ascension: int = 0) -> None:
        self.rng = rng
        self.ascension = ascension
        self.state: S2RunState | None = None

    def _enter(self, s: S2RunState, floor: int) -> None:
        s.floor = floor
        nt = s.node_type(floor)
        s.combat = None
        s.reward_cards = []
        s.shop_cards = []
        s.shop_potion = POTION_NONE
        s.shop_removed = False
        if nt == 0:
            enc = int(self.rng.choice((S2_ENC_WURM, S2_ENC_NIBBIT))) if floor == 1 else int(
                self.rng.choice((S2_ENC_WURM, S2_ENC_NIBBIT, S2_ENC_NIBBIT_PAIR))
            )
            s.combat = create_s2_combat(enc, s.deck, s.hp, s.max_hp, s.potions, s.relic_mask, self.rng, s.ascension)
            s.phase = S2_PHASE_COMBAT
        elif nt == 1:
            s.combat = create_s2_combat(S2_ENC_BYGONE_EFFIGY, s.deck, s.hp, s.max_hp, s.potions, s.relic_mask, self.rng, s.ascension)
            s.phase = S2_PHASE_COMBAT
        elif nt == 4:
            s.combat = create_s2_combat(S2_ENC_VANTOM, s.deck, s.hp, s.max_hp, s.potions, s.relic_mask, self.rng, s.ascension)
            s.phase = S2_PHASE_COMBAT
        elif nt == 3:
            s.phase = S2_PHASE_CAMP
        else:
            idxs = self.rng.choice(len(S2_REWARD_CARD_IDS), size=3, replace=False)
            s.shop_cards = [s2_encode(S2_REWARD_CARD_IDS[int(i)], False) for i in idxs]
            s.shop_potion = int(self.rng.integers(0, NUM_POTION_TYPES))
            s.phase = S2_PHASE_SHOP

    def _advance(self, s: S2RunState) -> None:
        if s.floor == 10:
            s.done = True
            s.won = True
            s.phase = S2_PHASE_DONE
            return
        if (s.floor == 3 and s.branch1 == -1) or (s.floor == 7 and s.branch2 == -1):
            s.phase = S2_PHASE_MAP
            return
        self._enter(s, s.floor + 1)

    def reset(self) -> S2RunState:
        start_hp = 72 if self.ascension >= 9 else S2_IRONCLAD_MAX_HP
        s = S2RunState(
            floor=1, phase=S2_PHASE_COMBAT, branch1=-1, branch2=-1,
            hp=start_hp, max_hp=S2_IRONCLAD_MAX_HP, gold=0,
            deck=s2_starter_deck(), potions=[POTION_NONE, POTION_NONE],
            relic_mask=1 << RELIC_BURNING_BLOOD, potion_pity=0.40,
            combat=None, reward_cards=[], shop_cards=[], shop_potion=POTION_NONE,
            shop_removed=False, done=False, won=False, ascension=self.ascension,
        )
        self._enter(s, 1)
        self.state = s
        return s

    def action_mask(self, out: np.ndarray | None = None) -> np.ndarray:
        assert self.state is not None
        s = self.state
        if s.phase == S2_PHASE_COMBAT:
            assert s.combat is not None
            return s2_action_mask(s.combat, out)
        mask = np.zeros(NUM_COMBAT_ACTIONS, dtype=np.bool_) if out is None else out
        if out is not None:
            mask.fill(False)
        if s.done:
            return mask
        if s.phase == S2_PHASE_REWARD:
            for i in range(len(s.reward_cards)): mask[i] = True
            mask[3] = True
        elif s.phase == S2_PHASE_MAP:
            mask[0] = True
            mask[1] = True
        elif s.phase == S2_PHASE_CAMP:
            mask[0] = True
            for c in s.deck:
                if not s2_is_upg(c) and s2_cid(c) != S2_WOUND:
                    mask[1 + s2_cid(c)] = True
        elif s.phase == S2_PHASE_SHOP:
            cc = 60 if s.ascension >= 9 else 50
            rc = 90 if s.ascension >= 9 else 75
            if s.gold >= cc:
                for i, c in enumerate(s.shop_cards):
                    if c != -1: mask[i] = True
            if s.gold >= cc and s.shop_potion != POTION_NONE and POTION_NONE in s.potions:
                mask[3] = True
            mask[4] = True
            if not s.shop_removed and s.gold >= rc and len(s.deck) > 1:
                for c in s.deck:
                    if 5 + c < NUM_COMBAT_ACTIONS:
                        mask[5 + c] = True
        return mask

    def step(self, action: int) -> tuple[S2RunState, float, bool, dict]:
        assert self.state is not None
        s = self.state
        info: dict = {"combat_finished": False, "combat_won": False}
        if s.phase == S2_PHASE_COMBAT:
            assert s.combat is not None
            step_s2_combat(s.combat, action, self.rng)
            if s.combat.done:
                info["combat_finished"] = True
                info["combat_won"] = s.combat.won
                info["effective_hp_loss"] = s.combat.effective_hp_loss()
                s.hp = s.combat.player_hp
                s.potions = s.combat.potions.copy()
                if not s.combat.won:
                    s.done = True
                    s.won = False
                    s.phase = S2_PHASE_DONE
                    return s, -1.0, True, info
                nt = s.node_type(s.floor)
                if nt == 4:
                    s.combat = None
                    s.done = True
                    s.won = True
                    s.phase = S2_PHASE_DONE
                    return s, 1.0, True, info
                s.gold += 35 if nt == 1 else 15
                if nt == 1:
                    unowned = [r for r in POOL_RELICS if not (s.relic_mask & (1 << r))]
                    if unowned:
                        s.relic_mask |= 1 << unowned[int(self.rng.integers(0, len(unowned)))]
                eff_p = min(1.0, s.potion_pity + (0.125 if nt == 1 else 0.0))
                if float(self.rng.random()) < eff_p:
                    pid = int(self.rng.integers(0, NUM_POTION_TYPES))
                    for i in range(MAX_POTION_SLOTS):
                        if s.potions[i] == POTION_NONE:
                            s.potions[i] = pid
                            break
                    s.potion_pity = max(0.0, s.potion_pity - 0.10)
                else:
                    s.potion_pity = min(1.0, s.potion_pity + 0.10)
                idxs = self.rng.choice(len(S2_REWARD_CARD_IDS), size=3, replace=False)
                s.reward_cards = [s2_encode(S2_REWARD_CARD_IDS[int(i)], False) for i in idxs]
                s.combat = None
                s.phase = S2_PHASE_REWARD
            return s, 0.0, False, info

        if s.phase == S2_PHASE_REWARD:
            if 0 <= action < len(s.reward_cards):
                s.deck.append(s.reward_cards[action])
            s.reward_cards = []
            self._advance(s)
        elif s.phase == S2_PHASE_MAP:
            if s.floor == 3: s.branch1 = action
            else: s.branch2 = action
            self._enter(s, s.floor + 1)
        elif s.phase == S2_PHASE_CAMP:
            if action == 0:
                s.hp = min(s.max_hp, s.hp + int(s.max_hp * 0.30))
            else:
                code = s2_encode(action - 1, False)
                s.deck[s.deck.index(code)] = s2_upgrade(code)
            self._advance(s)
        elif s.phase == S2_PHASE_SHOP:
            cc = 60 if s.ascension >= 9 else 50
            rc = 90 if s.ascension >= 9 else 75
            if 0 <= action <= 2:
                s.gold -= cc
                s.deck.append(s.shop_cards[action])
                s.shop_cards[action] = -1
            elif action == 3:
                s.gold -= cc
                for i in range(MAX_POTION_SLOTS):
                    if s.potions[i] == POTION_NONE:
                        s.potions[i] = s.shop_potion
                        break
                s.shop_potion = POTION_NONE
            elif action == 4:
                self._advance(s)
            else:
                s.gold -= rc
                s.deck.remove(action - 5)
                s.shop_removed = True
        return s, 0.0, False, info
