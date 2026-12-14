"""Card definitions and ultra-fast integer encoding (0..31) for Toy Spire.

Encoding:
    card_code = card_id * 2 + (1 if upgraded else 0)
    card_id   = card_code >> 1
    upgraded  = bool(card_code & 1)
"""
from __future__ import annotations

from dataclasses import dataclass

# Card Types
CARD_ATTACK = 0
CARD_SKILL = 1
CARD_POWER = 2

# Card IDs (0..15)
STRIKE = 0
DEFEND = 1
BASH = 2
POMMEL_STRIKE = 3
TWIN_STRIKE = 4
CLEAVE = 5
SHRUG_IT_OFF = 6
IRON_WAVE = 7
FLEX = 8
INFLAME = 9
DOUBLE_TAP = 10
HEAVY_BLADE = 11
BODY_SLAM = 12
BATTLE_TRANCE = 13
SEEING_RED = 14
BLOODLETTING = 15

NUM_CARD_IDS = 16
NUM_CARD_CODES = 32  # 16 cards x (unupgraded, upgraded)
REWARD_CARD_IDS = tuple(range(3, 16))


def encode_card(card_id: int, upgraded: bool = False) -> int:
    return (card_id << 1) | (1 if upgraded else 0)


def card_id_of(code: int) -> int:
    return code >> 1


def is_upgraded(code: int) -> bool:
    return bool(code & 1)


def upgrade_card(code: int) -> int:
    return code | 1


@dataclass(slots=True, frozen=True)
class CardSpec:
    code: int
    card_id: int
    upgraded: bool
    name: str
    card_type: int
    cost: int
    targeted: bool
    exhausts: bool
    base_damage: int = 0
    hits: int = 1
    str_mult: int = 1
    base_block: int = 0
    draw: int = 0
    vuln: int = 0
    temp_str: int = 0
    perm_str: int = 0
    double_tap: int = 0
    energy_gain: int = 0
    hp_loss: int = 0
    aoe: bool = False
    is_body_slam: bool = False
    sets_no_draw: bool = False


def _build_card_table() -> tuple[CardSpec, ...]:
    defs: list[tuple[int, str, int, tuple[int, int], bool, bool, dict, dict]] = [
        # (id, name, type, (cost, cost+), targeted, exhausts, base_kwargs, upg_kwargs)
        (STRIKE, "Strike", CARD_ATTACK, (1, 1), True, False,
         {"base_damage": 6}, {"base_damage": 9}),
        (DEFEND, "Defend", CARD_SKILL, (1, 1), False, False,
         {"base_block": 5}, {"base_block": 8}),
        (BASH, "Bash", CARD_ATTACK, (2, 2), True, False,
         {"base_damage": 8, "vuln": 2}, {"base_damage": 10, "vuln": 3}),
        (POMMEL_STRIKE, "Pommel Strike", CARD_ATTACK, (1, 1), True, False,
         {"base_damage": 9, "draw": 1}, {"base_damage": 10, "draw": 2}),
        (TWIN_STRIKE, "Twin Strike", CARD_ATTACK, (1, 1), True, False,
         {"base_damage": 5, "hits": 2}, {"base_damage": 7, "hits": 2}),
        (CLEAVE, "Cleave", CARD_ATTACK, (1, 1), False, False,
         {"base_damage": 8, "aoe": True}, {"base_damage": 11, "aoe": True}),
        (SHRUG_IT_OFF, "Shrug It Off", CARD_SKILL, (1, 1), False, False,
         {"base_block": 8, "draw": 1}, {"base_block": 11, "draw": 1}),
        (IRON_WAVE, "Iron Wave", CARD_ATTACK, (1, 1), True, False,
         {"base_damage": 5, "base_block": 5}, {"base_damage": 7, "base_block": 7}),
        (FLEX, "Flex", CARD_SKILL, (0, 0), False, False,
         {"temp_str": 3}, {"temp_str": 5}),
        (INFLAME, "Inflame", CARD_POWER, (1, 1), False, True,
         {"perm_str": 2}, {"perm_str": 3}),
        (DOUBLE_TAP, "Double Tap", CARD_SKILL, (1, 1), False, False,
         {"double_tap": 1}, {"double_tap": 2}),
        (HEAVY_BLADE, "Heavy Blade", CARD_ATTACK, (2, 2), True, False,
         {"base_damage": 14, "str_mult": 3}, {"base_damage": 14, "str_mult": 5}),
        (BODY_SLAM, "Body Slam", CARD_ATTACK, (1, 0), True, False,
         {"is_body_slam": True}, {"is_body_slam": True}),
        (BATTLE_TRANCE, "Battle Trance", CARD_SKILL, (0, 0), False, False,
         {"draw": 3, "sets_no_draw": True}, {"draw": 4, "sets_no_draw": True}),
        (SEEING_RED, "Seeing Red", CARD_SKILL, (1, 0), False, True,
         {"energy_gain": 2}, {"energy_gain": 2}),
        (BLOODLETTING, "Bloodletting", CARD_SKILL, (0, 0), False, False,
         {"hp_loss": 3, "energy_gain": 2}, {"hp_loss": 3, "energy_gain": 3}),
    ]
    table: list[CardSpec] = [None] * NUM_CARD_CODES  # type: ignore
    for cid, name, ctype, costs, targeted, exhausts, kw0, kw1 in defs:
        c0 = encode_card(cid, False)
        c1 = encode_card(cid, True)
        table[c0] = CardSpec(
            code=c0, card_id=cid, upgraded=False, name=name,
            card_type=ctype, cost=costs[0], targeted=targeted, exhausts=exhausts, **kw0
        )
        table[c1] = CardSpec(
            code=c1, card_id=cid, upgraded=True, name=f"{name}+",
            card_type=ctype, cost=costs[1], targeted=targeted, exhausts=exhausts, **kw1
        )
    return tuple(table)


CARD_TABLE: tuple[CardSpec, ...] = _build_card_table()


def starter_deck() -> list[int]:
    """5x Strike, 4x Defend, 1x Bash."""
    return (
        [encode_card(STRIKE)] * 5
        + [encode_card(DEFEND)] * 4
        + [encode_card(BASH)]
    )


def deck_to_counts32(deck: list[int]) -> list[int]:
    counts = [0] * NUM_CARD_CODES
    for c in deck:
        counts[c] += 1
    return counts
