"""10-Floor Act Macro RunState & RunEnv for Toy Spire.

Zero imports from torch or agents.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .cards import (
    NUM_CARD_IDS,
    REWARD_CARD_IDS,
    encode_card,
    is_upgraded,
    starter_deck,
    upgrade_card,
)
from .combat import CombatState, create_combat_state, get_action_mask, step_combat
from .contracts import (
    BASE_MAX_HP,
    ENC_CULTIST,
    ENC_GREMLIN_NOB,
    ENC_JAW_WORM,
    ENC_MINI_GUARDIAN,
    ENC_TWO_LOUSES,
    MAX_POTION_SLOTS,
    NUM_COMBAT_ACTIONS,
)
from .potions_relics import (
    NUM_POTION_TYPES,
    POOL_RELICS,
    POTION_NONE,
    RELIC_BURNING_BLOOD,
)

# Run phases
PHASE_COMBAT = 0
PHASE_CARD_REWARD = 1
PHASE_MAP_CHOICE = 2
PHASE_CAMPFIRE = 3
PHASE_SHOP = 4
PHASE_DONE = 5

# Node types
NODE_NORMAL = 0
NODE_ELITE = 1
NODE_SHOP = 2
NODE_CAMPFIRE = 3
NODE_BOSS = 4

# Fixed 10-floor graph (Floor 1..10):
# F1: Normal (Cultist / Jaw Worm)
# F2: Normal (Cultist / Jaw Worm / Two Louses)
# F3: Normal (Cultist / Jaw Worm / Two Louses) -> Branch 1:
#     Path A (0): F4 Normal -> F5 Elite -> F6 Campfire
#     Path B (1): F4 Shop   -> F5 Normal -> F6 Campfire
# F7: Normal -> Branch 2:
#     Path A (0): F8 Elite
#     Path B (1): F8 Shop
# F9: Campfire
# F10: Boss (Mini Guardian)

# Unified macro action space (per-phase legal masks, max size = 36):
# - PHASE_CARD_REWARD: 0, 1, 2 = pick card; 3 = Skip
# - PHASE_MAP_CHOICE:  0 = Path A (Aggressive/Elite), 1 = Path B (Safe/Shop)
# - PHASE_CAMPFIRE:    0 = Rest (heal 30% max HP); 1..16 = Upgrade card_id (a - 1) if unupgraded copy exists
# - PHASE_SHOP:        0, 1, 2 = Buy card i (50g); 3 = Buy potion (50g);
#                      4 = Leave; 5..36 = Remove card_code (a - 5) (75g)
NUM_MACRO_ACTIONS = 37  # Aligns neatly with NUM_COMBAT_ACTIONS = 37!

SHOP_CARD_COST = 50
SHOP_POTION_COST = 50
SHOP_REMOVE_COST = 75
NORMAL_GOLD = 15
ELITE_GOLD = 40
CAMPFIRE_REST_FRAC = 0.30


def shop_costs_for(ascension: int) -> tuple[int, int, int]:
    """Return (card_cost, potion_cost, remove_cost). A9+ applies STS2 Inflation."""
    if ascension >= 9:
        return 65, 65, 95
    return SHOP_CARD_COST, SHOP_POTION_COST, SHOP_REMOVE_COST


def gold_rewards_for(ascension: int) -> tuple[int, int]:
    """Return (normal_gold, elite_gold). A9+ tightens gold economy."""
    if ascension >= 9:
        return 12, 32
    return NORMAL_GOLD, ELITE_GOLD


def campfire_rest_frac_for(ascension: int) -> float:
    return 0.25 if ascension >= 5 else CAMPFIRE_REST_FRAC


def starting_hp_for(ascension: int) -> tuple[int, int]:
    """Return (start_hp, max_hp). A6 starts at 90% HP; A10 lowers Max HP to 64 (start 58)."""
    max_hp = 64 if ascension >= 10 else BASE_MAX_HP
    if ascension >= 6:
        start_hp = int(round(max_hp * 0.90))
    else:
        start_hp = max_hp
    return start_hp, max_hp


@dataclass(slots=True)
class RunState:
    floor: int                # 1..10
    phase: int                # PHASE_*
    branch1_path: int         # -1 undecided, 0=Path A, 1=Path B
    branch2_path: int         # -1 undecided, 0=Path A, 1=Path B
    hp: int
    max_hp: int
    gold: int
    deck: list[int]           # list of card codes 0..31
    potions: list[int]        # length 2
    relic_mask: int
    potion_drop_chance: float # STS2 pity: starts 0.40
    # Active node state
    combat: CombatState | None
    reward_cards: list[int]   # up to 3 card codes
    shop_cards: list[int]     # 3 card codes (-1 if sold)
    shop_potion: int          # potion id (-1 if sold)
    shop_removed: bool        # whether card removal already used in this shop
    # Outcome
    done: bool
    won: bool
    ascension: int = 0

    def clone(self) -> RunState:
        return RunState(
            floor=self.floor,
            phase=self.phase,
            branch1_path=self.branch1_path,
            branch2_path=self.branch2_path,
            hp=self.hp,
            max_hp=self.max_hp,
            gold=self.gold,
            deck=self.deck.copy(),
            potions=self.potions.copy(),
            relic_mask=self.relic_mask,
            potion_drop_chance=self.potion_drop_chance,
            combat=self.combat.clone() if self.combat is not None else None,
            reward_cards=self.reward_cards.copy(),
            shop_cards=self.shop_cards.copy(),
            shop_potion=self.shop_potion,
            shop_removed=self.shop_removed,
            done=self.done,
            won=self.won,
            ascension=self.ascension,
        )

    def node_type_at(self, floor: int) -> int:
        if floor in (1, 2, 3, 7):
            return NODE_NORMAL
        if floor == 4:
            return NODE_NORMAL if self.branch1_path == 0 else NODE_SHOP
        if floor == 5:
            return NODE_ELITE if self.branch1_path == 0 else NODE_NORMAL
        if floor == 6:
            return NODE_CAMPFIRE
        if floor == 8:
            return NODE_ELITE if self.branch2_path == 0 else NODE_SHOP
        if floor == 9:
            return NODE_CAMPFIRE
        if floor == 10:
            return NODE_BOSS
        raise ValueError(f"Invalid floor {floor}")

    def remaining_campfires(self) -> int:
        cnt = 0
        if self.floor < 6:
            cnt += 1
        if self.floor < 9:
            cnt += 1
        return cnt


def _sample_reward_cards(rng: np.random.Generator) -> list[int]:
    """Sample 3 distinct unupgraded cards from IDs 3..15."""
    idxs = rng.choice(len(REWARD_CARD_IDS), size=3, replace=False)
    return [encode_card(REWARD_CARD_IDS[int(i)], False) for i in idxs]


def _roll_normal_encounter(floor: int, rng: np.random.Generator) -> int:
    if floor == 1:
        return ENC_CULTIST if int(rng.integers(0, 2)) == 0 else ENC_JAW_WORM
    pool = (ENC_CULTIST, ENC_JAW_WORM, ENC_TWO_LOUSES)
    return pool[int(rng.integers(0, 3))]


def _add_potion_if_room(potions: list[int], potion_id: int) -> bool:
    for i in range(MAX_POTION_SLOTS):
        if potions[i] == POTION_NONE:
            potions[i] = potion_id
            return True
    return False


def _grant_pool_relic(state: RunState, rng: np.random.Generator) -> None:
    unowned = [r for r in POOL_RELICS if not (state.relic_mask & (1 << r))]
    if unowned:
        pick = unowned[int(rng.integers(0, len(unowned)))]
        state.relic_mask |= 1 << pick


def _enter_floor(state: RunState, floor: int, rng: np.random.Generator) -> None:
    state.floor = floor
    ntype = state.node_type_at(floor)
    state.combat = None
    state.reward_cards = []
    state.shop_cards = []
    state.shop_potion = POTION_NONE
    state.shop_removed = False

    if ntype == NODE_NORMAL:
        enc = _roll_normal_encounter(floor, rng)
        state.combat = create_combat_state(
            encounter_id=enc,
            deck=state.deck,
            hp=state.hp,
            max_hp=state.max_hp,
            potions=state.potions,
            relic_mask=state.relic_mask,
            rng=rng,
            ascension=state.ascension,
        )
        state.phase = PHASE_COMBAT
    elif ntype == NODE_ELITE:
        state.combat = create_combat_state(
            encounter_id=ENC_GREMLIN_NOB,
            deck=state.deck,
            hp=state.hp,
            max_hp=state.max_hp,
            potions=state.potions,
            relic_mask=state.relic_mask,
            rng=rng,
            ascension=state.ascension,
        )
        state.phase = PHASE_COMBAT
    elif ntype == NODE_BOSS:
        state.combat = create_combat_state(
            encounter_id=ENC_MINI_GUARDIAN,
            deck=state.deck,
            hp=state.hp,
            max_hp=state.max_hp,
            potions=state.potions,
            relic_mask=state.relic_mask,
            rng=rng,
            ascension=state.ascension,
        )
        state.phase = PHASE_COMBAT
    elif ntype == NODE_CAMPFIRE:
        state.phase = PHASE_CAMPFIRE
    elif ntype == NODE_SHOP:
        state.shop_cards = _sample_reward_cards(rng)
        state.shop_potion = int(rng.integers(0, NUM_POTION_TYPES))
        state.shop_removed = False
        state.phase = PHASE_SHOP


def _advance_after_node(state: RunState, rng: np.random.Generator) -> None:
    """Move from current completed floor to either a branch choice or next floor."""
    if state.floor == 10:
        state.done = True
        state.won = True
        state.phase = PHASE_DONE
        return
    if state.floor == 3 and state.branch1_path == -1:
        state.phase = PHASE_MAP_CHOICE
        return
    if state.floor == 7 and state.branch2_path == -1:
        state.phase = PHASE_MAP_CHOICE
        return
    _enter_floor(state, state.floor + 1, rng)


def create_run_state(rng: np.random.Generator, ascension: int = 0) -> RunState:
    start_hp, max_hp = starting_hp_for(ascension)
    state = RunState(
        floor=1,
        phase=PHASE_COMBAT,
        branch1_path=-1,
        branch2_path=-1,
        hp=start_hp,
        max_hp=max_hp,
        gold=0,
        deck=starter_deck(),
        potions=[POTION_NONE] * MAX_POTION_SLOTS,
        relic_mask=1 << RELIC_BURNING_BLOOD,
        potion_drop_chance=0.40,
        combat=None,
        reward_cards=[],
        shop_cards=[],
        shop_potion=POTION_NONE,
        shop_removed=False,
        done=False,
        won=False,
        ascension=ascension,
    )
    _enter_floor(state, 1, rng)
    return state


def get_run_action_mask(state: RunState, out: np.ndarray | None = None) -> np.ndarray:
    """Return boolean legal action mask of shape (37,) for current phase."""
    if state.phase == PHASE_COMBAT:
        assert state.combat is not None
        return get_action_mask(state.combat, out)

    if out is None:
        mask = np.zeros(NUM_MACRO_ACTIONS, dtype=np.bool_)
    else:
        out.fill(False)
        mask = out

    if state.done or state.phase == PHASE_DONE:
        return mask

    if state.phase == PHASE_CARD_REWARD:
        for i in range(len(state.reward_cards)):
            mask[i] = True
        mask[3] = True  # Skip
        return mask

    if state.phase == PHASE_MAP_CHOICE:
        mask[0] = True  # Path A
        mask[1] = True  # Path B
        return mask

    if state.phase == PHASE_CAMPFIRE:
        mask[0] = True  # Rest
        # Upgrade any unupgraded card_id present in deck
        for code in state.deck:
            if not is_upgraded(code):
                cid = code >> 1
                mask[1 + cid] = True
        return mask

    if state.phase == PHASE_SHOP:
        card_cost, pot_cost, rem_cost = shop_costs_for(state.ascension)
        if state.gold >= card_cost:
            for i, c in enumerate(state.shop_cards):
                if c != -1:
                    mask[i] = True
        if (
            state.gold >= pot_cost
            and state.shop_potion != POTION_NONE
            and POTION_NONE in state.potions
        ):
            mask[3] = True
        mask[4] = True  # Leave
        if (
            not state.shop_removed
            and state.gold >= rem_cost
            and len(state.deck) > 1
        ):
            for code in state.deck:
                mask[5 + code] = True
        return mask

    return mask


def step_run(state: RunState, action: int, rng: np.random.Generator) -> dict:
    """Step RunState by one combat or macro action. Returns info dict."""
    if state.done:
        raise ValueError("Cannot step a finished RunState")

    info: dict = {"combat_finished": False, "combat_won": False}

    if state.phase == PHASE_COMBAT:
        assert state.combat is not None
        step_combat(state.combat, action, rng)
        if state.combat.done:
            info["combat_finished"] = True
            info["combat_won"] = state.combat.won
            info["encounter_id"] = state.combat.encounter_id
            info["hp_start"] = state.combat.hp_start
            info["hp_end"] = state.combat.player_hp
            info["effective_hp_loss"] = state.combat.effective_hp_loss()
            info["potions_used"] = state.combat.potions_used

            state.hp = state.combat.player_hp
            state.potions = state.combat.potions.copy()
            if not state.combat.won:
                state.done = True
                state.won = False
                state.phase = PHASE_DONE
                return info

            # Won combat!
            ntype = state.node_type_at(state.floor)
            if ntype == NODE_BOSS:
                state.combat = None
                state.done = True
                state.won = True
                state.phase = PHASE_DONE
                return info

            # Gold reward
            norm_g, elite_g = gold_rewards_for(state.ascension)
            state.gold += elite_g if ntype == NODE_ELITE else norm_g

            # Elite relic
            if ntype == NODE_ELITE:
                _grant_pool_relic(state, rng)

            # STS2-accurate potion drop pity
            eff_chance = min(1.0, state.potion_drop_chance + (0.125 if ntype == NODE_ELITE else 0.0))
            if float(rng.random()) < eff_chance:
                pot_id = int(rng.integers(0, NUM_POTION_TYPES))
                _add_potion_if_room(state.potions, pot_id)
                state.potion_drop_chance = max(0.0, state.potion_drop_chance - 0.10)
            else:
                state.potion_drop_chance = min(1.0, state.potion_drop_chance + 0.10)

            # Card rewards
            state.combat = None
            state.reward_cards = _sample_reward_cards(rng)
            state.phase = PHASE_CARD_REWARD
        return info

    if state.phase == PHASE_CARD_REWARD:
        if 0 <= action < len(state.reward_cards):
            state.deck.append(state.reward_cards[action])
        elif action == 3:
            pass  # Skip
        else:
            raise ValueError(f"Illegal card reward action {action}")
        state.reward_cards = []
        _advance_after_node(state, rng)
        return info

    if state.phase == PHASE_MAP_CHOICE:
        if action not in (0, 1):
            raise ValueError(f"Illegal map choice action {action}")
        if state.floor == 3:
            state.branch1_path = action
        elif state.floor == 7:
            state.branch2_path = action
        else:
            raise RuntimeError(f"Unexpected map choice at floor {state.floor}")
        _enter_floor(state, state.floor + 1, rng)
        return info

    if state.phase == PHASE_CAMPFIRE:
        if action == 0:
            heal = int(state.max_hp * campfire_rest_frac_for(state.ascension))
            state.hp = min(state.max_hp, state.hp + heal)
        elif 1 <= action <= NUM_CARD_IDS:
            cid = action - 1
            target_code = encode_card(cid, False)
            try:
                idx = state.deck.index(target_code)
            except ValueError as exc:
                raise ValueError(f"No unupgraded copy of card_id {cid} to upgrade") from exc
            state.deck[idx] = upgrade_card(target_code)
        else:
            raise ValueError(f"Illegal campfire action {action}")
        _advance_after_node(state, rng)
        return info

    if state.phase == PHASE_SHOP:
        card_cost, pot_cost, rem_cost = shop_costs_for(state.ascension)
        if 0 <= action <= 2:
            if state.shop_cards[action] == -1 or state.gold < card_cost:
                raise ValueError(f"Cannot buy shop card {action}")
            state.gold -= card_cost
            state.deck.append(state.shop_cards[action])
            state.shop_cards[action] = -1
            return info
        if action == 3:
            if (
                state.shop_potion == POTION_NONE
                or state.gold < pot_cost
                or POTION_NONE not in state.potions
            ):
                raise ValueError("Cannot buy shop potion")
            state.gold -= pot_cost
            _add_potion_if_room(state.potions, state.shop_potion)
            state.shop_potion = POTION_NONE
            return info
        if action == 4:
            _advance_after_node(state, rng)
            return info
        if 5 <= action < NUM_MACRO_ACTIONS:
            card_code = action - 5
            if state.shop_removed or state.gold < rem_cost or len(state.deck) <= 1:
                raise ValueError("Cannot remove card at shop")
            try:
                idx = state.deck.index(card_code)
            except ValueError as exc:
                raise ValueError(f"Card code {card_code} not in deck") from exc
            state.gold -= rem_cost
            state.deck.pop(idx)
            state.shop_removed = True
            return info
        raise ValueError(f"Illegal shop action {action}")

    raise RuntimeError(f"Unhandled phase {state.phase}")


class RunEnv:
    """Full 10-floor Toy Spire environment (supports Ascension 0..10)."""

    def __init__(self, rng: np.random.Generator, ascension: int = 0) -> None:
        self.rng = rng
        self.ascension = ascension
        self.state: RunState | None = None

    def reset(self, ascension: int | None = None) -> RunState:
        asc = self.ascension if ascension is None else ascension
        self.state = create_run_state(self.rng, ascension=asc)
        return self.state

    def action_mask(self, out: np.ndarray | None = None) -> np.ndarray:
        assert self.state is not None
        return get_run_action_mask(self.state, out)

    def step(self, action: int) -> tuple[RunState, float, bool, dict]:
        assert self.state is not None
        info = step_run(self.state, action, self.rng)
        if self.state.done:
            reward = 1.0 if self.state.won else -1.0
            return self.state, reward, True, info
        return self.state, 0.0, False, info
