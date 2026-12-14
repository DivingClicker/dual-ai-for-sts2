"""1-turn deterministic lethal branch-and-bound solver & strict ordering error tracker."""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from env import (
    BASH,
    BLOODLETTING,
    BODY_SLAM,
    CARD_ATTACK,
    CARD_TABLE,
    DEFEND,
    DOUBLE_TAP,
    END_TURN_ACTION,
    FLEX,
    IRON_WAVE,
    POTION_BLOCK,
    POTION_FIRE,
    POTION_NONE,
    POTION_STRENGTH,
    SHRUG_IT_OFF,
    CombatState,
    ShadowPrice,
    card_id_of,
    step_combat,
)

# Priority order for branch-and-bound exploration (setup/free cards first -> faster pruning)
_CARD_SEARCH_PRIORITY = {
    14: 0,  # Seeing Red (+energy)
    15: 1,  # Bloodletting (+energy)
    8: 2,   # Flex (+str)
    9: 3,   # Inflame (+str)
    10: 4,  # Double Tap
    2: 5,   # Bash (vuln)
    6: 6,   # Shrug It Off (block for Body Slam)
    1: 7,   # Defend (block for Body Slam)
    7: 8,   # Iron Wave
    11: 9,  # Heavy Blade
    12: 10, # Body Slam
    4: 11,  # Twin Strike
    5: 12,  # Cleave
    3: 13,  # Pommel Strike
    0: 14,  # Strike
    13: 15, # Battle Trance (no damage when draw_pile empty)
}


def _incoming_enemy_damage(state: CombatState) -> int:
    total = 0
    for e in state.enemies:
        if e.alive and e.intent_hits > 0:
            raw = max(0, e.intent_damage + e.strength)
            hit = (raw * 3) // 2 if state.vulnerable > 0 else raw
            total += hit * e.intent_hits
    return total


def _optimistic_max_damage(
    state: CombatState,
    allow_potions: bool,
    allow_bloodletting: bool,
) -> int:
    """Fast admissible upper bound on damage achievable this turn from current hand."""
    extra_str = 0
    extra_energy = 0
    has_vuln_src = any(e.vulnerable > 0 for e in state.enemies if e.alive)
    double_taps = state.double_tap_charges
    max_block = state.block

    # Pass 1: collect maximum possible buffs/energy/block
    for c in state.hand:
        spec = CARD_TABLE[c]
        if spec.temp_str > 0:
            extra_str += spec.temp_str
        if spec.perm_str > 0:
            extra_str += spec.perm_str
        if spec.energy_gain > 0:
            if spec.hp_loss == 0 or allow_bloodletting:
                extra_energy += spec.energy_gain
        if spec.vuln > 0:
            has_vuln_src = True
        if spec.double_tap > 0:
            double_taps += spec.double_tap
        if spec.base_block > 0:
            max_block += spec.base_block

    fire_dmg = 0
    if allow_potions:
        for p in state.potions:
            if p == POTION_STRENGTH:
                extra_str += 2
            elif p == POTION_BLOCK:
                max_block += 12
            elif p == POTION_FIRE:
                fire_dmg += 20

    max_str = state.strength + extra_str
    vuln_mult = 1.5 if has_vuln_src else 1.0
    n_alive = sum(1 for e in state.enemies if e.alive)
    if n_alive == 0:
        return 0

    # Pass 2: sum max possible single-play damage of each attack card (ignoring energy cap for admissibility)
    atk_damages: list[int] = []
    for c in state.hand:
        spec = CARD_TABLE[c]
        if spec.card_type != CARD_ATTACK:
            continue
        if spec.is_body_slam:
            d = int((max_block + max_str) * vuln_mult)
        else:
            per_hit = max(0, spec.base_damage + max_str * spec.str_mult)
            d = int(per_hit * vuln_mult) * spec.hits
            if spec.aoe:
                d *= n_alive
        atk_damages.append(d)

    atk_damages.sort(reverse=True)
    total = fire_dmg + sum(atk_damages)
    # Add Double Tap copies of the highest-damage attacks
    for k in range(min(double_taps, len(atk_damages))):
        total += atk_damages[k]
    return total


def find_deterministic_1turn_lethal(
    state: CombatState,
    allow_potions: bool = False,
    allow_bloodletting: bool = False,
    max_nodes: int = 2000,
) -> list[int] | None:
    """Depth-limited branch-and-bound search for a deterministic 1-turn lethal sequence.

    Determinism guarantee: draw_pile and discard_pile are cleared on the search root so no
    draw-RNG cards can draw unknown cards.
    """
    if state.done:
        return None

    # Quick check: total remaining enemy HP+Block vs optimistic upper bound
    total_ehp = sum(e.hp + e.block for e in state.enemies if e.alive)
    if total_ehp == 0:
        return None
    if _optimistic_max_damage(state, allow_potions, allow_bloodletting) < total_ehp:
        return None

    root = state.clone()
    root.draw_pile.clear()
    root.discard_pile.clear()
    root.no_draw = True  # Prevent redrawing just-played cards from discard_pile!
    det_rng = np.random.default_rng(0)

    nodes_visited = 0
    has_body_slam = any(card_id_of(c) == BODY_SLAM for c in root.hand)

    def dfs(cur: CombatState, path: list[int]) -> list[int] | None:
        nonlocal nodes_visited
        if cur.done:
            return path if cur.won else None
        nodes_visited += 1
        if nodes_visited > max_nodes:
            return None

        rem_ehp = sum(e.hp + e.block for e in cur.enemies if e.alive)
        if _optimistic_max_damage(cur, allow_potions, allow_bloodletting) < rem_ehp:
            return None

        # Gather candidate actions, deduplicating identical card_codes & potion types
        candidates: list[tuple[int, int]] = []  # (priority, action)
        seen_codes: set[int] = set()
        living_slots = [idx for idx, e in enumerate(cur.enemies) if e.alive]

        for i, code in enumerate(cur.hand):
            if code in seen_codes:
                continue
            spec = CARD_TABLE[code]
            if cur.energy < spec.cost:
                continue
            cid = spec.card_id
            if cid == BLOODLETTING:
                if not allow_bloodletting or cur.player_hp <= 3:
                    continue
            # Skip pure-defensive/draw-only skills when they cannot increase damage
            if cid == 13:  # Battle Trance (draw pile empty in deterministic search)
                continue
            if cid in (DEFEND, SHRUG_IT_OFF) and not has_body_slam:
                # Could still matter to survive Sharp Hide if HP <= 3, allow only then
                if cur.player_hp > 6:
                    continue
            seen_codes.add(code)
            prio = _CARD_SEARCH_PRIORITY.get(cid, 20)
            if spec.targeted:
                for slot in living_slots:
                    candidates.append((prio, i * 3 + slot))
            else:
                candidates.append((prio, i * 3))

        if allow_potions:
            seen_pots: set[int] = set()
            for p_slot, pot in enumerate(cur.potions):
                if pot == POTION_NONE or pot in seen_pots:
                    continue
                if pot == POTION_BLOCK and not has_body_slam and cur.player_hp > 6:
                    continue
                seen_pots.add(pot)
                if pot == POTION_FIRE:
                    for slot in living_slots:
                        candidates.append((1, 30 + p_slot * 3 + slot))
                else:
                    candidates.append((0, 30 + p_slot * 3))

        candidates.sort(key=lambda x: x[0])

        for _, action in candidates:
            nxt = cur.clone()
            step_combat(nxt, action, det_rng)
            if nxt.done:
                if nxt.won:
                    return path + [action]
                continue
            res = dfs(nxt, path + [action])
            if res is not None:
                return res
        return None

    return dfs(root, [])


def select_lethal_sequence_with_shadow_price(
    state: CombatState,
    shadow_price: ShadowPrice,
) -> list[int] | None:
    """For Ours-Full: return full lethal action sequence if shadow-price-justified."""
    # 1. Strictly dominant zero-potion, zero-self-damage lethal -> always take it!
    seq = find_deterministic_1turn_lethal(
        state, allow_potions=False, allow_bloodletting=False, max_nodes=3000
    )
    if seq:
        return seq

    # 2. Bloodletting lethal: worthwhile if enemy would deal > 3 unblocked dmg this turn
    inc_dmg = max(0, _incoming_enemy_damage(state) - state.block)
    if inc_dmg >= 4 and state.player_hp > 3:
        seq_bl = find_deterministic_1turn_lethal(
            state, allow_potions=False, allow_bloodletting=True, max_nodes=2500
        )
        if seq_bl:
            return seq_bl

    # 3. Potion lethal: worthwhile if enemy would kill us OR expected HP loss penalty exceeds w_pot
    has_potion = any(p != POTION_NONE for p in state.potions)
    if has_potion and (
        inc_dmg >= state.player_hp
        or shadow_price.w_hp * inc_dmg > shadow_price.w_pot
    ):
        seq_pot = find_deterministic_1turn_lethal(
            state,
            allow_potions=True,
            allow_bloodletting=(inc_dmg >= 4 and state.player_hp > 3),
            max_nodes=2500,
        )
        if seq_pot:
            return seq_pot

    return None


def select_lethal_action_with_shadow_price(
    state: CombatState,
    shadow_price: ShadowPrice,
) -> int | None:
    """For Ours-Full: return next action if a shadow-price-justified 1-turn lethal exists."""
    seq = select_lethal_sequence_with_shadow_price(state, shadow_price)
    return seq[0] if seq else None


@dataclass
class TurnOrderingTracker:
    """Tracks strict ordering errors per EXPERIMENTS_PROTOCOL.md Section 3.3.

    Counts strictly dominated sequences within a turn:
      1. Playing an Attack before Bash or Flex when both are played in the same turn.
      2. Playing Body Slam before a Block card/potion played in the same turn.
      3. Ending the turn with an unconsumed Double Tap buff while an Attack was played earlier in the same turn.
    """
    total_turns: int = 0
    ordering_errors: int = 0
    wasted_block_potions: int = 0
    late_strength_potions: int = 0
    _attack_played_this_turn: bool = False
    _body_slam_played_this_turn: bool = False
    _counted_bash_flex_err: bool = False
    _counted_body_slam_err: bool = False
    _played_cards_this_turn: list[int] = field(default_factory=list)

    def reset_turn(self) -> None:
        self._attack_played_this_turn = False
        self._body_slam_played_this_turn = False
        self._counted_bash_flex_err = False
        self._counted_body_slam_err = False
        self._played_cards_this_turn.clear()

    def record_action(self, state_before: CombatState, action: int) -> None:
        if action == END_TURN_ACTION:
            self.total_turns += 1
            if state_before.double_tap_charges > 0 and self._attack_played_this_turn:
                self.ordering_errors += 1
            self.reset_turn()
            return

        if 0 <= action < 30:
            hand_idx = action // 3
            code = state_before.hand[hand_idx]
            spec = CARD_TABLE[code]
            cid = spec.card_id

            # Rule 1: Attack played before Bash or Flex in the same turn
            if cid in (BASH, FLEX) and self._attack_played_this_turn and not self._counted_bash_flex_err:
                self.ordering_errors += 1
                self._counted_bash_flex_err = True

            # Rule 2: Body Slam played before a Block card in the same turn
            if spec.base_block > 0 and self._body_slam_played_this_turn and not self._counted_body_slam_err:
                self.ordering_errors += 1
                self._counted_body_slam_err = True

            if spec.card_type == CARD_ATTACK:
                self._attack_played_this_turn = True
            if cid == BODY_SLAM:
                self._body_slam_played_this_turn = True
            self._played_cards_this_turn.append(cid)
        elif 30 <= action < 36:
            pot_slot = (action - 30) // 3
            pot = state_before.potions[pot_slot]
            if pot == POTION_BLOCK:
                if self._body_slam_played_this_turn and not self._counted_body_slam_err:
                    self.ordering_errors += 1
                    self._counted_body_slam_err = True
                # Extra diagnostic: drinking Block Potion when enemies deal 0 dmg and no Body Slam in hand
                if _incoming_enemy_damage(state_before) == 0 and not any(
                    card_id_of(c) == BODY_SLAM for c in state_before.hand
                ):
                    self.wasted_block_potions += 1
            elif pot == POTION_STRENGTH and self._attack_played_this_turn:
                self.late_strength_potions += 1

    def finish_combat(self, won: bool) -> None:
        # Count final turn if combat ended mid-turn (e.g. kill or Bloodletting death)
        if self._played_cards_this_turn or won:
            self.total_turns += 1
        self.reset_turn()

    @property
    def error_rate_per_100_turns(self) -> float:
        if self.total_turns == 0:
            return 0.0
        return 100.0 * self.ordering_errors / self.total_turns
