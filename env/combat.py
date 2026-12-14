"""Fast, deterministic CombatState and CombatEnv for Toy Spire.

Zero imports from torch or agents.
All states use @dataclass(slots=True) with fast clone().
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from .cards import (
    CARD_ATTACK,
    CARD_SKILL,
    CARD_TABLE,
    starter_deck,
)
from .contracts import (
    BASE_DRAW,
    BASE_ENERGY,
    BASE_MAX_HP,
    BURNING_BLOOD_HEAL,
    END_TURN_ACTION,
    MAX_HAND_SIZE,
    MAX_POTION_SLOTS,
    NUM_COMBAT_ACTIONS,
    ShadowPrice,
    burning_blood_heal_for,
    compute_combat_reward,
)
from .enemies import (
    ENEMY_MINI_GUARDIAN,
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
    MOVE_BITE,
    EnemyState,
    build_encounter,
    roll_next_intent,
    trigger_guardian_mode_shift,
)
from .potions_relics import (
    POTION_BLOCK,
    POTION_FIRE,
    POTION_NONE,
    POTION_STRENGTH,
    POTION_TARGETED,
    RELIC_BURNING_BLOOD,
    RELIC_LANTERN,
    RELIC_VAJRA,
)

MAX_COMBAT_TURNS = 100  # Safety cap to avoid infinite stall loops


def calc_damage(base: int, strength: int, target_vuln: int, str_mult: int = 1) -> int:
    raw = base + strength * str_mult
    if raw <= 0:
        return 0
    if target_vuln > 0:
        return (raw * 3) // 2  # Exact floor(raw * 1.5) for integers
    return raw


@dataclass(slots=True)
class CombatState:
    encounter_id: int
    turn: int
    player_hp: int
    player_max_hp: int
    hp_start: int
    energy: int
    block: int
    strength: int
    temp_str_down: int
    vulnerable: int
    vuln_just_applied: bool
    double_tap_charges: int
    no_draw: bool
    hand: list[int]
    draw_pile: list[int]
    discard_pile: list[int]
    exhaust_pile: list[int]
    potions: list[int]  # length MAX_POTION_SLOTS (2)
    relic_mask: int     # bitmask of relics
    enemies: list[EnemyState]
    potions_used: int
    done: bool
    won: bool
    ascension: int = 0

    def clone(self) -> CombatState:
        return CombatState(
            encounter_id=self.encounter_id,
            turn=self.turn,
            player_hp=self.player_hp,
            player_max_hp=self.player_max_hp,
            hp_start=self.hp_start,
            energy=self.energy,
            block=self.block,
            strength=self.strength,
            temp_str_down=self.temp_str_down,
            vulnerable=self.vulnerable,
            vuln_just_applied=self.vuln_just_applied,
            double_tap_charges=self.double_tap_charges,
            no_draw=self.no_draw,
            hand=self.hand.copy(),
            draw_pile=self.draw_pile.copy(),
            discard_pile=self.discard_pile.copy(),
            exhaust_pile=self.exhaust_pile.copy(),
            potions=self.potions.copy(),
            relic_mask=self.relic_mask,
            enemies=[e.clone() for e in self.enemies],
            potions_used=self.potions_used,
            done=self.done,
            won=self.won,
            ascension=self.ascension,
        )

    @property
    def has_burning_blood(self) -> bool:
        return bool(self.relic_mask & (1 << RELIC_BURNING_BLOOD))

    @property
    def has_vajra(self) -> bool:
        return bool(self.relic_mask & (1 << RELIC_VAJRA))

    @property
    def has_lantern(self) -> bool:
        return bool(self.relic_mask & (1 << RELIC_LANTERN))

    def effective_hp_loss(self) -> int:
        if not self.won:
            return self.hp_start
        post_heal = burning_blood_heal_for(self.ascension) if self.has_burning_blood else 0
        potential_hp = min(self.player_max_hp, self.hp_start + post_heal)
        return max(0, potential_hp - self.player_hp)


def _shuffle_inplace(pile: list[int], rng: np.random.Generator) -> None:
    """Fast Fisher-Yates shuffle using explicit np.random.Generator."""
    n = len(pile)
    for i in range(n - 1, 0, -1):
        j = int(rng.integers(0, i + 1))
        pile[i], pile[j] = pile[j], pile[i]


def draw_cards(state: CombatState, count: int, rng: np.random.Generator) -> int:
    """Draw up to `count` cards respecting `no_draw` and MAX_HAND_SIZE."""
    if state.no_draw or count <= 0:
        return 0
    drawn = 0
    hand = state.hand
    draw_pile = state.draw_pile
    discard_pile = state.discard_pile
    for _ in range(count):
        if len(hand) >= MAX_HAND_SIZE:
            break
        if not draw_pile:
            if not discard_pile:
                break
            draw_pile.extend(discard_pile)
            discard_pile.clear()
            _shuffle_inplace(draw_pile, rng)
        hand.append(draw_pile.pop())
        drawn += 1
    return drawn


def create_combat_state(
    encounter_id: int,
    deck: list[int] | None = None,
    hp: int = BASE_MAX_HP,
    max_hp: int = BASE_MAX_HP,
    potions: list[int] | None = None,
    relic_mask: int = 1 << RELIC_BURNING_BLOOD,
    rng: np.random.Generator | None = None,
    ascension: int = 0,
) -> CombatState:
    """Initialize a fresh combat state at Turn 1 with hand drawn and intents revealed."""
    if rng is None:
        raise ValueError("Explicit rng: np.random.Generator is required")
    draw_pile = list(deck) if deck is not None else starter_deck()
    _shuffle_inplace(draw_pile, rng)

    pots = [POTION_NONE] * MAX_POTION_SLOTS
    if potions is not None:
        for idx in range(min(MAX_POTION_SLOTS, len(potions))):
            pots[idx] = int(potions[idx])

    start_str = 1 if (relic_mask & (1 << RELIC_VAJRA)) else 0
    start_energy = BASE_ENERGY + (1 if (relic_mask & (1 << RELIC_LANTERN)) else 0)

    enemies = build_encounter(encounter_id, rng, ascension=ascension)

    state = CombatState(
        encounter_id=encounter_id,
        turn=1,
        player_hp=hp,
        player_max_hp=max_hp,
        hp_start=hp,
        energy=start_energy,
        block=0,
        strength=start_str,
        temp_str_down=0,
        vulnerable=0,
        vuln_just_applied=False,
        double_tap_charges=0,
        no_draw=False,
        hand=[],
        draw_pile=draw_pile,
        discard_pile=[],
        exhaust_pile=[],
        potions=pots,
        relic_mask=relic_mask,
        enemies=enemies,
        potions_used=0,
        done=False,
        won=False,
        ascension=ascension,
    )
    draw_cards(state, BASE_DRAW, rng)
    return state


def get_action_mask(state: CombatState, out: np.ndarray | None = None) -> np.ndarray:
    """Return boolean legal action mask of shape (37,)."""
    if out is None:
        mask = np.zeros(NUM_COMBAT_ACTIONS, dtype=np.bool_)
    else:
        out.fill(False)
        mask = out
    if state.done:
        return mask

    enemies = state.enemies
    num_enemies = len(enemies)
    alive_0 = num_enemies > 0 and enemies[0].hp > 0
    alive_1 = num_enemies > 1 and enemies[1].hp > 0
    alive_2 = num_enemies > 2 and enemies[2].hp > 0

    energy = state.energy
    for i, code in enumerate(state.hand):
        spec = CARD_TABLE[code]
        if energy >= spec.cost:
            base = i * 3
            if spec.targeted:
                if alive_0:
                    mask[base] = True
                if alive_1:
                    mask[base + 1] = True
                if alive_2:
                    mask[base + 2] = True
            else:
                mask[base] = True

    for p in range(MAX_POTION_SLOTS):
        pot = state.potions[p]
        if pot != POTION_NONE:
            base = 30 + p * 3
            if POTION_TARGETED[pot]:
                if alive_0:
                    mask[base] = True
                if alive_1:
                    mask[base + 1] = True
                if alive_2:
                    mask[base + 2] = True
            else:
                mask[base] = True

    mask[END_TURN_ACTION] = True
    return mask


def _damage_enemy(enemy: EnemyState, dmg: int) -> None:
    """Apply a single damage hit to an enemy, handling Block and Mini Guardian Mode Shift."""
    if not enemy.alive or dmg <= 0:
        return
    if enemy.block > 0:
        blocked = min(enemy.block, dmg)
        enemy.block -= blocked
        dmg -= blocked
    if dmg <= 0:
        return
    hp_loss = min(enemy.hp, dmg)
    enemy.hp -= hp_loss
    if (
        enemy.alive
        and enemy.kind == ENEMY_MINI_GUARDIAN
        and not enemy.in_defensive_mode
    ):
        enemy.mode_shift_remaining -= hp_loss
        if enemy.mode_shift_remaining <= 0:
            trigger_guardian_mode_shift(enemy)


def _damage_player(state: CombatState, dmg: int, bypass_block: bool = False) -> None:
    if state.done or dmg <= 0:
        return
    if not bypass_block and state.block > 0:
        blocked = min(state.block, dmg)
        state.block -= blocked
        dmg -= blocked
    if dmg <= 0:
        return
    state.player_hp = max(0, state.player_hp - dmg)
    if state.player_hp <= 0:
        state.done = True
        state.won = False


def _check_victory(state: CombatState) -> bool:
    if state.done:
        return state.won
    for e in state.enemies:
        if e.hp > 0:
            return False
    # All enemies defeated!
    state.done = True
    state.won = True
    if state.has_burning_blood:
        heal = burning_blood_heal_for(state.ascension)
        state.player_hp = min(state.player_max_hp, state.player_hp + heal)
    return True


def _pick_living_target(state: CombatState, preferred: int, rng: np.random.Generator) -> int:
    if 0 <= preferred < len(state.enemies) and state.enemies[preferred].hp > 0:
        return preferred
    living = [idx for idx, e in enumerate(state.enemies) if e.hp > 0]
    if not living:
        return -1
    if len(living) == 1:
        return living[0]
    return living[int(rng.integers(0, len(living)))]


def _resolve_card_effect(
    state: CombatState,
    card_code: int,
    target_idx: int,
    rng: np.random.Generator,
) -> None:
    """Resolve one execution of a card (used for both normal play and Double Tap replay)."""
    spec = CARD_TABLE[card_code]

    # Sharp Hide check: triggers if Attack played while Mini Guardian is ALREADY in Defensive Mode
    sharp_hide_dmg = 0
    if spec.card_type == CARD_ATTACK:
        for e in state.enemies:
            if e.hp > 0 and e.sharp_hide > 0:
                sharp_hide_dmg += e.sharp_hide

    # Gremlin Nob Enrage: triggers before Skill resolves
    if spec.card_type == CARD_SKILL:
        for e in state.enemies:
            if e.hp > 0 and e.enrage > 0:
                e.strength += e.enrage

    # Direct HP loss (Bloodletting)
    if spec.hp_loss > 0:
        _damage_player(state, spec.hp_loss, bypass_block=True)
        if state.done:
            return

    # Energy gain
    if spec.energy_gain > 0:
        state.energy += spec.energy_gain

    # Block gain
    if spec.base_block > 0:
        state.block += spec.base_block

    # Strength buffs
    if spec.temp_str > 0:
        state.strength += spec.temp_str
        state.temp_str_down += spec.temp_str
    if spec.perm_str > 0:
        state.strength += spec.perm_str

    # Double Tap buff
    if spec.double_tap > 0:
        state.double_tap_charges += spec.double_tap

    # Damage effects
    if spec.is_body_slam:
        tid = _pick_living_target(state, target_idx, rng)
        if tid >= 0:
            enemy = state.enemies[tid]
            # Body Slam deals damage equal to current Block, scaled by Vulnerable (Strength does not add to base Block, or Wait: in STS Body Slam base = Block, then +Strength, *1.5 if Vuln. Spec says "Deal dmg equal to current Block" and Damage formula "floor((base + Strength) * (1.5 if Vulnerable else 1.0))". Using base = state.block matches STS exactly!)
            dmg = calc_damage(state.block, state.strength, enemy.vulnerable, 1)
            _damage_enemy(enemy, dmg)
    elif spec.aoe and spec.base_damage > 0:
        for e in state.enemies:
            if e.hp > 0:
                for _ in range(spec.hits):
                    if not e.alive:
                        break
                    dmg = calc_damage(spec.base_damage, state.strength, e.vulnerable, spec.str_mult)
                    _damage_enemy(e, dmg)
    elif spec.base_damage > 0:
        tid = _pick_living_target(state, target_idx, rng)
        if tid >= 0:
            enemy = state.enemies[tid]
            for _ in range(spec.hits):
                if not enemy.alive:
                    break
                dmg = calc_damage(spec.base_damage, state.strength, enemy.vulnerable, spec.str_mult)
                _damage_enemy(enemy, dmg)
            if spec.vuln > 0 and enemy.alive:
                enemy.vulnerable += spec.vuln

    # Sharp Hide retaliation (only if enemies didn't all die from the attack? In STS Sharp Hide triggers onUseCard before/during attack, even if the attack kills Guardian? Actually in STS Sharp Hide damages player when card is played if Guardian is alive & in Defensive Mode; applying after or before kill matters if player has <=3 HP. Applying before/after: let's check—if Guardian dies, player wins; in STS onUseCard fires before damage so player takes Sharp Hide damage even on lethal hit! Let's apply Sharp Hide right after card damage only if sharp_hide_dmg > 0, wait: let's apply Sharp Hide right before damage if we want exact STS, OR after. Actually, applying Sharp Hide BEFORE damage means playing an Attack at 3 HP into Sharp Hide kills you! That's exact STS onUseCard semantics—let's check: does Sharp Hide get blocked by Block? YES, Sharp Hide is thorns-like damage that Block absorbs! What about Iron Wave (5 dmg, 5 block)? In STS Sharp Hide fires onUseCard *before* Iron Wave gains block, OR after? Wait: simpler & super clean: we already gained block above, or we apply sharp_hide_dmg right here before victory check? Let's apply it right after damage if sharp_hide_dmg > 0 and before victory check so Iron Wave's block protects against Sharp Hide? Actually, let's check TOY_SPIRE_SPEC.md: "Sharp Hide: player takes 3 dmg per Attack played". Applying `_damage_player(state, sharp_hide_dmg)` when `sharp_hide_dmg > 0` before checking victory is super clean and prevents suiciding at 1-3 HP into Defensive Guardian.)
    if sharp_hide_dmg > 0:
        _damage_player(state, sharp_hide_dmg, bypass_block=False)
        if state.done:
            return

    if _check_victory(state):
        return

    # Card draw
    if spec.draw > 0:
        draw_cards(state, spec.draw, rng)
    if spec.sets_no_draw:
        state.no_draw = True


def _end_player_turn(state: CombatState, rng: np.random.Generator) -> None:
    """End player turn, run all enemy turns, decay statuses, start next turn."""
    # 1. End-of-player-turn cleanup
    if state.temp_str_down > 0:
        state.strength -= state.temp_str_down
        state.temp_str_down = 0
    state.double_tap_charges = 0
    state.no_draw = False

    # Discard remaining hand
    if state.hand:
        state.discard_pile.extend(state.hand)
        state.hand.clear()

    # 2. Enemy turns
    for e in state.enemies:
        if not e.alive:
            continue
        # Reset enemy block at start of its turn
        e.block = 0
        move = e.move

        # Execute move (use e.intent_damage so Ascension attack scaling applies consistently!)
        if move == MOVE_INCANTATION:
            e.ritual += 3
            e.ritual_skip_first = True
        elif move in (MOVE_DARK_STRIKE, MOVE_CHOMP, MOVE_BITE, MOVE_RUSH):
            dmg = calc_damage(e.intent_damage, e.strength, state.vulnerable)
            _damage_player(state, dmg)
        elif move == MOVE_BELLOW_JW:
            e.strength += 3
            e.block += 6
        elif move == MOVE_THRASH:
            dmg = calc_damage(e.intent_damage, e.strength, state.vulnerable)
            _damage_player(state, dmg)
            e.block += 5
        elif move == MOVE_GROW:
            e.strength += 3
        elif move == MOVE_BELLOW_NOB:
            e.enrage += 3 if e.ascension >= 3 else 2
        elif move == MOVE_SKULL_BASH:
            dmg = calc_damage(e.intent_damage, e.strength, state.vulnerable)
            _damage_player(state, dmg)
            if not state.done:
                state.vulnerable += 2
                state.vuln_just_applied = True
        elif move == MOVE_CHARGING_UP:
            e.block += 9
            e.cycle_step = 1
        elif move == MOVE_FIERCE_BASH:
            dmg = calc_damage(e.intent_damage, e.strength, state.vulnerable)
            _damage_player(state, dmg)
            e.cycle_step = 2
        elif move == MOVE_WHIRLWIND:
            for _ in range(e.intent_hits):
                if state.done:
                    break
                dmg = calc_damage(e.intent_damage, e.strength, state.vulnerable)
                _damage_player(state, dmg)
            e.cycle_step = 0
        elif move == MOVE_ROLL_ATTACK:
            dmg = calc_damage(e.intent_damage, e.strength, state.vulnerable)
            _damage_player(state, dmg)
            e.cycle_step = 1
        elif move == MOVE_TWIN_SLAM:
            for _ in range(e.intent_hits):
                if state.done:
                    break
                dmg = calc_damage(e.intent_damage, e.strength, state.vulnerable)
                _damage_player(state, dmg)
            # Exit Defensive Mode back to Offensive Mode at Charging Up
            e.in_defensive_mode = False
            e.sharp_hide = 0
            e.mode_shift_remaining = e.mode_shift_threshold
            e.cycle_step = 0

        if state.done:
            return

        # End of individual enemy turn: Ritual
        if e.ritual > 0:
            if e.ritual_skip_first:
                e.ritual_skip_first = False
            else:
                e.strength += e.ritual

        # Record move history and increment turn count
        e.last_move2 = e.last_move
        e.last_move = move
        e.turn_count += 1

    # 3. End-of-round status decay (Vulnerable)
    if state.vulnerable > 0:
        if state.vuln_just_applied:
            state.vuln_just_applied = False
        else:
            state.vulnerable -= 1
    for e in state.enemies:
        if e.alive and e.vulnerable > 0:
            e.vulnerable -= 1

    # 4. Turn limit safety check
    state.turn += 1
    if state.turn > MAX_COMBAT_TURNS:
        state.done = True
        state.won = False
        return

    # 5. Start next player turn
    state.block = 0
    state.energy = BASE_ENERGY
    for e in state.enemies:
        if e.alive:
            roll_next_intent(e, rng)
    draw_cards(state, BASE_DRAW, rng)


def step_combat(state: CombatState, action: int, rng: np.random.Generator) -> None:
    """Mutate `state` in-place by executing a legal combat action (0..36)."""
    if state.done:
        raise ValueError("Cannot step a finished CombatState")

    if action == END_TURN_ACTION:
        _end_player_turn(state, rng)
        return

    if 0 <= action < 30:
        hand_idx = action // 3
        target_idx = action % 3
        if hand_idx >= len(state.hand):
            raise ValueError(f"Illegal hand index {hand_idx} (hand size {len(state.hand)})")
        card_code = state.hand[hand_idx]
        spec = CARD_TABLE[card_code]
        if state.energy < spec.cost:
            raise ValueError(f"Not enough energy for {spec.name}: have {state.energy}, need {spec.cost}")
        if spec.targeted:
            if target_idx >= len(state.enemies) or not state.enemies[target_idx].alive:
                raise ValueError(f"Illegal target slot {target_idx} for {spec.name}")
        else:
            if target_idx != 0:
                raise ValueError(f"Untargeted card {spec.name} must use target slot 0, got {target_idx}")

        # Pay energy and remove card from hand before resolving (so draw can't redraw it from discard mid-play)
        state.energy -= spec.cost
        state.hand.pop(hand_idx)

        should_double = (spec.card_type == CARD_ATTACK and state.double_tap_charges > 0)
        if should_double:
            state.double_tap_charges -= 1

        _resolve_card_effect(state, card_code, target_idx, rng)

        if should_double and not state.done:
            _resolve_card_effect(state, card_code, target_idx, rng)

        # Put played card into exhaust or discard pile
        if spec.exhausts:
            state.exhaust_pile.append(card_code)
        else:
            state.discard_pile.append(card_code)
        return

    if 30 <= action < 36:
        pot_slot = (action - 30) // 3
        target_idx = (action - 30) % 3
        pot = state.potions[pot_slot]
        if pot == POTION_NONE:
            raise ValueError(f"Potion slot {pot_slot} is empty")
        if POTION_TARGETED[pot]:
            if target_idx >= len(state.enemies) or not state.enemies[target_idx].alive:
                raise ValueError(f"Illegal target {target_idx} for Fire Potion")
        else:
            if target_idx != 0:
                raise ValueError(f"Untargeted potion must use slot 0, got {target_idx}")

        state.potions[pot_slot] = POTION_NONE
        state.potions_used += 1

        if pot == POTION_FIRE:
            # Fire Potion deals 20 damage (not affected by player Strength; Vulnerable doesn't affect non-Attack potions in STS)
            _damage_enemy(state.enemies[target_idx], 20)
            _check_victory(state)
        elif pot == POTION_BLOCK:
            state.block += 12
        elif pot == POTION_STRENGTH:
            state.strength += 2
        return

    raise ValueError(f"Action out of range: {action}")


class CombatEnv:
    """Single-encounter Combat environment wrapper supporting ShadowPrice rewards & Ascension."""

    def __init__(self, rng: np.random.Generator, ascension: int = 0) -> None:
        self.rng = rng
        self.ascension = ascension
        self.state: CombatState | None = None
        self.shadow_price = ShadowPrice(w_hp=0.03, w_pot=0.15, w_risk=4.0)

    def reset(
        self,
        encounter_id: int,
        deck: list[int] | None = None,
        hp: int = BASE_MAX_HP,
        max_hp: int = BASE_MAX_HP,
        potions: list[int] | None = None,
        relic_mask: int = 1 << RELIC_BURNING_BLOOD,
        shadow_price: ShadowPrice | None = None,
        ascension: int | None = None,
    ) -> CombatState:
        if shadow_price is not None:
            self.shadow_price = shadow_price.clamped()
        asc = self.ascension if ascension is None else ascension
        self.state = create_combat_state(
            encounter_id=encounter_id,
            deck=deck,
            hp=hp,
            max_hp=max_hp,
            potions=potions,
            relic_mask=relic_mask,
            rng=self.rng,
            ascension=asc,
        )
        return self.state

    def action_mask(self, out: np.ndarray | None = None) -> np.ndarray:
        assert self.state is not None
        return get_action_mask(self.state, out)

    def step(self, action: int) -> tuple[CombatState, float, bool]:
        assert self.state is not None
        step_combat(self.state, action, self.rng)
        if self.state.done:
            reward = compute_combat_reward(
                shadow_price=self.shadow_price,
                hp_start=self.state.hp_start,
                hp_end=self.state.player_hp,
                max_hp=self.state.player_max_hp,
                potions_used=self.state.potions_used,
                is_dead=not self.state.won,
                has_burning_blood=self.state.has_burning_blood,
                ascension=self.state.ascension,
            )
            return self.state, reward, True
        return self.state, 0.0, False
