"""Feature extraction for Shadow-Price-Conditioned Combat AI."""
from __future__ import annotations

import math
import numpy as np

from env import (
    MAX_ENEMIES,
    MAX_HAND_SIZE,
    MAX_POTION_SLOTS,
    NUM_CARD_CODES,
    NUM_ENCOUNTERS,
    POTION_NONE,
    CombatState,
    ShadowPrice,
    W_HP_MAX,
    W_HP_MIN,
    W_POT_MAX,
    W_RISK_MAX,
    calc_damage,
)
from env.enemies import NUM_INTENT_TYPES

HAND_PAD_ID = NUM_CARD_CODES  # 32

# Dimension breakdown of global combat feature vector:
# - Player scalars: 13
# - Shadow price: 4 (w_hp linear + log, w_pot, w_risk)
# - Relics: 3
# - Potions: 2 * 4 = 8
# - Encounter one-hot: 5
# - Draw pile 32 counts + Discard pile 32 counts = 64
# - Enemies: 3 * (12 + 6 intent one-hot) = 54
COMBAT_GLOBAL_DIM = 13 + 4 + 3 + 8 + NUM_ENCOUNTERS + (NUM_CARD_CODES * 2) + (MAX_ENEMIES * (12 + NUM_INTENT_TYPES))

_LOG_WHP_SPAN = math.log(W_HP_MAX / W_HP_MIN)


def extract_combat_features(
    state: CombatState,
    shadow_price: ShadowPrice,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (hand_codes[10] int64, global_vec[COMBAT_GLOBAL_DIM] float32)."""
    hand_codes = np.full(MAX_HAND_SIZE, HAND_PAD_ID, dtype=np.int64)
    n_hand = min(len(state.hand), MAX_HAND_SIZE)
    for i in range(n_hand):
        hand_codes[i] = state.hand[i]

    vec = np.zeros(COMBAT_GLOBAL_DIM, dtype=np.float32)
    idx = 0

    # Player scalars (13)
    vec[idx] = state.player_hp / max(1.0, float(state.player_max_hp))
    vec[idx + 1] = state.player_hp / 70.0
    vec[idx + 2] = state.energy / 5.0
    vec[idx + 3] = state.block / 30.0
    vec[idx + 4] = state.strength / 10.0
    vec[idx + 5] = state.temp_str_down / 10.0
    vec[idx + 6] = state.vulnerable / 5.0
    vec[idx + 7] = state.double_tap_charges / 3.0
    vec[idx + 8] = 1.0 if state.no_draw else 0.0
    vec[idx + 9] = min(state.turn, 20) / 20.0
    vec[idx + 10] = n_hand / float(MAX_HAND_SIZE)
    vec[idx + 11] = len(state.draw_pile) / 20.0
    vec[idx + 12] = len(state.discard_pile) / 20.0
    idx += 13

    # ShadowPrice (4)
    w_hp_clamped = min(W_HP_MAX, max(W_HP_MIN, shadow_price.w_hp))
    vec[idx] = w_hp_clamped / W_HP_MAX
    vec[idx + 1] = math.log(w_hp_clamped / W_HP_MIN) / _LOG_WHP_SPAN
    vec[idx + 2] = shadow_price.w_pot / W_POT_MAX
    vec[idx + 3] = shadow_price.w_risk / W_RISK_MAX
    idx += 4

    # Relics (3)
    vec[idx] = 1.0 if state.has_burning_blood else 0.0
    vec[idx + 1] = 1.0 if state.has_vajra else 0.0
    vec[idx + 2] = 1.0 if state.has_lantern else 0.0
    idx += 3

    # Potions (8)
    for p in range(MAX_POTION_SLOTS):
        pot = state.potions[p]
        if pot == POTION_NONE:
            vec[idx] = 1.0
        else:
            vec[idx + 1 + pot] = 1.0
        idx += 4

    # Encounter one-hot (5)
    if 0 <= state.encounter_id < NUM_ENCOUNTERS:
        vec[idx + state.encounter_id] = 1.0
    idx += NUM_ENCOUNTERS

    # Draw pile counts (32)
    for c in state.draw_pile:
        vec[idx + c] += 0.2
    idx += NUM_CARD_CODES

    # Discard pile counts (32)
    for c in state.discard_pile:
        vec[idx + c] += 0.2
    idx += NUM_CARD_CODES

    # Enemies (3 * 18 = 54)
    stride = 12 + NUM_INTENT_TYPES
    for slot in range(MAX_ENEMIES):
        if slot < len(state.enemies):
            e = state.enemies[slot]
            if e.alive:
                vec[idx] = 1.0
                vec[idx + 1] = e.hp / 140.0
                vec[idx + 2] = e.hp / max(1.0, float(e.max_hp))
                vec[idx + 3] = e.block / 30.0
                vec[idx + 4] = e.strength / 10.0
                vec[idx + 5] = e.vulnerable / 5.0
                vec[idx + 6] = e.ritual / 5.0
                vec[idx + 7] = e.enrage / 5.0
                vec[idx + 8] = 1.0 if e.in_defensive_mode else 0.0
                vec[idx + 9] = e.sharp_hide / 5.0
                vec[idx + 10] = e.mode_shift_remaining / 40.0
                total_dmg = (
                    calc_damage(e.intent_damage, e.strength, state.vulnerable) * e.intent_hits
                    if e.intent_hits > 0
                    else 0
                )
                vec[idx + 11] = total_dmg / 30.0
                if 0 <= e.intent_type < NUM_INTENT_TYPES:
                    vec[idx + 12 + e.intent_type] = 1.0
        idx += stride

    return hand_codes, vec
