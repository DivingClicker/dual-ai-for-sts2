"""Potions and relics definitions for Toy Spire."""
from __future__ import annotations

# Potion IDs (-1 = empty slot)
POTION_NONE = -1
POTION_FIRE = 0      # 20 dmg to target
POTION_BLOCK = 1     # 12 block
POTION_STRENGTH = 2  # +2 permanent Strength
NUM_POTION_TYPES = 3

POTION_NAMES = ("Fire Potion", "Block Potion", "Strength Potion")
POTION_TARGETED = (True, False, False)

# Relic bitmask / IDs
RELIC_BURNING_BLOOD = 0  # Heal 6 HP on combat win
RELIC_VAJRA = 1          # +1 Strength at combat start
RELIC_LANTERN = 2        # +1 Energy on Turn 1
NUM_RELICS = 3

RELIC_NAMES = ("Burning Blood", "Vajra", "Lantern")
POOL_RELICS = (RELIC_VAJRA, RELIC_LANTERN)
