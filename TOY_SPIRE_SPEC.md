# Toy Spire v0.1 — Minimal Sandbox Specification

Design principle: Small enough to code cleanly in 1 day, deep enough to expose **sequencing bugs**, **draw-order variance**, **HP-vs-energy trade-offs**, and **Boss gear-checks**.

## 1. Player Base Stats & Starter Deck

* **Max HP:** 70 | **Base Energy:** 3 | **Base Draw:** 5 | **Max Hand Size:** 10 | **Max Potion Slots:** 2
* **Starter Relic:** `Burning Blood` (heal 6 HP upon winning combat, capped at Max HP).
* **Starter Deck (10 cards):** `5x Strike`, `4x Defend`, `1x Bash`.

## 2. Card Pool (16 Distinct Cards)

Upgraded values in brackets `[+]`. Damage formula: `floor((base + Strength) * (1.5 if Vulnerable else 1.0))`.

| ID | Card | Type | Cost | Effect | Why It Exists (AI Test) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 0 | `Strike` | Attack | 1 | 6 `[9]` dmg | Baseline filler / deck bloat |
| 1 | `Defend` | Skill | 1 | 5 `[8]` block | Baseline defense |
| 2 | `Bash` | Attack | 2 | 8 `[10]` dmg, apply 2 `[3]` Vulnerable | **Ordering trap:** must precede attacks |
| 3 | `Pommel Strike` | Attack | 1 | 9 `[10]` dmg, draw 1 `[2]` | Cycle + frontload |
| 4 | `Twin Strike` | Attack | 1 | 5x2 `[7x2]` dmg | Strength multiplier payoff |
| 5 | `Cleave` | Attack | 1 | 8 `[11]` dmg to ALL enemies | Multi-target AoE check |
| 6 | `Shrug It Off` | Skill | 1 | 8 `[11]` block, draw 1 | Efficient block + cycle |
| 7 | `Iron Wave` | Attack | 1 | 5 `[7]` dmg, 5 `[7]` block | Hybrid tempo |
| 8 | `Flex` | Skill | 0 | +3 `[+5]` Strength this turn only | **Ordering trap:** must precede attacks |
| 9 | `Inflame` | Power | 1 | +2 `[+3]` permanent Strength (exhausts) | Boss scaling |
| 10 | `Double Tap` | Skill | 1 | Next 1 `[2]` Attack played this turn plays twice | **Sloppy-play trap:** fatal if wasted at turn end |
| 11 | `Heavy Blade` | Attack | 2 | 14 dmg, Strength applies 3x `[5x]` | Scaling burst payoff |
| 12 | `Body Slam` | Attack | 1 `[0]` | Deal dmg equal to current Block | **Ordering trap:** must play Block first |
| 13 | `Battle Trance` | Skill | 0 | Draw 3 `[4]` cards; cannot draw more this turn | **Draw-order trap:** must play after other draw |
| 14 | `Seeing Red` | Skill | 1 `[0]` | Gain 2 Energy, Exhaust | Energy spike |
| 15 | `Bloodletting` | Skill | 0 | Lose 3 HP, gain 2 `[3]` Energy | **Shadow-price probe:** tests `w_hp` sensitivity |

## 3. Potions & Extra Relics

* **Potions:** `Fire Potion` (20 dmg to target), `Block Potion` (12 block), `Strength Potion` (+2 permanent Strength).
* **Pool Relics (Elite/Shop):** `Vajra` (+1 Strength at combat start), `Lantern` (+1 Energy on Turn 1).

## 4. Enemies (5 Constrained-Markov State Machines)

Intents are revealed at start of player turn; future intents follow constrained RNG:

1. **Cultist (Normal, 48 HP):**
   * T1: `Incantation` (+3 Ritual, gains +3 Str at end of each enemy turn).
   * T2+: `Dark Strike` (6 dmg + Str). *(Speed check)*
2. **Jaw Worm (Normal, 42 HP):**
   * T1: `Chomp` (11 dmg).
   * T2+: 45% `Bellow` (+3 Str, 6 blk; no 2x in a row), 30% `Thrash` (7 dmg, 5 blk; max 2x in a row), 25% `Chomp` (11 dmg; no 2x in a row). *(Stochastic intent check)*
3. **Two Louses (Normal, 2x enemies, 15 HP each):**
   * Each Louse independently chooses: 75% `Bite` (6 dmg), 25% `Grow` (+3 Str; no 2x in a row). *(AoE & target-focus check)*
4. **Gremlin Nob (Elite, 76 HP):**
   * T1: `Bellow` (applies `Enrage`: gains +2 Str whenever player plays a Skill).
   * T2+: 67% `Rush` (14 dmg), 33% `Skull Bash` (6 dmg + 2 Vulnerable to player; no 2x in a row). *(Punishes naive blocking)*
5. **Mini Guardian (Floor 10 Boss, 140 HP):**
   * Starts in **Offensive Mode** (Threshold = 30 dmg): cycles `Charging Up` (9 blk) -> `Fierce Bash` (24 dmg) -> `Whirlwind` (5x2 dmg).
   * Whenever cumulative unblocked HP damage in Offensive Mode reaches the current threshold, immediately interrupts intent, gains 16 Block, resets cumulative shift damage to 0, increments next threshold by +10 (`30 -> 40 -> 50 -> ...`), and switches to **Defensive Mode** (`Sharp Hide`: player takes 3 dmg per Attack card played while already in Defensive Mode; the Attack that triggered the shift does not trigger `Sharp Hide`, though a `Double Tap` replay occurring after the shift does). Multi-hit attacks check Mode Shift per hit (remaining hits strike the 16 Block).
   * Defensive Mode lasts 2 turns (`Roll Attack` 8 dmg -> `Twin Slam` 6x2 dmg), then returns to Offensive Mode at the start of the cycle (`Charging Up`). *(Tests damage pacing & mode-shift timing)*

### 4.1 Status & Timing Rules (Exact)
* **Vulnerable:** Multiplies incoming attack damage by `1.5x` (`floor`). Decrements by 1 at end of round (after all enemies act), except debuffs applied by enemies on that same round have a `just_applied` flag and skip their first decrement (so `Skull Bash`'s 2 Vulnerable lasts 2 full enemy turns).
* **Flex (`temp_str_down`):** Grants `+3 [+5]` Strength immediately and adds `+3 [+5]` to `temp_str_down`; at end of player turn, Strength decreases by `temp_str_down` and `temp_str_down` resets to 0 (multiple `Flex` stack).
* **Double Tap:** Adds `1 [2]` to `double_tap_charges` (stacks if played multiple times). When an Attack is played while `double_tap_charges > 0`, decrement charges by 1 and immediately execute the Attack a second time (costs 0 energy; if the original single target died on the first execution, redirect to a random living enemy; if all enemies are dead, combat ends immediately). Charges reset to 0 at end of player turn.
* **Bloodletting:** Direct HP loss of 3 (bypasses Block); can kill the player if HP <= 3.
* **Battle Trance:** Draws 3 `[4]` cards, then sets `no_draw = True` for the remainder of the player turn (subsequent draw effects draw 0 cards; `Battle Trance` itself can still be played when `no_draw = True` for 0 draw).
* **Gremlin Nob `Enrage`:** Only active after Nob executes T1 `Bellow` (so T1 Skills do not trigger Enrage). Any Skill card played while Nob is alive with `Enrage` grants Nob `+2` Strength before the card's effect resolves. Powers (`Inflame`) and Potions do not trigger Enrage.

## 5. 10-Floor Act Structure & Macro Rules

* **Map:** Fixed 10-floor graph with 2 branching points:
  * **F1:** Normal (`Cultist` / `Jaw Worm`)
  * **F2:** Normal (`Cultist` / `Jaw Worm` / `Two Louses`)
  * **F3:** Normal (`Cultist` / `Jaw Worm` / `Two Louses`) -> **Branch 1** into F4–F6:
    * **Path A (Aggressive):** F4 Normal -> F5 Elite (`Gremlin Nob`) -> F6 Campfire
    * **Path B (Safe):** F4 Shop -> F5 Normal -> F6 Campfire
  * **F7:** Normal -> **Branch 2** into F8:
    * **Path A:** F8 Elite (`Gremlin Nob`)
    * **Path B:** F8 Shop
  * **F9:** Campfire
  * **F10:** Boss (`Mini Guardian`)
* **Card Rewards:** 3 distinct cards from IDs `3..15`, plus `Skip`.
* **Potion Drop Odds (STS2-accurate pity):** Starts at 40%. After combat: `-10%` if dropped, `+10%` if not dropped. Elite adds `+12.5%` effective chance for that roll only.
* **Gold & Shop:** Normal `15g`, Elite `40g`. Shop stocks 3 random cards (`50g` each), 1 potion (`50g`), 1 card removal (`75g`).
* **Campfire:** `Rest` (heal 30% Max HP) OR `Smith` (upgrade 1 unupgraded card).