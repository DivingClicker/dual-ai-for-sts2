# Experiment Protocol — Async EM Loop & Sloppy-Play Diagnostics

## 1. Models to Compare

1. **Baseline (Flat E2E PPO):** Single policy network playing both Macro and Combat steps. Sparse terminal reward only (`+1` win Floor 10, `-1` death).
2. **Baseline-Shaped (Flat E2E PPO + Fixed Dense HP Shaping):** Same flat architecture with a fixed per-combat HP-loss shaping penalty (`w_hp = 0.03`), isolating adaptive Shadow Prices + Hierarchical Surrogate from mere reward densification.
3. **Ours-Lite (Dual-AI + Surrogate):**
   * **Combat AI (`pi_combat`):** Trained with PPO on single encounters conditioned on `ShadowPrice(w_hp, w_pot, w_risk)`.
   * **Surrogate (`M_eval`):** Lightweight MLP taking `(deck_32_counts, relics, hp, potions, encounter_id, shadow_price)` (32 card variants = 16 cards x unupgraded/upgraded) -> predicts `CombatTelemetry(win_prob, mean_hp_loss, p90_hp_loss, mean_pot_used)`.
   * **Macro AI (`pi_macro`):** Evaluates candidate drafts/paths/shops/upgrades by querying `M_eval` across upcoming encounters (especially Elite & Boss), and outputs `ShadowPrice` per combat based on current HP, potions & remaining Campfires.
4. **Ours-Full:** `Ours-Lite` + 1-turn deterministic lethal short-circuit solver (depth-limited branch-and-bound on current hand & energy; short-circuits unconditionally on zero-potion zero-self-damage lethals, and optionally uses potions/`Bloodletting` when shadow-price-justified).

> **Fairness Protocol:** Report total combat steps and wall-clock time for every model, and evaluate all models on identical fixed-seed full runs.

## 2. Async EM Training Loop (Anti-Collapse Schedule)

To prevent GAN-like mode collapse and non-stationarity, strictly alternate frozen phases:

* **Phase 0 (Warmup):** Generate 5,000 random valid decks (size 10–22) across diverse archetypes (Strength, Block/Body Slam, Cycle/Energy). Train `pi_combat` across randomized `ShadowPrice` vectors until win rate on random decks stabilizes.
* **Phase 1 (Surrogate Distillation):** Freeze `pi_combat`. Roll out `K=16` Monte Carlo seeds per `(deck, encounter)` pair to fit `M_eval` via MSE + BCE loss.
* **Phase 2 (Macro Optimization):** Freeze `pi_combat` and `M_eval`. Train `pi_macro` on full 10-floor runs (querying `M_eval` for drafting features and lookahead).
* **Phase 3 (Real Verification & Diversity Injection — GAN Discriminator Patch):**
  * Take actual decks drafted by `pi_macro` and run them through the REAL `pi_combat`.
  * Log **Surrogate Exploitation Gap**: `|M_eval_pred - real_rollout|`.
  * Retrain `pi_combat` on a mixed deck pool: **70% Macro-drafted decks + 30% mutated/archetype-injected decks** (prevents "mutual blame" deadlock on high-skill synergies like `Body Slam` or `Double Tap`).
  * Repeat Phases 1–3 for `N=5` outer EM iterations.

## 3. Core Diagnostic Metrics (Measuring "Rough Micro-Play")

Evaluate all models over 500 fixed-seed full runs and report:

1. **Overall Act Win Rate (%)**
2. **Missed Lethal Rate (%):** Fraction of combat turns where a strictly dominant deterministic 1-turn lethal sequence existed in hand (using current hand & energy only, zero potions, zero `Bloodletting` self-damage, and no draw-RNG dependence), yet the AI ended the turn without killing all enemies.
3. **Strict Ordering Error Rate (%):** Count per 100 turns of strictly dominated sequences:
   * Playing an Attack before `Bash` or `Flex` when both are played in the same turn.
   * Playing `Body Slam` before a Block card played in the same turn.
   * Ending the turn with an unconsumed `Double Tap` buff while an Attack was played earlier in the same turn.
4. **High-Win-Rate Redundant HP Loss:** Average HP lost per normal combat specifically in runs where predicted win probability exceeds 90% (directly tests whether the flat sparse-reward gradient saturation bug is fixed).
5. **Shadow-Price Responsiveness (Sanity Check):** On identical `Bloodletting` hands, verify `P(play Bloodletting | w_hp=0.20)` is significantly lower than `P(play Bloodletting | w_hp=0.01)`.