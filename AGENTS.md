# AGENTS.md — Toy Spire Dual-AI Architecture Contract

## 1. Project Goal

Verify whether a **Hierarchical Dual-AI + Surrogate Evaluation** architecture (Macro AI <-> Surrogate Evaluator <-> Shadow-Price-Conditioned Combat AI) outperforms a flat **End-to-End Sparse-Reward PPO** baseline on micro-play precision (fewer missed lethals, fewer ordering mistakes, less redundant HP loss in high-win-rate runs).

## 2. Tech Stack & Coding Rules

* **Language:** Python 3.11+
* **Dependencies:** `numpy`, `torch`, `pytest` only. No heavy RL frameworks (write clean, transparent PPO & replay buffers so gradients and advantage estimates are inspectable).
* **Performance:** All environment states MUST use `@dataclass(slots=True)` and support fast `clone()` for deterministic rollouts and micro-search. Target throughput: at least 3,000 combat steps/sec per CPU core.
* **Determinism:** Every environment instance MUST take an explicit `rng: np.random.Generator` (never use global `random` or `np.random` state).
* **Strict Separation:** `env/` MUST have zero imports from `torch` or `agents/`.

## 3. Core Cross-Module Data Contracts (DO NOT ALTER WITHOUT UPDATING ALL MODULES)

### 3.1 Shadow Price Vector (`Macro -> Combat`)

Macro AI communicates resource urgency to Combat AI via a 3-float vector:

```python
@dataclass(slots=True)
class ShadowPrice:
    w_hp: float      # Penalty weight per HP lost, range [0.005, 0.25]
    w_pot: float     # Penalty weight per potion consumed, range [0.05, 0.50]
    w_risk: float    # Death penalty weight (tail-risk aversion), range [1.0, 10.0]
```

Combat terminal reward MUST strictly follow:
`effective_hp_loss = max(0, min(max_hp, hp_start + post_combat_heal) - hp_end)` (where `post_combat_heal = 6` if alive with `Burning Blood` else `0`; if dead, `effective_hp_loss = hp_start`), and
`R_combat = -w_hp * effective_hp_loss - w_pot * potions_used - w_risk * float(is_dead)`.

### 3.2 Combat Telemetry (`Combat / Surrogate -> Macro`)

Both real combat rollouts and the Surrogate model `M_eval` return the exact same distribution summary:

```python
@dataclass(slots=True)
class CombatTelemetry:
    win_prob: float       # Estimated win probability in [0, 1]
    mean_hp_loss: float   # Expected HP lost given survival (or overall)
    p90_hp_loss: float    # 90th-percentile worst-case HP loss (bad-draw tail risk)
    mean_pot_used: float  # Expected potions consumed
```

### 3.3 Action Space Encoding

* **Combat Actions (Discrete, size = 37):**
  * `0..29`: Play hand card index `i` (`0..9`) targeting enemy slot `e` (`0..2`), encoded as `i * 3 + e` (for untargeted/AoE cards, only `e=0` is valid).
  * `30..35`: Use potion slot `p` (`0..1`) targeting enemy slot `e` (`0..2`), encoded as `30 + p * 3 + e`.
  * `36`: End Turn.
  * Illegal actions MUST be masked via a boolean `action_mask` of shape `(37,)`.
* **Macro Actions:** Handled via per-node legal masks (Card reward: pick 0/1/2 or Skip; Campfire: Rest or Upgrade card; Shop: Buy card/potion/remove or Leave; Map: choose next node).

## 4. Agent Worktree Split & Verification Gates

When working in parallel worktrees:

* **Worktree A (`env/` + `tests/`):** Implement `TOY_SPIRE_SPEC.md`. Gate: `pytest tests/test_env_rules.py` passes 100% including edge cases (`Double Tap`, `Body Slam`, `Battle Trance`, `Gremlin Nob` Enrage, `Mini Guardian` Mode Shift).
* **Worktree B (`agents/combat/` + `agents/solver/`):** Implement Shadow-Price-Conditioned Combat PPO + optional 1-turn deterministic lethal short-circuit solver. Gate: Combat AI clearly uses `Bloodletting` less when `w_hp` is high than when `w_hp` is low.
* **Worktree C (`agents/surrogate/` + `agents/macro/` + `eval/`):** Implement `M_eval`, Macro policy, async EM training loop, and diagnostic dashboard from `EXPERIMENTS_PROTOCOL.md`. Gate: End-to-end 1-epoch smoke test finishes in under 2 minutes on CPU.