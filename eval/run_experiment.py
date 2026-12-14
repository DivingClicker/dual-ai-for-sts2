"""End-to-End Async EM Training Loop, Baselines, and Diagnostic Dashboard.

Run:
    python -m eval.run_experiment --mode smoke   # < 2 min CPU verification gate
    python -m eval.run_experiment --mode full    # Full multi-iteration experiment
"""
from __future__ import annotations

import argparse
import time
import numpy as np
import torch

from env import (
    BASE_MAX_HP,
    MAX_POTION_SLOTS,
    NUM_COMBAT_ACTIONS,
    NUM_ENCOUNTERS,
    NUM_POTION_TYPES,
    PHASE_COMBAT,
    POTION_NONE,
    RELIC_BURNING_BLOOD,
    RELIC_LANTERN,
    RELIC_VAJRA,
    RunEnv,
)
from agents.baseline.flat_ppo import FlatE2EPolicyNet, FlatE2EPPOTrainer, FlatPPOConfig
from agents.combat.policy import CombatPolicyNet
from agents.combat.ppo import (
    CombatPPOConfig,
    CombatPPOTrainer,
    generate_diverse_deck,
    sample_shadow_price,
)
from agents.macro.policy import MacroPolicy, train_macro_with_surrogate
from agents.surrogate.model import (
    SurrogateModel,
    collect_surrogate_dataset,
    evaluate_combat_mc,
    train_surrogate,
)
from eval.metrics import (
    DiagnosticReport,
    DualAIAgent,
    FlatAIAgent,
    evaluate_agent,
    measure_bloodletting_responsiveness,
)


from env.run_env import starting_hp_for


def _sample_surrogate_scenarios(
    decks: list[list[int]],
    num_scenarios: int,
    rng: np.random.Generator,
    ascension: int = 0,
) -> list[tuple[list[int], int, int, int, list[int], int, object]]:
    _, max_hp = starting_hp_for(ascension)
    scenarios = []
    for _ in range(num_scenarios):
        deck = decks[int(rng.integers(0, len(decks)))].copy()
        enc_id = int(rng.integers(0, NUM_ENCOUNTERS))
        hp = int(rng.integers(max(18, int(max_hp * 0.35)), max_hp + 1))
        potions = [POTION_NONE] * MAX_POTION_SLOTS
        for slot in range(MAX_POTION_SLOTS):
            if float(rng.random()) < 0.35:
                potions[slot] = int(rng.integers(0, NUM_POTION_TYPES))
        relic_mask = 1 << RELIC_BURNING_BLOOD
        if float(rng.random()) < 0.30:
            relic_mask |= 1 << RELIC_VAJRA
        if float(rng.random()) < 0.30:
            relic_mask |= 1 << RELIC_LANTERN
        sp = sample_shadow_price(rng)
        scenarios.append((deck, relic_mask, hp, max_hp, potions, enc_id, sp))
    return scenarios


def _collect_macro_real_rollouts_and_gap(
    combat_policy: CombatPolicyNet,
    surrogate: SurrogateModel,
    macro_policy: MacroPolicy,
    num_runs: int,
    k_verify: int,
    rng: np.random.Generator,
    ascension: int = 0,
) -> tuple[list[list[int]], float, int]:
    """Phase 3: Run pi_macro on REAL pi_combat, collect drafted decks, and log Surrogate Exploitation Gap."""
    agent = DualAIAgent(combat_policy, surrogate, macro_policy, use_solver=False)
    drafted_decks: list[list[int]] = []
    gaps_win: list[float] = []
    mask = np.zeros(NUM_COMBAT_ACTIONS, dtype=np.bool_)
    total_steps = 0

    for _ in range(num_runs):
        env = RunEnv(rng, ascension=ascension)
        state = env.reset()
        agent.reset_run()
        steps = 0
        while not state.done and steps < 1000:
            env.action_mask(mask)
            if state.phase == PHASE_COMBAT and state.combat is not None and state.combat.turn == 1 and state.floor in (5, 8, 10):
                # Measure surrogate exploitation gap on high-stakes fights
                sp = macro_policy.choose_shadow_price(state, surrogate)
                pred = surrogate.predict_one(
                    state.deck, state.relic_mask, state.hp, state.max_hp,
                    state.potions, state.combat.encounter_id, sp
                )
                real_tel, vsteps = evaluate_combat_mc(
                    combat_policy, state.deck, state.relic_mask, state.hp, state.max_hp,
                    state.potions, state.combat.encounter_id, sp, k_seeds=k_verify, rng=rng,
                    ascension=ascension,
                )
                total_steps += vsteps
                gaps_win.append(abs(pred.win_prob - real_tel.win_prob))
            act = agent.select_action(state, mask, rng)
            if state.phase == PHASE_COMBAT:
                total_steps += 1
            state, _, _, _ = env.step(act)
            steps += 1
        drafted_decks.append(state.deck.copy())

    mean_gap = float(np.mean(gaps_win)) if gaps_win else 0.0
    return drafted_decks, mean_gap, total_steps


def print_dashboard(reports: list[DiagnosticReport]) -> None:
    print("\n" + "=" * 116)
    print("TOY SPIRE DIAGNOSTIC DASHBOARD (EXPERIMENTS_PROTOCOL.md)")
    print("=" * 116)
    header = (
        f"{'Model':<22} | {'Win%':>6} | {'AvgFlr':>6} | {'MissLeth%':>9} | "
        f"{'OrdErr/100':>10} | {'HiWinHP':>7} | {'WinHP':>6} | {'Steps':>8} | {'Time(s)':>7}"
    )
    print(header)
    print("-" * 116)
    for r in reports:
        print(
            f"{r.name:<22} | {r.win_rate_pct:6.1f} | {r.avg_floor:6.2f} | "
            f"{r.missed_lethal_rate_pct:9.2f} | {r.strict_ordering_err_per_100:10.2f} | "
            f"{r.high_win_redundant_hp_loss:7.2f} | {r.winning_run_normal_hp_loss:6.2f} | "
            f"{r.training_combat_steps:8d} | {r.wall_time_sec:7.1f}"
        )
    print("=" * 116)
    for r in reports:
        if r.bloodletting_p_low_whp is not None and r.bloodletting_p_high_whp is not None:
            print(
                f"Shadow-Price Probe ({r.name}): "
                f"P(Bloodletting | w_hp=0.01)={r.bloodletting_p_low_whp:.3f} -> (w_hp=0.20)={r.bloodletting_p_high_whp:.3f} | "
                f"P(BlockPot | w_hp=0.01)={r.potion_p_low_whp:.3f} -> (w_hp=0.20)={r.potion_p_high_whp:.3f}"
            )


def run_experiment(mode: str = "smoke", seed: int = 42, ascension: int = 0) -> list[DiagnosticReport]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    if mode == "smoke":
        # Fast CPU smoke test (< 2 minutes total!)
        warmup_decks_n = 500
        phase0_updates = 32
        combat_steps_per_upd = 1024
        em_iters = 2
        surrogate_scenarios = 180
        k_mc = 8
        macro_episodes = 250
        phase3_runs = 20
        phase3_k_verify = 6
        phase3_retrain_updates = 10
        eval_runs = 150
    elif mode == "medium":
        warmup_decks_n = 1200
        phase0_updates = 50
        combat_steps_per_upd = 2048
        em_iters = 3
        surrogate_scenarios = 240
        k_mc = 8
        macro_episodes = 400
        phase3_runs = 25
        phase3_k_verify = 6
        phase3_retrain_updates = 15
        eval_runs = 200
    else:  # full
        warmup_decks_n = 5000
        phase0_updates = 80
        combat_steps_per_upd = 2048
        em_iters = 5
        surrogate_scenarios = 400
        k_mc = 16
        macro_episodes = 500
        phase3_runs = 50
        phase3_k_verify = 8
        phase3_retrain_updates = 20
        eval_runs = 500

    print(f"=== Running Toy Spire Experiment (mode={mode}, ascension=A{ascension}, seed={seed}) ===")
    t_dual_start = time.perf_counter()

    # --- Phase 0: Warmup Combat AI on diverse random decks ---
    print(f"\n[Phase 0] Generating {warmup_decks_n} diverse decks & warming up pi_combat (A{ascension})...")
    warmup_decks = [generate_diverse_deck(rng) for _ in range(warmup_decks_n)]
    combat_policy = CombatPolicyNet()
    combat_trainer = CombatPPOTrainer(
        combat_policy,
        config=CombatPPOConfig(steps_per_update=combat_steps_per_upd),
        seed=seed + 1,
        ascension=ascension,
    )
    p0_stats = combat_trainer.train_updates(phase0_updates, deck_pool=warmup_decks, verbose=True)
    p_low, p_high, pot_low, pot_high = measure_bloodletting_responsiveness(combat_policy)
    print(
        f"[Phase 0 Done] win_rate={p0_stats['win_rate']:.3f}, "
        f"Bloodletting P(low->high)={p_low:.3f}->{p_high:.3f}, "
        f"BlockPot P(low->high)={pot_low:.3f}->{pot_high:.3f}"
    )

    surrogate = SurrogateModel()
    macro_policy = MacroPolicy()
    total_dual_combat_steps = combat_trainer.total_combat_steps
    macro_decks: list[list[int]] = []

    # --- Async EM Outer Loop (Phases 1-3) ---
    for it in range(em_iters):
        print(f"\n--- Async EM Iteration {it + 1}/{em_iters} (A{ascension}) ---")
        # Phase 1: Surrogate Distillation
        pool_for_surr = (macro_decks + warmup_decks[:250]) if macro_decks else warmup_decks
        scenarios = _sample_surrogate_scenarios(pool_for_surr, surrogate_scenarios, rng, ascension=ascension)
        samples, mc_steps = collect_surrogate_dataset(
            combat_policy, scenarios, k_seeds=k_mc, rng=rng, ascension=ascension
        )
        total_dual_combat_steps += mc_steps
        s_stats = train_surrogate(surrogate, samples, epochs=30, seed=seed + 100 + it)
        print(
            f"[Phase 1 Surrogate] samples={len(samples)} win_mae={s_stats['win_mae']:.3f} "
            f"hp_mae={s_stats['hp_mae']:.2f} (mc_steps={mc_steps})"
        )

        # Phase 2: Macro Optimization (frozen pi_combat & M_eval)
        m_stats = train_macro_with_surrogate(
            macro_policy, surrogate, num_episodes=macro_episodes, seed=seed + 200 + it, ascension=ascension
        )
        print(f"[Phase 2 Macro] surrogate_win_rate={m_stats['surrogate_win_rate']:.3f}")

        # Phase 3: Real Verification & Diversity Injection
        new_macro_decks, exp_gap, v_steps = _collect_macro_real_rollouts_and_gap(
            combat_policy, surrogate, macro_policy,
            num_runs=phase3_runs, k_verify=phase3_k_verify, rng=rng, ascension=ascension
        )
        total_dual_combat_steps += v_steps
        macro_decks.extend(new_macro_decks)
        macro_decks = macro_decks[-400:]
        print(
            f"[Phase 3 Verify] Surrogate Exploitation Gap (|M_eval - real| win_prob) = {exp_gap:.3f}"
        )

        # Retrain pi_combat on 70% Macro-drafted decks + 30% mutated/archetype decks
        steps_before = combat_trainer.total_combat_steps
        p3_stats = combat_trainer.train_updates(
            phase3_retrain_updates,
            deck_pool=warmup_decks,
            macro_deck_pool=macro_decks,
            verbose=False,
        )
        total_dual_combat_steps += (combat_trainer.total_combat_steps - steps_before)
        print(f"[Phase 3 Retrain] combat_win_rate={p3_stats['win_rate']:.3f}")

    t_dual = time.perf_counter() - t_dual_start

    # Match combat-step budget fairly for Baselines!
    baseline_updates = max(6, int(round(total_dual_combat_steps / max(1, combat_steps_per_upd))))
    print(f"\n[Baselines] Training Flat E2E PPO baselines for {baseline_updates} updates (~matched combat steps, A{ascension})...")

    # 1. Baseline (Flat E2E Sparse PPO)
    t_b0 = time.perf_counter()
    flat_sparse_net = FlatE2EPolicyNet()
    flat_sparse_trainer = FlatE2EPPOTrainer(
        flat_sparse_net,
        config=FlatPPOConfig(steps_per_update=combat_steps_per_upd, fixed_hp_shaping=0.0),
        seed=seed + 300,
        ascension=ascension,
    )
    flat_sparse_trainer.train_updates(baseline_updates, verbose=True)
    t_sparse = time.perf_counter() - t_b0

    # 2. Baseline-Shaped (Flat E2E PPO + Fixed Dense HP Shaping)
    t_b1 = time.perf_counter()
    flat_shaped_net = FlatE2EPolicyNet()
    flat_shaped_trainer = FlatE2EPPOTrainer(
        flat_shaped_net,
        config=FlatPPOConfig(steps_per_update=combat_steps_per_upd, fixed_hp_shaping=0.015),
        seed=seed + 400,
        ascension=ascension,
    )
    flat_shaped_trainer.train_updates(baseline_updates, verbose=True)
    t_shaped = time.perf_counter() - t_b1

    # --- Fixed-seed Evaluation across all 4 models ---
    print(f"\n[Eval] Evaluating all 4 models over {eval_runs} fixed-seed full runs (A{ascension})...")
    reports = [
        evaluate_agent(
            "Baseline (Sparse PPO)",
            FlatAIAgent(flat_sparse_net),
            num_runs=eval_runs,
            surrogate_ref=surrogate,
            training_combat_steps=flat_sparse_trainer.total_combat_steps,
            wall_time_sec=t_sparse,
            ascension=ascension,
        ),
        evaluate_agent(
            "Baseline-Shaped PPO",
            FlatAIAgent(flat_shaped_net),
            num_runs=eval_runs,
            surrogate_ref=surrogate,
            training_combat_steps=flat_shaped_trainer.total_combat_steps,
            wall_time_sec=t_shaped,
            ascension=ascension,
        ),
        evaluate_agent(
            "Ours-Lite (Dual-AI)",
            DualAIAgent(combat_policy, surrogate, macro_policy, use_solver=False),
            num_runs=eval_runs,
            surrogate_ref=surrogate,
            training_combat_steps=total_dual_combat_steps,
            wall_time_sec=t_dual,
            ascension=ascension,
        ),
        evaluate_agent(
            "Ours-Full (+Solver)",
            DualAIAgent(combat_policy, surrogate, macro_policy, use_solver=True),
            num_runs=eval_runs,
            surrogate_ref=surrogate,
            training_combat_steps=total_dual_combat_steps,
            wall_time_sec=t_dual,
            ascension=ascension,
        ),
    ]
    print_dashboard(reports)
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description="Toy Spire Dual-AI vs Flat PPO Experiment")
    parser.add_argument("--mode", choices=("smoke", "medium", "full"), default="smoke")
    parser.add_argument("--ascension", type=int, default=0, help="Ascension difficulty level (0..10)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_experiment(mode=args.mode, seed=args.seed, ascension=args.ascension)


if __name__ == "__main__":
    main()
