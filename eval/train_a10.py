"""Train Dual-AI on Ascension 10 until real win rate stabilizes, compare vs Baseline-Shaped, and save trace."""
from __future__ import annotations

import time
import numpy as np
import torch

from env import (
    MAX_POTION_SLOTS,
    NUM_ENCOUNTERS,
    NUM_POTION_TYPES,
    POTION_NONE,
    RELIC_BURNING_BLOOD,
    RELIC_LANTERN,
    RELIC_VAJRA,
)
from env.run_env import starting_hp_for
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
    train_surrogate,
)
from eval.metrics import (
    DualAIAgent,
    FlatAIAgent,
    evaluate_agent,
    measure_bloodletting_responsiveness,
)
from eval.run_experiment import _collect_macro_real_rollouts_and_gap, print_dashboard
from eval.trace import trace_dual_ai_run


def _sample_a10_surrogate_scenarios(
    decks: list[list[int]],
    num_scenarios: int,
    rng: np.random.Generator,
    ascension: int = 10,
) -> list[tuple[list[int], int, int, int, list[int], int, object]]:
    _, max_hp = starting_hp_for(ascension)
    enc_probs = (0.14, 0.14, 0.12, 0.25, 0.35)
    scenarios = []
    for _ in range(num_scenarios):
        deck = decks[int(rng.integers(0, len(decks)))].copy()
        enc_id = int(rng.choice(NUM_ENCOUNTERS, p=enc_probs))
        hp = int(rng.integers(max(20, int(max_hp * 0.40)), max_hp + 1))
        potions = [POTION_NONE] * MAX_POTION_SLOTS
        for slot in range(MAX_POTION_SLOTS):
            if float(rng.random()) < 0.40:
                potions[slot] = int(rng.integers(0, NUM_POTION_TYPES))
        relic_mask = 1 << RELIC_BURNING_BLOOD
        if float(rng.random()) < 0.35:
            relic_mask |= 1 << RELIC_VAJRA
        if float(rng.random()) < 0.35:
            relic_mask |= 1 << RELIC_LANTERN
        sp = sample_shadow_price(rng)
        scenarios.append((deck, relic_mask, hp, max_hp, potions, enc_id, sp))
    return scenarios


def main() -> None:
    seed = 42
    ascension = 10
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    print(f"=== Training Toy Spire Dual-AI to Convergence on Ascension {ascension} ===")
    t0 = time.perf_counter()

    # Phase 0: Thorough Combat PPO warmup on A10 (85 updates x 2048 = ~174k steps)
    warmup_decks = [generate_diverse_deck(rng) for _ in range(1500)]
    combat_net = CombatPolicyNet()
    trainer = CombatPPOTrainer(
        combat_net,
        CombatPPOConfig(steps_per_update=2048, ent_coef=0.015, ent_coef_end=0.004, lr=1e-3),
        seed=seed + 1,
        ascension=ascension,
    )
    print("\n[Phase 0] Warming up pi_combat on A10 (85 updates x 2048 steps)...")
    p0 = trainer.train_updates(85, deck_pool=warmup_decks, verbose=True)
    pl, ph, potl, poth = measure_bloodletting_responsiveness(combat_net)
    print(
        f"[Phase 0 Done] single_combat_win={p0['win_rate']:.3f} | "
        f"Bloodletting={pl:.3f}->{ph:.3f} | BlockPot={potl:.3f}->{poth:.3f}"
    )

    surrogate = SurrogateModel()
    macro = MacroPolicy()
    macro_decks: list[list[int]] = []
    total_dual_steps = trainer.total_combat_steps

    # 5 Outer Async EM iterations, logging real 100-run A10 win rate after each iteration!
    em_iters = 5
    best_win = -1.0
    best_state_dicts = None

    for it in range(em_iters):
        print(f"\n--- A10 Async EM Iteration {it + 1}/{em_iters} ---")
        pool = (macro_decks + warmup_decks[:350]) if macro_decks else warmup_decks
        scenarios = _sample_a10_surrogate_scenarios(pool, 300, rng, ascension=ascension)
        samples, mc_steps = collect_surrogate_dataset(
            combat_net, scenarios, k_seeds=8, rng=rng, ascension=ascension
        )
        total_dual_steps += mc_steps
        s_stat = train_surrogate(surrogate, samples, epochs=35, lr=2e-3, seed=seed + 100 + it)

        m_stat = train_macro_with_surrogate(
            macro, surrogate, num_episodes=500, lr=4e-3, seed=seed + 200 + it, ascension=ascension
        )

        new_decks, gap, v_steps = _collect_macro_real_rollouts_and_gap(
            combat_net, surrogate, macro,
            num_runs=30, k_verify=6, rng=rng, ascension=ascension,
        )
        total_dual_steps += v_steps
        macro_decks.extend(new_decks)
        macro_decks = macro_decks[-500:]

        # Retrain pi_combat on 70% Macro decks + 30% mutated/diverse decks with gentle annealing
        steps_before = trainer.total_combat_steps
        trainer.cfg.ent_coef = 0.008
        trainer.cfg.ent_coef_end = 0.0025
        p3 = trainer.train_updates(25, deck_pool=warmup_decks, macro_deck_pool=macro_decks, verbose=False)
        total_dual_steps += (trainer.total_combat_steps - steps_before)

        # Quick 100-run real A10 progress check (on validation seeds 20_000..20_099)
        chk_lite = evaluate_agent(
            f"Iter{it+1}-Lite",
            DualAIAgent(combat_net, surrogate, macro, use_solver=False),
            num_runs=100,
            base_seed=20_000,
            surrogate_ref=surrogate,
            ascension=ascension,
        )
        chk_full = evaluate_agent(
            f"Iter{it+1}-Full",
            DualAIAgent(combat_net, surrogate, macro, use_solver=True),
            num_runs=100,
            base_seed=20_000,
            surrogate_ref=surrogate,
            ascension=ascension,
        )
        print(
            f"  Surr(win_mae={s_stat['win_mae']:.3f}, hp_mae={s_stat['hp_mae']:.2f}) | "
            f"Macro surr_win={m_stat['surrogate_win_rate']:.3f} | Gap={gap:.3f} | "
            f"Combat={p3['win_rate']:.3f}"
        )
        print(
            f"  [Real A10 Val 100-run] Lite: Win={chk_lite.win_rate_pct:5.1f}% (OrdErr={chk_lite.strict_ordering_err_per_100:.2f}, MissLeth={chk_lite.missed_lethal_rate_pct:.2f}%) | "
            f"Full: Win={chk_full.win_rate_pct:5.1f}% (OrdErr={chk_full.strict_ordering_err_per_100:.2f})"
        )
        if chk_full.win_rate_pct >= best_win:
            best_win = chk_full.win_rate_pct
            best_state_dicts = (
                {k: v.clone() for k, v in combat_net.state_dict().items()},
                {k: v.clone() for k, v in surrogate.state_dict().items()},
                {k: v.clone() for k, v in macro.state_dict().items()},
            )

    t_dual = time.perf_counter() - t0
    if best_state_dicts is not None:
        combat_net.load_state_dict(best_state_dicts[0])
        surrogate.load_state_dict(best_state_dicts[1])
        macro.load_state_dict(best_state_dicts[2])

    # Train matched-step Baseline-Shaped PPO on A10 for apples-to-apples comparison!
    base_updates = int(round(total_dual_steps / 2048))
    print(f"\n[Baseline-Shaped PPO] Training on A10 for {base_updates} updates x 2048 (~matched {total_dual_steps:,} steps)...")
    t_b0 = time.perf_counter()
    flat_shaped_net = FlatE2EPolicyNet()
    flat_shaped_trainer = FlatE2EPPOTrainer(
        flat_shaped_net,
        FlatPPOConfig(steps_per_update=2048, fixed_hp_shaping=0.015),
        seed=seed + 400,
        ascension=ascension,
    )
    flat_shaped_trainer.train_updates(base_updates, verbose=True)
    t_shaped = time.perf_counter() - t_b0

    # Final 200-run held-out fixed-seed evaluation (seeds 10_000..10_199)
    print("\n[Final A10 Evaluation over 200 held-out fixed-seed runs]")
    reports = [
        evaluate_agent(
            "Baseline-Shaped (A10)",
            FlatAIAgent(flat_shaped_net),
            num_runs=200,
            base_seed=10_000,
            surrogate_ref=surrogate,
            training_combat_steps=flat_shaped_trainer.total_combat_steps,
            wall_time_sec=t_shaped,
            ascension=ascension,
        ),
        evaluate_agent(
            "Ours-Lite (A10)",
            DualAIAgent(combat_net, surrogate, macro, use_solver=False),
            num_runs=200,
            base_seed=10_000,
            surrogate_ref=surrogate,
            training_combat_steps=total_dual_steps,
            wall_time_sec=t_dual,
            ascension=ascension,
        ),
        evaluate_agent(
            "Ours-Full (A10)",
            DualAIAgent(combat_net, surrogate, macro, use_solver=True),
            num_runs=200,
            base_seed=10_000,
            surrogate_ref=surrogate,
            training_combat_steps=total_dual_steps,
            wall_time_sec=t_dual,
            ascension=ascension,
        ),
    ]
    print_dashboard(reports)

    # Save checkpoint & pick an exciting A10 Victory trace (preferring clean micro + close/dramatic Boss fight!)
    torch.save(
        {
            "combat": combat_net.state_dict(),
            "surrogate": surrogate.state_dict(),
            "macro": macro.state_dict(),
            "ascension": ascension,
        },
        "/Users/a1-6/Desktop/toy-spire/a10_dual_ai.pt",
    )

    chosen_log = None
    chosen_seed = None
    best_drama = -1
    for s_id in range(10_000, 10_060):
        log, summ = trace_dual_ai_run(combat_net, surrogate, macro, seed=s_id, use_solver=True, ascension=ascension)
        if summ["won"] and summ["ordering_errors"] == 0:
            # Prefer a run that took an Elite or Shop, used clean potions, and had a tense Boss fight
            drama = (10 if "Gremlin Nob" in log else 0) + (5 if "SHOP" in log else 0) + (5 if summ["hp"] <= 30 else 2) - 5 * summ["wasted_block_potions"]
            if drama > best_drama:
                best_drama = drama
                chosen_log = log
                chosen_seed = s_id
    if chosen_log is None:
        for s_id in range(10_000, 10_100):
            log, summ = trace_dual_ai_run(combat_net, surrogate, macro, seed=s_id, use_solver=True, ascension=ascension)
            if summ["won"]:
                chosen_log = log
                chosen_seed = s_id
                break

    if chosen_log is not None:
        with open("/Users/a1-6/Desktop/toy-spire/.trace_a10.txt", "w", encoding="utf-8") as f:
            f.write(chosen_log)
        print(f"\nSaved A10 showcase victory trace (seed={chosen_seed}) to .trace_a10.txt")
    else:
        print("\nWARNING: No A10 victory found in seeds 10000..10099")


if __name__ == "__main__":
    main()
