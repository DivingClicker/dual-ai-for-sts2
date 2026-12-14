"""Human-readable 10-floor run tracer for Dual-AI inspection."""
from __future__ import annotations

import numpy as np
import torch

from env import (
    CARD_TABLE,
    ENCOUNTER_NAMES,
    END_TURN_ACTION,
    NUM_COMBAT_ACTIONS,
    PHASE_CAMPFIRE,
    PHASE_CARD_REWARD,
    PHASE_COMBAT,
    PHASE_MAP_CHOICE,
    PHASE_SHOP,
    POTION_NAMES,
    POTION_NONE,
    RELIC_NAMES,
    RunEnv,
)
from agents.combat.policy import CombatPolicyNet
from agents.macro.policy import MacroPolicy, build_candidate_features
from agents.solver.lethal_solver import TurnOrderingTracker, select_lethal_sequence_with_shadow_price
from agents.surrogate.model import SurrogateModel


def _fmt_relics(rmask: int) -> list[str]:
    return [RELIC_NAMES[i] for i in range(len(RELIC_NAMES)) if rmask & (1 << i)]


def _fmt_pots(pots: list[int]) -> list[str]:
    return [POTION_NAMES[p] if p != POTION_NONE else "-" for p in pots]


def _fmt_cards(codes: list[int]) -> list[str]:
    return [CARD_TABLE[c].name for c in codes]


def trace_dual_ai_run(
    combat_policy: CombatPolicyNet,
    surrogate: SurrogateModel,
    macro_policy: MacroPolicy,
    seed: int = 10005,
    use_solver: bool = True,
    ascension: int = 0,
) -> tuple[str, dict]:
    """Run one full 10-floor run and return (formatted_log, summary_dict)."""
    from env.run_env import campfire_rest_frac_for, shop_costs_for

    run_rng = np.random.default_rng(seed)
    env = RunEnv(run_rng, ascension=ascension)
    s = env.reset()
    mask = np.zeros(NUM_COMBAT_ACTIONS, dtype=np.bool_)
    tracker = TurnOrderingTracker()

    lines: list[str] = [
        f"=== FULL 10-FLOOR RUN TRACE (seed={seed}, A{ascension}, {'Ours-Full' if use_solver else 'Ours-Lite'}) ==="
    ]
    last_combat_floor = -1
    cur_sp = None
    cached_seq: list[int] = []
    cached_tid = (-1, -1)
    last_printed_turn = (-1, -1)
    sp_history: list[tuple[int, str, float, float, float]] = []

    while not s.done:
        env.action_mask(mask)
        if s.phase == PHASE_COMBAT:
            c = s.combat
            assert c is not None
            if s.floor != last_combat_floor:
                last_combat_floor = s.floor
                cur_sp = macro_policy.choose_shadow_price(s, surrogate)
                sp_history.append((s.floor, ENCOUNTER_NAMES[c.encounter_id], cur_sp.w_hp, cur_sp.w_pot, cur_sp.w_risk))
                tel = surrogate.predict_one(
                    s.deck, s.relic_mask, s.hp, s.max_hp, s.potions, c.encounter_id, cur_sp
                )
                cached_seq = []
                lines.append(
                    f"\n[Floor {s.floor} COMBAT: {ENCOUNTER_NAMES[c.encounter_id]}] "
                    f"HP={s.hp}/{s.max_hp} Gold={s.gold} Pots={_fmt_pots(s.potions)} "
                    f"Relics={_fmt_relics(s.relic_mask)} Deck({len(s.deck)})"
                )
                lines.append(
                    f"  Macro->Combat ShadowPrice (learned sp_net): "
                    f"w_hp={cur_sp.w_hp:.3f}, w_pot={cur_sp.w_pot:.3f}, w_risk={cur_sp.w_risk:.2f}"
                )
                lines.append(
                    f"  M_eval Forecast: win_prob={tel.win_prob:.1%}, mean_hp_loss={tel.mean_hp_loss:.1f}, "
                    f"p90_hp_loss={tel.p90_hp_loss:.1f}, mean_pot={tel.mean_pot_used:.2f}"
                )

            assert cur_sp is not None
            tid = (s.floor, c.turn)
            if tid != last_printed_turn:
                last_printed_turn = tid
                e_desc = ", ".join(
                    f"{ENCOUNTER_NAMES[c.encounter_id] if len(c.enemies) == 1 else f'Louse{idx}'}"
                    f"({e.hp}/{e.max_hp}hp, blk={e.block}, str={e.strength}, vuln={e.vulnerable}, "
                    f"intent={e.intent_damage}x{e.intent_hits}/blk{e.intent_block})"
                    for idx, e in enumerate(c.enemies)
                    if e.alive
                )
                lines.append(
                    f"  T{c.turn} (E={c.energy}, HP={c.player_hp}, Blk={c.block}, Str={c.strength}) "
                    f"Hand={_fmt_cards(c.hand)} | Enemies: {e_desc}"
                )

            via_solver = False
            if use_solver:
                if tid != cached_tid:
                    cached_seq = []
                    cached_tid = tid
                if cached_seq and mask[cached_seq[0]]:
                    act = cached_seq.pop(0)
                    via_solver = True
                else:
                    cached_seq = []
                    seq = select_lethal_sequence_with_shadow_price(c, cur_sp)
                    if seq:
                        act = seq[0]
                        cached_seq = seq[1:]
                        via_solver = True
                    else:
                        act, _, _ = combat_policy.act(c, cur_sp, mask, deterministic=True, rng=run_rng)
            else:
                act, _, _ = combat_policy.act(c, cur_sp, mask, deterministic=True, rng=run_rng)

            tracker.record_action(c, act)
            tag = "[SOLVER]" if via_solver else "[pi_combat]"
            if act == END_TURN_ACTION:
                act_str = "End Turn"
            elif act < 30:
                hi, ti = act // 3, act % 3
                spec = CARD_TABLE[c.hand[hi]]
                act_str = f"Play {spec.name}" + (f" -> slot {ti}" if spec.targeted else "")
            else:
                ps, ti = (act - 30) // 3, (act - 30) % 3
                act_str = f"Use {POTION_NAMES[c.potions[ps]]}" + (f" -> slot {ti}" if c.potions[ps] == 0 else "")
            lines.append(f"    {tag} {act_str}")

            s, _, _, info = env.step(act)
            if info.get("combat_finished"):
                tracker.finish_combat(bool(info.get("combat_won")))
                lines.append(
                    f"  => Combat Result: {'WIN' if info['combat_won'] else 'LOSS'} | "
                    f"HP {info['hp_start']}->{info['hp_end']} "
                    f"(eff_loss={info['effective_hp_loss']}, pots_used={info['potions_used']})"
                )
        else:
            legal = np.flatnonzero(mask)
            feats = build_candidate_features(s, legal, surrogate)
            scores = macro_policy.score_candidates(torch.from_numpy(feats)).detach().numpy()
            best_i = int(np.argmax(scores))
            act = int(legal[best_i])
            if s.phase == PHASE_CARD_REWARD:
                opts = [CARD_TABLE[c].name for c in s.reward_cards] + ["Skip"]
                detail = ", ".join(
                    f"{opts[i]}(score={scores[i]:.2f}, boss_win={feats[i, 8]:.1%})"
                    for i in range(len(legal))
                )
                lines.append(f"[Floor {s.floor} CARD REWARD] {detail} => Picked: {opts[best_i]}")
            elif s.phase == PHASE_MAP_CHOICE:
                names = ["Path A (Elite)", "Path B (Shop)"]
                detail = ", ".join(
                    f"{names[int(legal[i])]}(score={scores[i]:.2f}, boss_win={feats[i, 8]:.1%})"
                    for i in range(len(legal))
                )
                lines.append(f"[Floor {s.floor} MAP BRANCH] {detail} => Picked: {names[act]}")
            elif s.phase == PHASE_CAMPFIRE:
                rest_hp = int(s.max_hp * campfire_rest_frac_for(s.ascension))
                def cname(a: int) -> str:
                    return f"Rest (+{rest_hp} HP)" if a == 0 else f"Smith {CARD_TABLE[(a - 1) * 2].name}+"
                top_idx = np.argsort(-scores)[:4]
                detail = ", ".join(
                    f"{cname(int(legal[i]))}(score={scores[i]:.2f}, boss_win={feats[i, 8]:.1%})"
                    for i in top_idx
                )
                lines.append(f"[Floor {s.floor} CAMPFIRE] HP={s.hp}/{s.max_hp} {detail} => Picked: {cname(act)}")
            elif s.phase == PHASE_SHOP:
                c_cost, p_cost, r_cost = shop_costs_for(s.ascension)
                def sname(a: int) -> str:
                    if a <= 2:
                        return f"Buy {CARD_TABLE[s.shop_cards[a]].name}({c_cost}g)"
                    if a == 3:
                        return f"Buy {POTION_NAMES[s.shop_potion]}({p_cost}g)"
                    if a == 4:
                        return "Leave"
                    return f"Remove {CARD_TABLE[a - 5].name}({r_cost}g)"
                top_idx = np.argsort(-scores)[:4]
                detail = ", ".join(f"{sname(int(legal[i]))}(score={scores[i]:.2f})" for i in top_idx)
                lines.append(f"[Floor {s.floor} SHOP] Gold={s.gold} {detail} => Picked: {sname(act)}")
            s, _, _, _ = env.step(act)

    lines.append(
        f"\n=== FINAL RESULT: {'VICTORY' if s.won else 'DEFEAT'} at Floor {s.floor}, "
        f"HP={s.hp}/{s.max_hp}, OrdErr={tracker.ordering_errors}, "
        f"WastedBlkPot={tracker.wasted_block_potions}, LateStrPot={tracker.late_strength_potions} ==="
    )
    lines.append(f"Final Deck({len(s.deck)}): {_fmt_cards(s.deck)}")
    summary = {
        "won": s.won,
        "floor": s.floor,
        "hp": s.hp,
        "ordering_errors": tracker.ordering_errors,
        "wasted_block_potions": tracker.wasted_block_potions,
        "late_strength_potions": tracker.late_strength_potions,
        "sp_history": sp_history,
    }
    return "\n".join(lines), summary
