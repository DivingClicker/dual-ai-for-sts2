"""Core Diagnostic Metrics (EXPERIMENTS_PROTOCOL.md Section 3) over fixed-seed runs."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from env import (
    BLOODLETTING,
    ENC_CULTIST,
    ENC_JAW_WORM,
    ENC_MINI_GUARDIAN,
    ENC_TWO_LOUSES,
    END_TURN_ACTION,
    NODE_NORMAL,
    NUM_COMBAT_ACTIONS,
    PHASE_COMBAT,
    STRIKE,
    DEFEND,
    RunEnv,
    RunState,
    ShadowPrice,
    create_combat_state,
    encode_card,
    get_action_mask,
)
from agents.baseline.flat_ppo import FlatE2EPolicyNet
from agents.combat.policy import CombatPolicyNet
from agents.macro.policy import MacroPolicy
from agents.solver.lethal_solver import (
    TurnOrderingTracker,
    find_deterministic_1turn_lethal,
    select_lethal_sequence_with_shadow_price,
)
from agents.surrogate.model import SurrogateModel


@dataclass
class DiagnosticReport:
    name: str
    num_runs: int
    win_rate_pct: float
    avg_floor: float
    missed_lethal_rate_pct: float
    strict_ordering_err_per_100: float
    high_win_redundant_hp_loss: float
    winning_run_normal_hp_loss: float
    total_combat_turns: int
    bloodletting_p_low_whp: float | None = None
    bloodletting_p_high_whp: float | None = None
    potion_p_low_whp: float | None = None
    potion_p_high_whp: float | None = None
    training_combat_steps: int = 0
    wall_time_sec: float = 0.0


class FlatAIAgent:
    """Wrapper for Baseline / Baseline-Shaped flat policy."""

    def __init__(self, policy: FlatE2EPolicyNet) -> None:
        self.policy = policy

    def reset_run(self) -> None:
        pass

    def select_action(self, state: RunState, mask: np.ndarray, rng: np.random.Generator) -> int:
        act, _, _ = self.policy.act(state, mask, deterministic=True, rng=rng)
        return act


class DualAIAgent:
    """Wrapper for Ours-Lite (use_solver=False) and Ours-Full (use_solver=True)."""

    def __init__(
        self,
        combat_policy: CombatPolicyNet,
        surrogate: SurrogateModel,
        macro_policy: MacroPolicy,
        use_solver: bool = False,
    ) -> None:
        self.combat_policy = combat_policy
        self.surrogate = surrogate
        self.macro_policy = macro_policy
        self.use_solver = use_solver
        self._current_sp = ShadowPrice(w_hp=0.04, w_pot=0.15, w_risk=4.0)
        self._last_combat_floor = -1
        self._cached_lethal_seq: list[int] = []
        self._cached_lethal_turn = (-1, -1)

    def reset_run(self) -> None:
        self._last_combat_floor = -1
        self._cached_lethal_seq = []
        self._cached_lethal_turn = (-1, -1)

    def select_action(self, state: RunState, mask: np.ndarray, rng: np.random.Generator) -> int:
        if state.phase == PHASE_COMBAT:
            assert state.combat is not None
            if state.floor != self._last_combat_floor:
                self._current_sp = self.macro_policy.choose_shadow_price(state, self.surrogate)
                self._last_combat_floor = state.floor
                self._cached_lethal_seq = []
            if self.use_solver:
                tid = (state.floor, state.combat.turn)
                if tid != self._cached_lethal_turn:
                    self._cached_lethal_seq = []
                    self._cached_lethal_turn = tid
                if self._cached_lethal_seq:
                    nxt = self._cached_lethal_seq.pop(0)
                    if mask[nxt]:
                        return nxt
                    self._cached_lethal_seq = []
                seq = select_lethal_sequence_with_shadow_price(state.combat, self._current_sp)
                if seq:
                    self._cached_lethal_seq = seq[1:]
                    return seq[0]
            act, _, _ = self.combat_policy.act(
                state.combat, self._current_sp, mask, deterministic=True, rng=rng
            )
            return act

        return self.macro_policy.select_macro_action(
            state, self.surrogate, deterministic=True, rng=rng
        )


def measure_bloodletting_responsiveness(
    combat_policy: CombatPolicyNet,
    num_states: int = 40,
    seed: int = 777,
) -> tuple[float, float, float, float]:
    """Metric 5 Sanity Check: Shadow-price responsiveness on identical hands.

    Returns:
        (p_blood_low_whp, p_blood_high_whp, p_blockpot_low_whp, p_blockpot_high_whp)
    """
    from env import POTION_BLOCK, POTION_NONE

    rng = np.random.default_rng(seed)
    sp_low = ShadowPrice(w_hp=0.01, w_pot=0.40, w_risk=4.0)
    sp_high = ShadowPrice(w_hp=0.20, w_pot=0.40, w_risk=4.0)
    mask = np.zeros(NUM_COMBAT_ACTIONS, dtype=np.bool_)

    p_blood_lows: list[float] = []
    p_blood_highs: list[float] = []
    p_pot_lows: list[float] = []
    p_pot_highs: list[float] = []

    for i in range(num_states):
        hp = int(rng.integers(25, 58))  # < 64 HP so Burning Blood does NOT make 3 HP free

        # Probe A: Bloodletting when player already has 3 energy (extra energy is marginal vs 3 HP loss)
        s = create_combat_state(ENC_JAW_WORM, hp=hp, rng=rng)
        s.hand = [
            encode_card(BLOODLETTING, bool(i % 2)),
            encode_card(DEFEND, False),
            encode_card(DEFEND, False),
            encode_card(STRIKE, False),
            encode_card(DEFEND, False),
        ]
        s.energy = 3
        get_action_mask(s, mask)
        p_blood_lows.append(float(combat_policy.action_probs(s, sp_low, mask)[0]))
        p_blood_highs.append(float(combat_policy.action_probs(s, sp_high, mask)[0]))

        # Probe B: Block Potion vs 11 incoming Jaw Worm dmg at w_pot=0.40
        s2 = create_combat_state(ENC_JAW_WORM, hp=hp, potions=[POTION_BLOCK, POTION_NONE], rng=rng)
        s2.hand = [encode_card(STRIKE, False), encode_card(STRIKE, False)]
        s2.energy = 0
        get_action_mask(s2, mask)
        p_pot_lows.append(float(combat_policy.action_probs(s2, sp_low, mask)[30]))
        p_pot_highs.append(float(combat_policy.action_probs(s2, sp_high, mask)[30]))

    return (
        float(np.mean(p_blood_lows)),
        float(np.mean(p_blood_highs)),
        float(np.mean(p_pot_lows)),
        float(np.mean(p_pot_highs)),
    )


def evaluate_agent(
    name: str,
    agent: FlatAIAgent | DualAIAgent,
    num_runs: int = 100,
    base_seed: int = 10_000,
    surrogate_ref: SurrogateModel | None = None,
    training_combat_steps: int = 0,
    wall_time_sec: float = 0.0,
    ascension: int = 0,
) -> DiagnosticReport:
    """Evaluate any agent over `num_runs` fixed-seed full 10-floor runs at given Ascension."""
    wins = 0
    floors: list[int] = []
    ordering = TurnOrderingTracker()

    total_combat_turns = 0
    missed_lethal_turns = 0

    high_win_normal_hp_losses: list[float] = []
    winning_run_normal_hp_losses: list[float] = []

    ref_sp = ShadowPrice(w_hp=0.03, w_pot=0.15, w_risk=4.0)
    mask = np.zeros(NUM_COMBAT_ACTIONS, dtype=np.bool_)

    for r in range(num_runs):
        rng = np.random.default_rng(base_seed + r)
        env = RunEnv(rng, ascension=ascension)
        state = env.reset()
        agent.reset_run()

        run_normal_hp_losses: list[float] = []
        turn_had_lethal = False
        last_combat_turn_id = (-1, -1)  # (floor, turn)
        last_combat_floor_checked = -1
        current_combat_high_win = False
        steps = 0

        while not state.done and steps < 1500:
            env.action_mask(mask)
            if state.phase == PHASE_COMBAT and state.combat is not None:
                cstate = state.combat
                was_normal = state.node_type_at(state.floor) == NODE_NORMAL

                # Evaluate high-win-prob once at combat start and persist across all turns of this combat
                if state.floor != last_combat_floor_checked:
                    last_combat_floor_checked = state.floor
                    current_combat_high_win = False
                    if was_normal and surrogate_ref is not None:
                        tel_boss = surrogate_ref.predict_one(
                            state.deck, state.relic_mask, state.hp, state.max_hp,
                            state.potions, ENC_MINI_GUARDIAN, ref_sp
                        )
                        tel_cur = surrogate_ref.predict_one(
                            state.deck, state.relic_mask, state.hp, state.max_hp,
                            state.potions, cstate.encounter_id, ref_sp
                        )
                        current_combat_high_win = (tel_cur.win_prob >= 0.90 and tel_boss.win_prob >= 0.70)

                ctid = (state.floor, cstate.turn)
                if ctid != last_combat_turn_id:
                    # Start of a new combat turn: check if strictly dominant 1-turn lethal exists
                    turn_had_lethal = (
                        find_deterministic_1turn_lethal(
                            cstate, allow_potions=False, allow_bloodletting=False, max_nodes=2000
                        )
                        is not None
                    )
                    last_combat_turn_id = ctid

                action = agent.select_action(state, mask, rng)
                ordering.record_action(cstate, action)

                if action == END_TURN_ACTION:
                    total_combat_turns += 1
                    if turn_had_lethal:
                        missed_lethal_turns += 1

                state, _, _, info = env.step(action)
                if info.get("combat_finished"):
                    if action != END_TURN_ACTION:
                        total_combat_turns += 1
                    ordering.finish_combat(bool(info.get("combat_won")))
                    if was_normal and info.get("combat_won"):
                        eff_loss = float(info["effective_hp_loss"])
                        run_normal_hp_losses.append(eff_loss)
                        if current_combat_high_win:
                            high_win_normal_hp_losses.append(eff_loss)
            else:
                action = agent.select_action(state, mask, rng)
                state, _, _, _ = env.step(action)

            steps += 1

        floors.append(state.floor)
        if state.won:
            wins += 1
            winning_run_normal_hp_losses.extend(run_normal_hp_losses)

    p_low = p_high = pot_low = pot_high = None
    if isinstance(agent, DualAIAgent):
        p_low, p_high, pot_low, pot_high = measure_bloodletting_responsiveness(agent.combat_policy)

    high_win_hp = (
        float(np.mean(high_win_normal_hp_losses))
        if high_win_normal_hp_losses
        else (float(np.mean(winning_run_normal_hp_losses)) if winning_run_normal_hp_losses else 0.0)
    )
    win_run_hp = float(np.mean(winning_run_normal_hp_losses)) if winning_run_normal_hp_losses else 0.0

    return DiagnosticReport(
        name=name,
        num_runs=num_runs,
        win_rate_pct=100.0 * wins / max(1, num_runs),
        avg_floor=float(np.mean(floors)) if floors else 0.0,
        missed_lethal_rate_pct=100.0 * missed_lethal_turns / max(1, total_combat_turns),
        strict_ordering_err_per_100=ordering.error_rate_per_100_turns,
        high_win_redundant_hp_loss=high_win_hp,
        winning_run_normal_hp_loss=win_run_hp,
        total_combat_turns=total_combat_turns,
        bloodletting_p_low_whp=p_low,
        bloodletting_p_high_whp=p_high,
        potion_p_low_whp=pot_low,
        potion_p_high_whp=pot_high,
        training_combat_steps=training_combat_steps,
        wall_time_sec=wall_time_sec,
    )
