"""Surrogate-guided Macro AI: evaluates drafts/upgrades/shop/paths via M_eval & outputs ShadowPrice."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from env import (
    ENC_CULTIST,
    ENC_GREMLIN_NOB,
    ENC_JAW_WORM,
    ENC_MINI_GUARDIAN,
    ENC_TWO_LOUSES,
    NODE_BOSS,
    NODE_ELITE,
    NUM_CARD_IDS,
    NUM_MACRO_ACTIONS,
    PHASE_CAMPFIRE,
    PHASE_CARD_REWARD,
    PHASE_COMBAT,
    PHASE_MAP_CHOICE,
    PHASE_SHOP,
    POTION_NONE,
    RELIC_VAJRA,
    W_HP_MAX,
    W_HP_MIN,
    W_POT_MAX,
    W_POT_MIN,
    W_RISK_MAX,
    W_RISK_MIN,
    RunEnv,
    RunState,
    ShadowPrice,
    encode_card,
    get_run_action_mask,
    upgrade_card,
)
from env.contracts import burning_blood_heal_for
from env.run_env import (
    _add_potion_if_room,
    _grant_pool_relic,
    _sample_reward_cards,
    campfire_rest_frac_for,
    gold_rewards_for,
    shop_costs_for,
)
from agents.surrogate.model import SurrogateModel, encode_surrogate_input

# Features describing a candidate post-action macro state (using M_eval lookahead):
# - Normal avg (win, mean_hp/70, p90_hp/70, pot/2): 4
# - Elite Nob (win, mean_hp/70, p90_hp/70, pot/2): 4
# - Boss Mini Guardian (win, mean_hp/70, p90_hp/70, pot/2): 4
# - State context: hp_frac, hp/70, gold/100, deck_size/20, num_potions/2,
#                  rem_campfires/2, floor/10, is_elite_path, is_leave_or_skip, expected_relic_gain
MACRO_CAND_DIM = 12 + 10

# ShadowPrice controller input:
# floor/10, hp_frac, rem_campfires/2, num_potions/2, is_elite, is_boss,
# cur_win_prob, cur_mean_hp/70, cur_p90_hp/70, boss_win_prob
SHADOW_IN_DIM = 10

_CANONICAL_EVAL_SP = ShadowPrice(w_hp=0.04, w_pot=0.15, w_risk=4.0)
_BOSS_EVAL_SP = ShadowPrice(w_hp=0.01, w_pot=0.05, w_risk=8.0)


def _preview_candidate_state(
    state: RunState,
    action: int,
) -> tuple[list[int], int, int, int, list[int], int, float, float, float]:
    """Deterministically preview post-action (deck, relics, hp, max_hp, potions, gold, is_elite_path, is_skip, relic_bonus)."""
    deck = state.deck.copy()
    relic_mask = state.relic_mask
    hp = state.hp
    max_hp = state.max_hp
    potions = state.potions.copy()
    gold = state.gold
    is_elite_path = 0.0
    is_skip = 0.0
    relic_bonus = 0.0

    if state.phase == PHASE_CARD_REWARD:
        if 0 <= action < len(state.reward_cards):
            deck.append(state.reward_cards[action])
        else:
            is_skip = 1.0
    elif state.phase == PHASE_MAP_CHOICE:
        if action == 0:
            is_elite_path = 1.0
            _, elite_g = gold_rewards_for(state.ascension)
            gold += elite_g
            relic_bonus = 1.0
        else:
            is_elite_path = 0.0
    elif state.phase == PHASE_CAMPFIRE:
        if action == 0:
            hp = min(max_hp, hp + int(max_hp * campfire_rest_frac_for(state.ascension)))
        else:
            cid = action - 1
            code = encode_card(cid, False)
            if code in deck:
                idx = deck.index(code)
                deck[idx] = upgrade_card(code)
    elif state.phase == PHASE_SHOP:
        card_cost, pot_cost, rem_cost = shop_costs_for(state.ascension)
        if 0 <= action <= 2:
            gold -= card_cost
            deck.append(state.shop_cards[action])
        elif action == 3:
            gold -= pot_cost
            _add_potion_if_room(potions, state.shop_potion)
        elif action == 4:
            is_skip = 1.0
        else:
            code = action - 5
            gold -= rem_cost
            if code in deck:
                deck.remove(code)

    return deck, relic_mask, hp, max_hp, potions, gold, is_elite_path, is_skip, relic_bonus


def build_candidate_features(
    state: RunState,
    legal_actions: np.ndarray,
    surrogate: SurrogateModel,
) -> np.ndarray:
    """Batch-query M_eval across all legal candidate actions at the current Macro node."""
    n_cand = len(legal_actions)
    # For each candidate, query 5 encounters: Cultist, JawWorm, TwoLouses, Nob, Guardian
    enc_ids = (ENC_CULTIST, ENC_JAW_WORM, ENC_TWO_LOUSES, ENC_GREMLIN_NOB, ENC_MINI_GUARDIAN)
    sps = (
        _CANONICAL_EVAL_SP,
        _CANONICAL_EVAL_SP,
        _CANONICAL_EVAL_SP,
        _CANONICAL_EVAL_SP,
        _BOSS_EVAL_SP,
    )

    xs: list[np.ndarray] = []
    previews = []
    for act in legal_actions:
        prev = _preview_candidate_state(state, int(act))
        previews.append(prev)
        deck, relic_mask, hp, max_hp, potions, _, _, _, _ = prev
        for enc_id, sp in zip(enc_ids, sps):
            xs.append(encode_surrogate_input(deck, relic_mask, hp, max_hp, potions, enc_id, sp))

    xs_arr = np.stack(xs, axis=0)
    wp, mhp, p90, mpot = surrogate.predict_batch(xs_arr)

    feats = np.zeros((n_cand, MACRO_CAND_DIM), dtype=np.float32)
    rem_camp = state.remaining_campfires() / 2.0
    floor_norm = state.floor / 10.0

    for i, prev in enumerate(previews):
        deck, _, hp, max_hp, potions, gold, is_elite_path, is_skip, relic_bonus = prev
        base = i * 5
        # Average normal encounters (0, 1, 2)
        n_win = float(wp[base : base + 3].mean())
        n_hp = float(mhp[base : base + 3].mean()) / 70.0
        n_p90 = float(p90[base : base + 3].mean()) / 70.0
        n_pot = float(mpot[base : base + 3].mean()) / 2.0
        # Elite (3)
        e_win = float(wp[base + 3])
        e_hp = float(mhp[base + 3]) / 70.0
        e_p90 = float(p90[base + 3]) / 70.0
        e_pot = float(mpot[base + 3]) / 2.0
        # Boss (4)
        b_win = float(wp[base + 4])
        b_hp = float(mhp[base + 4]) / 70.0
        b_p90 = float(p90[base + 4]) / 70.0
        b_pot = float(mpot[base + 4]) / 2.0

        n_pots = sum(1 for p in potions if p != POTION_NONE) / 2.0
        feats[i] = np.array(
            [
                n_win, n_hp, n_p90, n_pot,
                e_win, e_hp, e_p90, e_pot,
                b_win, b_hp, b_p90, b_pot,
                hp / max(1.0, float(max_hp)),
                hp / 70.0,
                gold / 100.0,
                len(deck) / 20.0,
                n_pots,
                rem_camp,
                floor_norm,
                is_elite_path,
                is_skip,
                relic_bonus,
            ],
            dtype=np.float32,
        )
    return feats


class MacroPolicy(nn.Module):
    """Macro AI: Surrogate-informed candidate scorer + adaptive ShadowPrice controller."""

    def __init__(self, hidden_dim: int = 64) -> None:
        super().__init__()
        # Candidate scorer: linear residual + small MLP over M_eval lookahead features
        self.cand_linear = nn.Linear(MACRO_CAND_DIM, 1)
        self.cand_mlp = nn.Sequential(
            nn.Linear(MACRO_CAND_DIM, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        # Initialize sensible prior on linear weights (higher boss/elite/normal win & HP -> better)
        with torch.no_grad():
            self.cand_linear.weight.zero_()
            self.cand_linear.bias.zero_()
            w = self.cand_linear.weight[0]
            w[0] = 1.0   # normal win
            w[1] = -0.8  # normal hp loss
            w[4] = 1.2   # elite win
            w[5] = -0.6  # elite hp loss
            w[6] = -0.4  # elite p90
            w[8] = 2.5   # boss win
            w[9] = -0.5  # boss hp loss
            w[10] = -0.4 # boss p90
            w[12] = 1.5  # hp_frac
            w[14] = 0.25 # gold
            w[15] = -0.3 # mild deck bloat aversion
            w[16] = 0.6  # potions
            w[21] = 0.5  # relic bonus
            for p in self.cand_mlp.parameters():
                p.mul_(0.1)

        # ShadowPrice controller network -> Gaussian mean logits + learnable log_std
        # Mapped via sigmoid into [W_HP_MIN, W_HP_MAX] x [W_POT_MIN, W_POT_MAX] x [W_RISK_MIN, W_RISK_MAX]
        self.sp_net = nn.Sequential(
            nn.Linear(SHADOW_IN_DIM, 32),
            nn.SiLU(),
            nn.Linear(32, 3),
        )
        self.sp_log_std = nn.Parameter(torch.full((3,), -0.7))  # std ~ 0.50 in logit space
        with torch.no_grad():
            for p in self.sp_net.parameters():
                p.mul_(0.15)

    def score_candidates(self, cand_feats: torch.Tensor) -> torch.Tensor:
        return (self.cand_linear(cand_feats) + self.cand_mlp(cand_feats)).squeeze(-1)

    def _build_sp_input(self, state: RunState, surrogate: SurrogateModel) -> np.ndarray:
        assert state.combat is not None
        enc_id = state.combat.encounter_id
        ntype = state.node_type_at(state.floor)
        is_elite = 1.0 if ntype == NODE_ELITE else 0.0
        is_boss = 1.0 if ntype == NODE_BOSS else 0.0

        x_cur = encode_surrogate_input(
            state.deck, state.relic_mask, state.hp, state.max_hp, state.potions, enc_id, _CANONICAL_EVAL_SP
        )
        x_boss = encode_surrogate_input(
            state.deck, state.relic_mask, state.hp, state.max_hp, state.potions, ENC_MINI_GUARDIAN, _BOSS_EVAL_SP
        )
        wp, mhp, p90, _ = surrogate.predict_batch(np.stack([x_cur, x_boss], axis=0))

        hp_frac = state.hp / max(1.0, float(state.max_hp))
        rem_camp = state.remaining_campfires() / 2.0
        n_pots = sum(1 for p in state.potions if p != POTION_NONE) / 2.0

        return np.array(
            [
                state.floor / 10.0,
                hp_frac,
                rem_camp,
                n_pots,
                is_elite,
                is_boss,
                float(wp[0]),
                float(mhp[0]) / 70.0,
                float(p90[0]) / 70.0,
                float(wp[1]),
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _logits_to_shadow_price(z: torch.Tensor) -> ShadowPrice:
        sig = torch.sigmoid(z)
        w_hp = W_HP_MIN + (W_HP_MAX - W_HP_MIN) * float(sig[0].item())
        w_pot = W_POT_MIN + (W_POT_MAX - W_POT_MIN) * float(sig[1].item())
        w_risk = W_RISK_MIN + (W_RISK_MAX - W_RISK_MIN) * float(sig[2].item())
        return ShadowPrice(w_hp=w_hp, w_pot=w_pot, w_risk=w_risk).clamped()

    def sample_shadow_price(
        self,
        state: RunState,
        surrogate: SurrogateModel,
        deterministic: bool = False,
    ) -> tuple[ShadowPrice, torch.Tensor]:
        """Differentiable ShadowPrice controller (no hard-coded rule overrides)."""
        sp_in = torch.from_numpy(self._build_sp_input(state, surrogate))
        mu = self.sp_net(sp_in)
        std = self.sp_log_std.clamp(-2.5, 0.2).exp()
        dist = torch.distributions.Normal(mu, std)
        z = mu.detach() if deterministic else dist.sample()
        log_prob = dist.log_prob(z).sum()
        return self._logits_to_shadow_price(z), log_prob

    @torch.no_grad()
    def choose_shadow_price(
        self,
        state: RunState,
        surrogate: SurrogateModel,
    ) -> ShadowPrice:
        sp, _ = self.sample_shadow_price(state, surrogate, deterministic=True)
        return sp

    @torch.no_grad()
    def select_macro_action(
        self,
        state: RunState,
        surrogate: SurrogateModel,
        deterministic: bool = False,
        rng: np.random.Generator | None = None,
    ) -> int:
        mask = get_run_action_mask(state)
        legal = np.flatnonzero(mask)
        if len(legal) == 1:
            return int(legal[0])
        feats = build_candidate_features(state, legal, surrogate)
        logits = self.score_candidates(torch.from_numpy(feats))
        if deterministic:
            return int(legal[int(torch.argmax(logits).item())])
        probs = torch.softmax(logits, dim=-1).numpy().astype(np.float64)
        probs /= probs.sum()
        if rng is not None:
            idx = int(rng.choice(len(legal), p=probs))
        else:
            idx = int(torch.distributions.Categorical(logits=logits).sample().item())
        return int(legal[idx])


def _simulate_combat_with_surrogate(
    state: RunState,
    surrogate: SurrogateModel,
    macro_policy: MacroPolicy,
    rng: np.random.Generator,
) -> torch.Tensor:
    """Fast Phase-2 combat simulation using frozen M_eval telemetry; returns ShadowPrice log_prob."""
    assert state.combat is not None
    sp, sp_logp = macro_policy.sample_shadow_price(state, surrogate, deterministic=False)
    tel = surrogate.predict_one(
        deck=state.deck,
        relic_mask=state.relic_mask,
        hp=state.hp,
        max_hp=state.max_hp,
        potions=state.potions,
        encounter_id=state.combat.encounter_id,
        shadow_price=sp,
    )
    won = float(rng.random()) < tel.win_prob
    if not won:
        state.hp = 0
        state.done = True
        state.won = False
        state.combat = None
        return sp_logp

    # Sample HP loss from skewed distribution matching mean & p90
    spread = max(0.0, tel.p90_hp_loss - tel.mean_hp_loss)
    sampled_loss = max(0.0, tel.mean_hp_loss + float(rng.normal(0.0, spread / 1.28 + 1e-4)))
    potential_hp = min(state.max_hp, state.hp + burning_blood_heal_for(state.ascension))
    state.hp = max(1, min(state.max_hp, int(round(potential_hp - sampled_loss))))

    # Smooth Bernoulli potion consumption matching expected tel.mean_pot_used (unbiased gradient!)
    held_slots = [i for i, p in enumerate(state.potions) if p != POTION_NONE]
    if held_slots:
        per_pot_prob = min(1.0, max(0.0, tel.mean_pot_used / len(held_slots)))
        for idx in held_slots:
            if float(rng.random()) < per_pot_prob:
                state.potions[idx] = POTION_NONE

    ntype = state.node_type_at(state.floor)
    if ntype == NODE_BOSS:
        state.combat = None
        state.done = True
        state.won = True
        return sp_logp

    norm_g, elite_g = gold_rewards_for(state.ascension)
    state.gold += elite_g if ntype == NODE_ELITE else norm_g
    if ntype == NODE_ELITE:
        _grant_pool_relic(state, rng)

    eff_chance = min(1.0, state.potion_drop_chance + (0.125 if ntype == NODE_ELITE else 0.0))
    if float(rng.random()) < eff_chance:
        pot_id = int(rng.integers(0, 3))
        _add_potion_if_room(state.potions, pot_id)
        state.potion_drop_chance = max(0.0, state.potion_drop_chance - 0.10)
    else:
        state.potion_drop_chance = min(1.0, state.potion_drop_chance + 0.10)

    state.combat = None
    state.reward_cards = _sample_reward_cards(rng)
    state.phase = PHASE_CARD_REWARD
    return sp_logp


def train_macro_with_surrogate(
    macro_policy: MacroPolicy,
    surrogate: SurrogateModel,
    num_episodes: int = 300,
    lr: float = 3e-3,
    seed: int = 0,
    ascension: int = 0,
) -> dict[str, float]:
    """Phase 2: Freeze pi_combat & M_eval; jointly train candidate scorer & sp_net via REINFORCE."""
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(macro_policy.parameters(), lr=lr)
    surrogate.eval()
    macro_policy.train()

    batch_size = 20
    batch_logps: list[torch.Tensor] = []
    batch_returns: list[float] = []
    wins: list[float] = []

    for ep in range(num_episodes):
        env = RunEnv(rng, ascension=ascension)
        state = env.reset()
        ep_logps: list[torch.Tensor] = []
        steps = 0

        while not state.done and steps < 100:
            if state.phase == PHASE_COMBAT:
                sp_logp = _simulate_combat_with_surrogate(state, surrogate, macro_policy, rng)
                ep_logps.append(sp_logp)
                continue

            mask = get_run_action_mask(state)
            legal = np.flatnonzero(mask)
            if len(legal) == 1:
                env.step(int(legal[0]))
                steps += 1
                continue

            feats = build_candidate_features(state, legal, surrogate)
            logits = macro_policy.score_candidates(torch.from_numpy(feats))
            log_probs = torch.log_softmax(logits, dim=-1)
            probs = torch.softmax(logits, dim=-1).detach().numpy().astype(np.float64)
            probs /= probs.sum()
            pick_idx = int(rng.choice(len(legal), p=probs))
            ep_logps.append(log_probs[pick_idx])

            env.step(int(legal[pick_idx]))
            steps += 1

        # Victory (+1.0..+1.25) vs Defeat (-1.0..-0.28 by floor reached) so losing batches still carry gradient
        if state.won:
            ret = 1.0 + 0.25 * (state.hp / max(1.0, float(state.max_hp)))
        else:
            ret = -1.0 + 0.08 * float(state.floor - 1)
        wins.append(1.0 if state.won else 0.0)
        if ep_logps:
            batch_logps.append(torch.stack(ep_logps).sum())
            batch_returns.append(ret)

        if len(batch_logps) >= batch_size or ep == num_episodes - 1:
            if batch_logps:
                ret_t = torch.tensor(batch_returns, dtype=torch.float32)
                adv_t = ret_t - ret_t.mean()
                if adv_t.std() > 1e-6:
                    adv_t = adv_t / (adv_t.std() + 1e-6)
                loss = -(torch.stack(batch_logps) * adv_t).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(macro_policy.parameters(), 1.0)
                opt.step()
            batch_logps.clear()
            batch_returns.clear()

    macro_policy.eval()
    return {
        "surrogate_win_rate": float(np.mean(wins[-100:])) if wins else 0.0,
        "episodes": float(num_episodes),
    }
