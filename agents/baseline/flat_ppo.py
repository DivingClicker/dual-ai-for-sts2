"""Flat End-to-End PPO baseline (Sparse and Fixed-Shaped variants) for full 10-floor runs."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn

from env import (
    MAX_HAND_SIZE,
    MAX_POTION_SLOTS,
    NUM_CARD_CODES,
    NUM_COMBAT_ACTIONS,
    NUM_MACRO_ACTIONS,
    PHASE_COMBAT,
    PHASE_DONE,
    POTION_NONE,
    RELIC_BURNING_BLOOD,
    RELIC_LANTERN,
    RELIC_VAJRA,
    RunEnv,
    RunState,
    ShadowPrice,
)
from agents.combat.features import COMBAT_GLOBAL_DIM, HAND_PAD_ID, extract_combat_features
from agents.combat.policy import CombatPolicyNet

# Macro observation vector for Flat E2E agent:
# phase one-hot (6) + floor/10 + hp/max_hp + hp/70 + gold/100 + rem_campfires/2 + branch1/2 (2)
# + relics (3) + potions (2*4=8) + deck 32 counts + reward_cards 3*32? Too wide; use compact 32+32+32?
# Even cleaner: deck_32 (32) + reward_card_ids_32 (32) + shop_card_ids_32 (32) + shop_potion_4 (4) + shop_removed (1)
FLAT_MACRO_DIM = 6 + 7 + 3 + 8 + NUM_CARD_CODES * 3 + 5
_DUMMY_SP = ShadowPrice(w_hp=0.03, w_pot=0.15, w_risk=4.0)


def extract_flat_obs(state: RunState) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray]:
    """Return (is_combat, hand_codes[10], combat_glob[COMBAT_GLOBAL_DIM], macro_vec[FLAT_MACRO_DIM])."""
    if state.phase == PHASE_COMBAT and state.combat is not None:
        hand_c, glob_v = extract_combat_features(state.combat, _DUMMY_SP)
        return True, hand_c, glob_v, np.zeros(FLAT_MACRO_DIM, dtype=np.float32)

    vec = np.zeros(FLAT_MACRO_DIM, dtype=np.float32)
    idx = 0
    if 0 <= state.phase < 6:
        vec[idx + state.phase] = 1.0
    idx += 6

    vec[idx] = state.floor / 10.0
    vec[idx + 1] = state.hp / max(1.0, float(state.max_hp))
    vec[idx + 2] = state.hp / 70.0
    vec[idx + 3] = state.gold / 100.0
    vec[idx + 4] = state.remaining_campfires() / 2.0
    vec[idx + 5] = float(state.branch1_path)
    vec[idx + 6] = float(state.branch2_path)
    idx += 7

    vec[idx] = 1.0 if (state.relic_mask & (1 << RELIC_BURNING_BLOOD)) else 0.0
    vec[idx + 1] = 1.0 if (state.relic_mask & (1 << RELIC_VAJRA)) else 0.0
    vec[idx + 2] = 1.0 if (state.relic_mask & (1 << RELIC_LANTERN)) else 0.0
    idx += 3

    for p in range(MAX_POTION_SLOTS):
        pot = state.potions[p]
        if pot == POTION_NONE:
            vec[idx] = 1.0
        else:
            vec[idx + 1 + pot] = 1.0
        idx += 4

    # Deck counts (32)
    for c in state.deck:
        vec[idx + c] += 0.2
    idx += NUM_CARD_CODES

    # Reward cards indicator (32)
    for slot, c in enumerate(state.reward_cards):
        vec[idx + c] = float(slot + 1) / 3.0
    idx += NUM_CARD_CODES

    # Shop cards indicator (32)
    for slot, c in enumerate(state.shop_cards):
        if c >= 0:
            vec[idx + c] = float(slot + 1) / 3.0
    idx += NUM_CARD_CODES

    # Shop potion (4) + shop_removed (1)
    if state.shop_potion == POTION_NONE:
        vec[idx] = 1.0
    else:
        vec[idx + 1 + state.shop_potion] = 1.0
    vec[idx + 4] = 1.0 if state.shop_removed else 0.0

    hand_pad = np.full(MAX_HAND_SIZE, HAND_PAD_ID, dtype=np.int64)
    return False, hand_pad, np.zeros(COMBAT_GLOBAL_DIM, dtype=np.float32), vec


class FlatE2EPolicyNet(nn.Module):
    """Single policy network playing both Combat and Macro steps (fair capacity match)."""

    def __init__(self, hidden_dim: int = 128) -> None:
        super().__init__()
        self.combat_net = CombatPolicyNet(global_dim=COMBAT_GLOBAL_DIM, hidden_dim=hidden_dim)
        self.macro_enc = nn.Sequential(
            nn.Linear(FLAT_MACRO_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.macro_actor = nn.Linear(hidden_dim, NUM_MACRO_ACTIONS)
        self.macro_critic = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        is_combat: torch.Tensor,   # (B,) bool
        hand_codes: torch.Tensor,  # (B, 10)
        combat_glob: torch.Tensor, # (B, COMBAT_GLOBAL_DIM)
        macro_vec: torch.Tensor,   # (B, FLAT_MACRO_DIM)
        action_mask: torch.Tensor, # (B, 37) bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c_logits, c_val = self.combat_net(hand_codes, combat_glob, action_mask)
        mh = self.macro_enc(macro_vec)
        m_logits = self.macro_actor(mh).masked_fill(~action_mask, -1e9)
        m_val = self.macro_critic(mh).squeeze(-1)

        cond_l = is_combat.unsqueeze(-1)
        logits = torch.where(cond_l, c_logits, m_logits)
        values = torch.where(is_combat, c_val, m_val)
        return logits, values

    @torch.no_grad()
    def act(
        self,
        state: RunState,
        action_mask: np.ndarray,
        deterministic: bool = False,
        rng: np.random.Generator | None = None,
    ) -> tuple[int, float, float]:
        is_c, hand_c, c_glob, m_vec = extract_flat_obs(state)
        logits, val = self.forward(
            torch.tensor([is_c], dtype=torch.bool),
            torch.from_numpy(hand_c).unsqueeze(0),
            torch.from_numpy(c_glob).unsqueeze(0),
            torch.from_numpy(m_vec).unsqueeze(0),
            torch.from_numpy(action_mask).unsqueeze(0),
        )
        probs = torch.softmax(logits, dim=-1)
        if deterministic:
            action = int(torch.argmax(logits, dim=-1).item())
            logp = float(torch.log(probs[0, action].clamp_min(1e-12)).item())
        else:
            p_np = probs[0].numpy().astype(np.float64)
            p_np = np.where(action_mask, p_np, 0.0)
            s = p_np.sum()
            if s <= 0.0:
                legal = np.flatnonzero(action_mask)
                action = int(legal[int(rng.integers(0, len(legal)))]) if rng is not None else int(legal[0])
                logp = -float(np.log(len(legal)))
            else:
                p_np /= s
                action = int(rng.choice(NUM_COMBAT_ACTIONS, p=p_np)) if rng is not None else int(
                    torch.distributions.Categorical(probs=probs).sample().item()
                )
                logp = float(np.log(max(p_np[action], 1e-12)))
        return action, logp, float(val.item())


@dataclass
class FlatPPOConfig:
    lr: float = 1e-3
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.015
    max_grad_norm: float = 0.5
    ppo_epochs: int = 4
    minibatch_size: int = 256
    steps_per_update: int = 2048
    fixed_hp_shaping: float = 0.0  # 0.0 for Sparse Baseline; e.g. 0.03 for Shaped Ablation


class FlatE2EPPOTrainer:
    """Transparent PPO trainer for Flat E2E baseline on full 10-floor runs."""

    def __init__(
        self,
        policy: FlatE2EPolicyNet,
        config: FlatPPOConfig | None = None,
        seed: int = 0,
        ascension: int = 0,
    ) -> None:
        self.policy = policy
        self.cfg = config or FlatPPOConfig()
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.cfg.lr)
        self.rng = np.random.default_rng(seed)
        self.ascension = ascension
        self.total_combat_steps = 0
        self.total_env_steps = 0

    def train_updates(self, num_updates: int, verbose: bool = False) -> dict[str, float]:
        env = RunEnv(self.rng, ascension=self.ascension)
        mask_buf = np.zeros(NUM_COMBAT_ACTIONS, dtype=np.bool_)
        state = env.reset()

        recent_wins: list[float] = []
        recent_floors: list[float] = []

        for upd in range(num_updates):
            N = self.cfg.steps_per_update
            is_c_arr = np.zeros(N, dtype=np.bool_)
            hand_arr = np.zeros((N, MAX_HAND_SIZE), dtype=np.int64)
            cglob_arr = np.zeros((N, COMBAT_GLOBAL_DIM), dtype=np.float32)
            mvec_arr = np.zeros((N, FLAT_MACRO_DIM), dtype=np.float32)
            mask_arr = np.zeros((N, NUM_COMBAT_ACTIONS), dtype=np.bool_)
            act_arr = np.zeros(N, dtype=np.int64)
            logp_arr = np.zeros(N, dtype=np.float32)
            val_arr = np.zeros(N, dtype=np.float32)
            rew_arr = np.zeros(N, dtype=np.float32)
            done_arr = np.zeros(N, dtype=np.float32)

            for t in range(N):
                env.action_mask(mask_buf)
                is_c, hand_c, c_glob, m_vec = extract_flat_obs(state)
                action, logp, val = self.policy.act(state, mask_buf, deterministic=False, rng=self.rng)

                is_c_arr[t] = is_c
                hand_arr[t] = hand_c
                cglob_arr[t] = c_glob
                mvec_arr[t] = m_vec
                mask_arr[t] = mask_buf
                act_arr[t] = action
                logp_arr[t] = logp
                val_arr[t] = val

                if is_c:
                    self.total_combat_steps += 1
                self.total_env_steps += 1

                state, reward, done, info = env.step(action)
                if self.cfg.fixed_hp_shaping > 0.0 and info.get("combat_finished") and info.get("combat_won"):
                    # Suicide-proof dense HP shaping: bonus up to +0.20 per fight won, reduced by w_hp * eff_hp_loss
                    shaping_bonus = max(0.0, 0.20 - self.cfg.fixed_hp_shaping * float(info["effective_hp_loss"]))
                    reward += shaping_bonus

                rew_arr[t] = reward
                done_arr[t] = 1.0 if done else 0.0

                if done:
                    recent_wins.append(1.0 if state.won else 0.0)
                    recent_floors.append(float(state.floor))
                    state = env.reset()

            if done_arr[-1] > 0.5:
                next_val = 0.0
            else:
                env.action_mask(mask_buf)
                _, _, next_val = self.policy.act(state, mask_buf, deterministic=True)

            adv_arr = np.zeros(N, dtype=np.float32)
            last_gae = 0.0
            for t in range(N - 1, -1, -1):
                non_term = 1.0 - done_arr[t]
                nv = next_val if t == N - 1 else val_arr[t + 1]
                delta = rew_arr[t] + self.cfg.gamma * nv * non_term - val_arr[t]
                last_gae = delta + self.cfg.gamma * self.cfg.gae_lambda * non_term * last_gae
                adv_arr[t] = last_gae
            ret_arr = adv_arr + val_arr
            adv_norm = (adv_arr - float(adv_arr.mean())) / (float(adv_arr.std()) + 1e-8)

            is_c_t = torch.from_numpy(is_c_arr)
            hand_t = torch.from_numpy(hand_arr)
            cglob_t = torch.from_numpy(cglob_arr)
            mvec_t = torch.from_numpy(mvec_arr)
            mask_t = torch.from_numpy(mask_arr)
            act_t = torch.from_numpy(act_arr)
            old_logp_t = torch.from_numpy(logp_arr)
            adv_t = torch.from_numpy(adv_norm)
            ret_t = torch.from_numpy(ret_arr)

            indices = np.arange(N)
            for _ in range(self.cfg.ppo_epochs):
                self.rng.shuffle(indices)
                for start in range(0, N, self.cfg.minibatch_size):
                    mb = indices[start : start + self.cfg.minibatch_size]
                    logits, values = self.policy(
                        is_c_t[mb], hand_t[mb], cglob_t[mb], mvec_t[mb], mask_t[mb]
                    )
                    log_probs_all = torch.log_softmax(logits, dim=-1)
                    probs_all = torch.softmax(logits, dim=-1)
                    new_logp = log_probs_all.gather(1, act_t[mb].unsqueeze(1)).squeeze(1)
                    ent = -(probs_all * log_probs_all.clamp_min(-20.0)).sum(dim=-1).mean()

                    ratio = torch.exp(new_logp - old_logp_t[mb])
                    surr1 = ratio * adv_t[mb]
                    surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * adv_t[mb]
                    pg_loss = -torch.min(surr1, surr2).mean()
                    vf_loss = 0.5 * ((values - ret_t[mb]) ** 2).mean()
                    loss = pg_loss + self.cfg.vf_coef * vf_loss - self.cfg.ent_coef * ent

                    self.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.max_grad_norm)
                    self.optimizer.step()

            if verbose and (upd + 1) % max(1, num_updates // 5) == 0:
                w = float(np.mean(recent_wins[-100:])) if recent_wins else 0.0
                fl = float(np.mean(recent_floors[-100:])) if recent_floors else 0.0
                print(
                    f"[FlatPPO(shape={self.cfg.fixed_hp_shaping}) upd {upd + 1}/{num_updates}] "
                    f"win={w:.3f} avg_floor={fl:.2f} combat_steps={self.total_combat_steps}"
                )

        return {
            "win_rate": float(np.mean(recent_wins[-100:])) if recent_wins else 0.0,
            "avg_floor": float(np.mean(recent_floors[-100:])) if recent_floors else 0.0,
            "total_combat_steps": float(self.total_combat_steps),
        }
