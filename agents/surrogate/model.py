"""Surrogate Combat Evaluator M_eval: predicts CombatTelemetry from deck/state/shadow_price."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from env import (
    MAX_POTION_SLOTS,
    NUM_CARD_CODES,
    NUM_COMBAT_ACTIONS,
    NUM_ENCOUNTERS,
    NUM_POTION_TYPES,
    POTION_NONE,
    RELIC_BURNING_BLOOD,
    RELIC_LANTERN,
    RELIC_VAJRA,
    W_HP_MAX,
    W_HP_MIN,
    W_POT_MAX,
    W_RISK_MAX,
    CombatEnv,
    CombatTelemetry,
    ShadowPrice,
)
from agents.combat.policy import CombatPolicyNet

# 32 card counts + 1 deck_size + 3 relics + 2 hp + 3 potion counts + 5 encounter + 4 shadow_price
SURROGATE_INPUT_DIM = NUM_CARD_CODES + 1 + 3 + 2 + NUM_POTION_TYPES + NUM_ENCOUNTERS + 4
_LOG_WHP_SPAN = math.log(W_HP_MAX / W_HP_MIN)


def encode_surrogate_input(
    deck: list[int],
    relic_mask: int,
    hp: int,
    max_hp: int,
    potions: list[int],
    encounter_id: int,
    shadow_price: ShadowPrice,
) -> np.ndarray:
    """Encode (deck_32_counts, relics, hp, potions, encounter_id, shadow_price) -> float32[50]."""
    vec = np.zeros(SURROGATE_INPUT_DIM, dtype=np.float32)
    for c in deck:
        vec[c] += 0.2
    idx = NUM_CARD_CODES
    vec[idx] = len(deck) / 20.0
    idx += 1

    # Relics (3)
    vec[idx] = 1.0 if (relic_mask & (1 << RELIC_BURNING_BLOOD)) else 0.0
    vec[idx + 1] = 1.0 if (relic_mask & (1 << RELIC_VAJRA)) else 0.0
    vec[idx + 2] = 1.0 if (relic_mask & (1 << RELIC_LANTERN)) else 0.0
    idx += 3

    # HP (2)
    vec[idx] = hp / max(1.0, float(max_hp))
    vec[idx + 1] = hp / 70.0
    idx += 2

    # Potion counts (3)
    for p in potions:
        if 0 <= p < NUM_POTION_TYPES:
            vec[idx + p] += 0.5
    idx += NUM_POTION_TYPES

    # Encounter one-hot (5)
    if 0 <= encounter_id < NUM_ENCOUNTERS:
        vec[idx + encounter_id] = 1.0
    idx += NUM_ENCOUNTERS

    # Shadow price (4)
    w_hp_c = min(W_HP_MAX, max(W_HP_MIN, shadow_price.w_hp))
    vec[idx] = w_hp_c / W_HP_MAX
    vec[idx + 1] = math.log(w_hp_c / W_HP_MIN) / _LOG_WHP_SPAN
    vec[idx + 2] = shadow_price.w_pot / W_POT_MAX
    vec[idx + 3] = shadow_price.w_risk / W_RISK_MAX
    return vec


class SurrogateModel(nn.Module):
    """Lightweight MLP surrogate M_eval predicting CombatTelemetry."""

    def __init__(self, input_dim: int = SURROGATE_INPUT_DIM, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 4),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = self.net(x)
        win_logit = raw[:, 0]
        mean_hp_loss = F.softplus(raw[:, 1]) * 10.0
        # Guarantee p90_hp_loss >= mean_hp_loss structurally
        p90_hp_loss = mean_hp_loss + F.softplus(raw[:, 2]) * 10.0
        mean_pot_used = torch.sigmoid(raw[:, 3]) * float(MAX_POTION_SLOTS)
        return win_logit, mean_hp_loss, p90_hp_loss, mean_pot_used

    @torch.no_grad()
    def predict_batch(self, xs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x_t = torch.from_numpy(xs)
        win_logit, mean_hp, p90_hp, mean_pot = self.forward(x_t)
        win_prob = torch.sigmoid(win_logit).numpy()
        return win_prob, mean_hp.numpy(), p90_hp.numpy(), mean_pot.numpy()

    @torch.no_grad()
    def predict_one(
        self,
        deck: list[int],
        relic_mask: int,
        hp: int,
        max_hp: int,
        potions: list[int],
        encounter_id: int,
        shadow_price: ShadowPrice,
    ) -> CombatTelemetry:
        x = encode_surrogate_input(deck, relic_mask, hp, max_hp, potions, encounter_id, shadow_price)
        wp, mh, p90, mp = self.predict_batch(x[None, :])
        return CombatTelemetry(
            win_prob=float(wp[0]),
            mean_hp_loss=float(mh[0]),
            p90_hp_loss=float(p90[0]),
            mean_pot_used=float(mp[0]),
        )


@dataclass
class SurrogateSample:
    x: np.ndarray
    telemetry: CombatTelemetry


def evaluate_combat_mc(
    combat_policy: CombatPolicyNet,
    deck: list[int],
    relic_mask: int,
    hp: int,
    max_hp: int,
    potions: list[int],
    encounter_id: int,
    shadow_price: ShadowPrice,
    k_seeds: int,
    rng: np.random.Generator,
    deterministic_policy: bool = True,
    ascension: int = 0,
) -> tuple[CombatTelemetry, int]:
    """Run K Monte Carlo combat rollouts with frozen pi_combat; return (CombatTelemetry, steps)."""
    env = CombatEnv(rng, ascension=ascension)
    mask_buf = np.zeros(NUM_COMBAT_ACTIONS, dtype=np.bool_)
    wins = 0
    hp_losses: list[float] = []
    pot_uses: list[float] = []
    total_steps = 0

    for _ in range(k_seeds):
        state = env.reset(
            encounter_id=encounter_id,
            deck=deck,
            hp=hp,
            max_hp=max_hp,
            potions=potions,
            relic_mask=relic_mask,
            shadow_price=shadow_price,
        )
        while not state.done:
            env.action_mask(mask_buf)
            act, _, _ = combat_policy.act(
                state, env.shadow_price, mask_buf, deterministic=deterministic_policy, rng=rng
            )
            state, _, _ = env.step(act)
            total_steps += 1
        if state.won:
            wins += 1
        hp_losses.append(float(state.effective_hp_loss()))
        pot_uses.append(float(state.potions_used))

    hp_arr = np.asarray(hp_losses, dtype=np.float32)
    telemetry = CombatTelemetry(
        win_prob=wins / max(1, k_seeds),
        mean_hp_loss=float(hp_arr.mean()),
        p90_hp_loss=float(np.percentile(hp_arr, 90)),
        mean_pot_used=float(np.mean(pot_uses)),
    )
    return telemetry, total_steps


def collect_surrogate_dataset(
    combat_policy: CombatPolicyNet,
    scenarios: list[tuple[list[int], int, int, int, list[int], int, ShadowPrice]],
    k_seeds: int,
    rng: np.random.Generator,
    ascension: int = 0,
) -> tuple[list[SurrogateSample], int]:
    """Roll out K seeds per scenario (deck, relic_mask, hp, max_hp, potions, encounter_id, sp)."""
    samples: list[SurrogateSample] = []
    total_steps = 0
    for deck, relic_mask, hp, max_hp, potions, enc_id, sp in scenarios:
        tel, steps = evaluate_combat_mc(
            combat_policy=combat_policy,
            deck=deck,
            relic_mask=relic_mask,
            hp=hp,
            max_hp=max_hp,
            potions=potions,
            encounter_id=enc_id,
            shadow_price=sp,
            k_seeds=k_seeds,
            rng=rng,
            ascension=ascension,
        )
        x = encode_surrogate_input(deck, relic_mask, hp, max_hp, potions, enc_id, sp)
        samples.append(SurrogateSample(x=x, telemetry=tel))
        total_steps += steps
    return samples, total_steps


def train_surrogate(
    model: SurrogateModel,
    samples: list[SurrogateSample],
    epochs: int = 25,
    batch_size: int = 128,
    lr: float = 2e-3,
    seed: int = 0,
) -> dict[str, float]:
    """Fit M_eval via BCE (win_prob) + MSE (mean_hp_loss, p90_hp_loss, mean_pot_used)."""
    if not samples:
        return {"loss": 0.0, "win_mae": 0.0, "hp_mae": 0.0}

    rng = np.random.default_rng(seed)
    X = np.stack([s.x for s in samples], axis=0)
    y_win = np.array([s.telemetry.win_prob for s in samples], dtype=np.float32)
    y_mhp = np.array([s.telemetry.mean_hp_loss for s in samples], dtype=np.float32)
    y_p90 = np.array([s.telemetry.p90_hp_loss for s in samples], dtype=np.float32)
    y_pot = np.array([s.telemetry.mean_pot_used for s in samples], dtype=np.float32)

    X_t = torch.from_numpy(X)
    yw_t = torch.from_numpy(y_win)
    ym_t = torch.from_numpy(y_mhp)
    yp90_t = torch.from_numpy(y_p90)
    ypot_t = torch.from_numpy(y_pot)

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    n = len(samples)
    idx = np.arange(n)
    last_loss = 0.0

    model.train()
    for _ in range(epochs):
        rng.shuffle(idx)
        for start in range(0, n, batch_size):
            mb = idx[start : start + batch_size]
            win_logit, pred_mhp, pred_p90, pred_pot = model(X_t[mb])
            loss_win = F.binary_cross_entropy_with_logits(win_logit, yw_t[mb])
            loss_mhp = F.mse_loss(pred_mhp / 30.0, ym_t[mb] / 30.0)
            loss_p90 = F.mse_loss(pred_p90 / 30.0, yp90_t[mb] / 30.0)
            loss_pot = F.mse_loss(pred_pot, ypot_t[mb])
            loss = loss_win + loss_mhp + loss_p90 + 0.5 * loss_pot

            opt.zero_grad()
            loss.backward()
            opt.step()
            last_loss = float(loss.item())

    model.eval()
    with torch.no_grad():
        wp, pm, _, _ = model.predict_batch(X)
        win_mae = float(np.mean(np.abs(wp - y_win)))
        hp_mae = float(np.mean(np.abs(pm - y_mhp)))
    return {"loss": last_loss, "win_mae": win_mae, "hp_mae": hp_mae}
