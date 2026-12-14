"""Clean, transparent Shadow-Price-Conditioned Combat PPO trainer & deck generators."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import torch
import torch.nn as nn

from env import (
    BASE_MAX_HP,
    BATTLE_TRANCE,
    BLOODLETTING,
    BODY_SLAM,
    CLEAVE,
    DEFEND,
    DOUBLE_TAP,
    ENC_CULTIST,
    ENC_GREMLIN_NOB,
    ENC_JAW_WORM,
    ENC_MINI_GUARDIAN,
    ENC_TWO_LOUSES,
    FLEX,
    HEAVY_BLADE,
    INFLAME,
    IRON_WAVE,
    MAX_POTION_SLOTS,
    NUM_COMBAT_ACTIONS,
    NUM_ENCOUNTERS,
    NUM_POTION_TYPES,
    POMMEL_STRIKE,
    POTION_NONE,
    RELIC_BURNING_BLOOD,
    RELIC_LANTERN,
    RELIC_VAJRA,
    REWARD_CARD_IDS,
    SEEING_RED,
    SHRUG_IT_OFF,
    STRIKE,
    TWIN_STRIKE,
    W_HP_MAX,
    W_HP_MIN,
    W_POT_MAX,
    W_POT_MIN,
    W_RISK_MAX,
    W_RISK_MIN,
    CombatEnv,
    ShadowPrice,
    encode_card,
    is_upgraded,
    starter_deck,
    upgrade_card,
)
from env.contracts import burning_blood_heal_for
from env.run_env import starting_hp_for
from .features import COMBAT_GLOBAL_DIM, extract_combat_features
from .policy import CombatPolicyNet

# Archetype pools for Phase 0 Warmup & Phase 3 30% diversity injection
_ARCHETYPE_POOLS: dict[str, tuple[int, ...]] = {
    "strength": (FLEX, INFLAME, TWIN_STRIKE, HEAVY_BLADE, DOUBLE_TAP, POMMEL_STRIKE),
    "block_slam": (SHRUG_IT_OFF, BODY_SLAM, IRON_WAVE, BATTLE_TRANCE, DOUBLE_TAP),
    "cycle_energy": (POMMEL_STRIKE, BATTLE_TRANCE, SEEING_RED, BLOODLETTING, CLEAVE, DOUBLE_TAP),
    "balanced": REWARD_CARD_IDS,
}


def sample_shadow_price(rng: np.random.Generator) -> ShadowPrice:
    """Sample diverse ShadowPrice vectors with bimodal/log-uniform w_hp to sharpen HP trade-off sensitivity."""
    u = float(rng.random())
    if u < 0.25:
        w_hp = float(rng.uniform(W_HP_MIN, 0.02))
    elif u < 0.50:
        w_hp = float(rng.uniform(0.15, W_HP_MAX))
    else:
        log_whp = float(rng.uniform(math.log(W_HP_MIN), math.log(W_HP_MAX)))
        w_hp = math.exp(log_whp)
    w_pot = float(rng.uniform(W_POT_MIN, W_POT_MAX))
    w_risk = float(rng.uniform(W_RISK_MIN, W_RISK_MAX))
    return ShadowPrice(w_hp=w_hp, w_pot=w_pot, w_risk=w_risk)


def generate_diverse_deck(
    rng: np.random.Generator,
    archetype: str | None = None,
) -> list[int]:
    """Generate a valid deck of size 10..22 across archetypes with random upgrades & removals."""
    deck = starter_deck()
    if archetype is None:
        names = tuple(_ARCHETYPE_POOLS.keys())
        archetype = names[int(rng.integers(0, len(names)))]
    pool = _ARCHETYPE_POOLS[archetype]

    # Optionally remove 0..2 Strikes/Defends
    n_remove = int(rng.integers(0, 3))
    for _ in range(n_remove):
        if len(deck) > 6:
            deck.pop(int(rng.integers(0, len(deck))))

    # Add 2..12 archetype/random cards
    n_add = int(rng.integers(2, 13))
    for _ in range(n_add):
        if len(deck) >= 22:
            break
        if float(rng.random()) < 0.75:
            cid = pool[int(rng.integers(0, len(pool)))]
        else:
            cid = REWARD_CARD_IDS[int(rng.integers(0, len(REWARD_CARD_IDS)))]
        upg = float(rng.random()) < 0.25
        deck.append(encode_card(cid, upg))

    # Randomly upgrade 0..3 existing cards
    n_upg = int(rng.integers(0, 4))
    for _ in range(n_upg):
        unupg = [i for i, c in enumerate(deck) if not is_upgraded(c)]
        if not unupg:
            break
        pick = unupg[int(rng.integers(0, len(unupg)))]
        deck[pick] = upgrade_card(deck[pick])

    # Ensure Bloodletting appears regularly during warmup so w_hp sensitivity is well-trained
    if float(rng.random()) < 0.30 and len(deck) < 22:
        if not any((c >> 1) == BLOODLETTING for c in deck):
            deck.append(encode_card(BLOODLETTING, float(rng.random()) < 0.35))

    # Ensure size stays in [10, 22]
    while len(deck) < 10:
        cid = pool[int(rng.integers(0, len(pool)))]
        deck.append(encode_card(cid, False))
    return deck[:22]


def mutate_deck(deck: list[int], rng: np.random.Generator) -> list[int]:
    """Mutate an existing deck (for Phase 3 30% diversity injection)."""
    out = deck.copy()
    op = int(rng.integers(0, 3))
    if op == 0 and len(out) < 22:
        # Inject a high-skill synergy card
        synergy = (BODY_SLAM, DOUBLE_TAP, FLEX, BLOODLETTING, BATTLE_TRANCE, HEAVY_BLADE, INFLAME)
        cid = synergy[int(rng.integers(0, len(synergy)))]
        out.append(encode_card(cid, float(rng.random()) < 0.35))
    elif op == 1:
        unupg = [i for i, c in enumerate(out) if not is_upgraded(c)]
        if unupg:
            idx = unupg[int(rng.integers(0, len(unupg)))]
            out[idx] = upgrade_card(out[idx])
    elif op == 2 and len(out) > 10:
        out.pop(int(rng.integers(0, len(out))))
    return out


def sample_random_combat_setup(
    rng: np.random.Generator,
    deck_pool: list[list[int]] | None = None,
    macro_deck_pool: list[list[int]] | None = None,
    ascension: int = 0,
) -> tuple[int, list[int], int, int, list[int], int, ShadowPrice]:
    """Sample (encounter_id, deck, hp, max_hp, potions, relic_mask, shadow_price)."""
    # Bias toward harder encounters (Nob & Guardian), stronger Boss focus at high Ascension
    if ascension >= 7:
        enc_probs = (0.14, 0.14, 0.12, 0.24, 0.36)
    else:
        enc_probs = (0.18, 0.18, 0.16, 0.24, 0.24)
    enc = int(rng.choice(NUM_ENCOUNTERS, p=enc_probs))

    if macro_deck_pool and float(rng.random()) < 0.70:
        deck = macro_deck_pool[int(rng.integers(0, len(macro_deck_pool)))].copy()
    elif deck_pool and float(rng.random()) < 0.70:
        deck = deck_pool[int(rng.integers(0, len(deck_pool)))].copy()
    elif macro_deck_pool:
        deck = mutate_deck(macro_deck_pool[int(rng.integers(0, len(macro_deck_pool)))], rng)
    else:
        deck = generate_diverse_deck(rng)

    _, max_hp = starting_hp_for(ascension)
    hp = int(rng.integers(max(18, int(max_hp * 0.35)), max_hp + 1))

    # Sample 0..2 potions
    potions = [POTION_NONE] * MAX_POTION_SLOTS
    for slot in range(MAX_POTION_SLOTS):
        if float(rng.random()) < 0.35:
            potions[slot] = int(rng.integers(0, NUM_POTION_TYPES))

    relic_mask = 1 << RELIC_BURNING_BLOOD
    if enc in (ENC_GREMLIN_NOB, ENC_MINI_GUARDIAN) or float(rng.random()) < 0.3:
        if float(rng.random()) < 0.35:
            relic_mask |= 1 << RELIC_VAJRA
        if float(rng.random()) < 0.35:
            relic_mask |= 1 << RELIC_LANTERN

    sp = sample_shadow_price(rng)
    return enc, deck, hp, max_hp, potions, relic_mask, sp


def _combat_potential(state, sp: ShadowPrice) -> float:
    """Exact telescoping potential whose step deltas sum identically to terminal R_combat.

    Provides immediate step-level credit for Bloodletting HP loss, potion usage, and damage taken
    without altering the exact AGENTS.md terminal reward sum.
    """
    post_heal = burning_blood_heal_for(state.ascension) if state.has_burning_blood else 0
    pot_start = min(state.player_max_hp, state.hp_start + post_heal)
    pot_now = min(state.player_max_hp, state.player_hp + post_heal)
    running_eff_loss = float(max(0, pot_start - pot_now))
    return -sp.w_hp * running_eff_loss - sp.w_pot * float(state.potions_used)


@dataclass
class CombatPPOConfig:
    lr: float = 1e-3
    gamma: float = 0.998
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.015
    ent_coef_end: float = 0.004
    max_grad_norm: float = 0.5
    ppo_epochs: int = 4
    minibatch_size: int = 256
    steps_per_update: int = 2048


class CombatPPOTrainer:
    """Transparent on-policy PPO trainer for Shadow-Price-Conditioned Combat AI."""

    def __init__(
        self,
        policy: CombatPolicyNet,
        config: CombatPPOConfig | None = None,
        seed: int = 0,
        ascension: int = 0,
    ) -> None:
        self.policy = policy
        self.cfg = config or CombatPPOConfig()
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.cfg.lr)
        self.rng = np.random.default_rng(seed)
        self.ascension = ascension
        self.total_combat_steps = 0

    def train_updates(
        self,
        num_updates: int,
        deck_pool: list[list[int]] | None = None,
        macro_deck_pool: list[list[int]] | None = None,
        verbose: bool = False,
    ) -> dict[str, float]:
        env = CombatEnv(self.rng, ascension=self.ascension)
        mask_buf = np.zeros(NUM_COMBAT_ACTIONS, dtype=np.bool_)

        recent_wins: list[float] = []
        recent_rewards: list[float] = []
        last_loss = 0.0

        for upd in range(num_updates):
            N = self.cfg.steps_per_update
            hand_arr = np.zeros((N, 10), dtype=np.int64)
            glob_arr = np.zeros((N, COMBAT_GLOBAL_DIM), dtype=np.float32)
            mask_arr = np.zeros((N, NUM_COMBAT_ACTIONS), dtype=np.bool_)
            act_arr = np.zeros(N, dtype=np.int64)
            logp_arr = np.zeros(N, dtype=np.float32)
            val_arr = np.zeros(N, dtype=np.float32)
            rew_arr = np.zeros(N, dtype=np.float32)
            done_arr = np.zeros(N, dtype=np.float32)

            enc, deck, hp, max_hp, potions, relic_mask, sp = sample_random_combat_setup(
                self.rng, deck_pool=deck_pool, macro_deck_pool=macro_deck_pool, ascension=self.ascension
            )
            state = env.reset(
                encounter_id=enc,
                deck=deck,
                hp=hp,
                max_hp=max_hp,
                potions=potions,
                relic_mask=relic_mask,
                shadow_price=sp,
            )
            prev_phi = _combat_potential(state, env.shadow_price)

            for t in range(N):
                env.action_mask(mask_buf)
                hand_np, glob_np = extract_combat_features(state, env.shadow_price)
                action, logp, val = self.policy.act(
                    state, env.shadow_price, mask_buf, deterministic=False, rng=self.rng
                )

                hand_arr[t] = hand_np
                glob_arr[t] = glob_np
                mask_arr[t] = mask_buf
                act_arr[t] = action
                logp_arr[t] = logp
                val_arr[t] = val

                state, reward, done = env.step(action)
                if done:
                    # Terminal residual ensures sum(step_rewards) == exact R_combat!
                    step_rew = reward - prev_phi
                else:
                    cur_phi = _combat_potential(state, env.shadow_price)
                    step_rew = cur_phi - prev_phi
                    prev_phi = cur_phi

                rew_arr[t] = step_rew
                done_arr[t] = 1.0 if done else 0.0
                self.total_combat_steps += 1

                if done:
                    recent_wins.append(1.0 if state.won else 0.0)
                    recent_rewards.append(reward)
                    enc, deck, hp, max_hp, potions, relic_mask, sp = sample_random_combat_setup(
                        self.rng, deck_pool=deck_pool, macro_deck_pool=macro_deck_pool, ascension=self.ascension
                    )
                    state = env.reset(
                        encounter_id=enc,
                        deck=deck,
                        hp=hp,
                        max_hp=max_hp,
                        potions=potions,
                        relic_mask=relic_mask,
                        shadow_price=sp,
                    )
                    prev_phi = _combat_potential(state, env.shadow_price)

            # Bootstrap last value
            if done_arr[-1] > 0.5:
                next_val = 0.0
            else:
                env.action_mask(mask_buf)
                _, _, next_val = self.policy.act(
                    state, env.shadow_price, mask_buf, deterministic=True
                )

            # Compute GAE advantages & returns
            adv_arr = np.zeros(N, dtype=np.float32)
            last_gae = 0.0
            for t in range(N - 1, -1, -1):
                non_term = 1.0 - done_arr[t]
                nv = next_val if t == N - 1 else val_arr[t + 1]
                delta = rew_arr[t] + self.cfg.gamma * nv * non_term - val_arr[t]
                last_gae = delta + self.cfg.gamma * self.cfg.gae_lambda * non_term * last_gae
                adv_arr[t] = last_gae
            ret_arr = adv_arr + val_arr
            adv_std = float(adv_arr.std()) + 1e-8
            adv_norm = (adv_arr - float(adv_arr.mean())) / adv_std

            # PPO epochs
            hand_t = torch.from_numpy(hand_arr)
            glob_t = torch.from_numpy(glob_arr)
            mask_t = torch.from_numpy(mask_arr)
            act_t = torch.from_numpy(act_arr)
            old_logp_t = torch.from_numpy(logp_arr)
            adv_t = torch.from_numpy(adv_norm)
            ret_t = torch.from_numpy(ret_arr)

            # Linear entropy annealing across updates in this call for crisp micro-ordering
            frac = upd / max(1, num_updates - 1)
            cur_ent_coef = self.cfg.ent_coef + frac * (self.cfg.ent_coef_end - self.cfg.ent_coef)

            indices = np.arange(N)
            for _ in range(self.cfg.ppo_epochs):
                self.rng.shuffle(indices)
                for start in range(0, N, self.cfg.minibatch_size):
                    mb = indices[start : start + self.cfg.minibatch_size]
                    logits, values = self.policy(hand_t[mb], glob_t[mb], mask_t[mb])
                    log_probs_all = torch.log_softmax(logits, dim=-1)
                    probs_all = torch.softmax(logits, dim=-1)
                    new_logp = log_probs_all.gather(1, act_t[mb].unsqueeze(1)).squeeze(1)

                    # Masked entropy
                    ent = -(probs_all * log_probs_all.clamp_min(-20.0)).sum(dim=-1).mean()

                    ratio = torch.exp(new_logp - old_logp_t[mb])
                    surr1 = ratio * adv_t[mb]
                    surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * adv_t[mb]
                    pg_loss = -torch.min(surr1, surr2).mean()
                    vf_loss = 0.5 * ((values - ret_t[mb]) ** 2).mean()
                    loss = pg_loss + self.cfg.vf_coef * vf_loss - cur_ent_coef * ent

                    self.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.max_grad_norm)
                    self.optimizer.step()
                    last_loss = float(loss.item())

            if verbose and (upd + 1) % max(1, num_updates // 5) == 0:
                w = float(np.mean(recent_wins[-200:])) if recent_wins else 0.0
                r = float(np.mean(recent_rewards[-200:])) if recent_rewards else 0.0
                print(f"[CombatPPO upd {upd + 1}/{num_updates}] win_rate={w:.3f} mean_rew={r:.3f} loss={last_loss:.4f}")

        return {
            "win_rate": float(np.mean(recent_wins[-200:])) if recent_wins else 0.0,
            "mean_reward": float(np.mean(recent_rewards[-200:])) if recent_rewards else 0.0,
            "last_loss": last_loss,
            "total_combat_steps": float(self.total_combat_steps),
        }
