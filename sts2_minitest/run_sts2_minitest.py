"""Real STS2 Act 1a (Overgrowth) Ironclad MiniTest: Dual-AI + Surrogate vs Flat PPO.

Run:
    python -m sts2_minitest.run_sts2_minitest --ascension 9
"""
from __future__ import annotations

import argparse
from collections import Counter
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from env.contracts import (
    END_TURN_ACTION,
    MAX_ENEMIES,
    MAX_HAND_SIZE,
    MAX_POTION_SLOTS,
    NUM_COMBAT_ACTIONS,
    ShadowPrice,
    W_HP_MAX,
    W_HP_MIN,
    W_POT_MAX,
    W_POT_MIN,
    W_RISK_MAX,
    W_RISK_MIN,
    compute_combat_reward,
)
from env.potions_relics import (
    NUM_POTION_TYPES,
    POTION_FIRE,
    POTION_NAMES,
    POTION_NONE,
    RELIC_BURNING_BLOOD,
    RELIC_LANTERN,
    RELIC_NAMES,
    RELIC_VAJRA,
)
from sts2_minitest.env_sts2 import (
    S2_ANGER,
    S2_BASH,
    S2_BATTLE_TRANCE,
    S2_BLOODLETTING,
    S2_BODY_SLAM,
    S2_BREAKTHROUGH,
    S2_CARD_TABLE,
    S2_ENC_BYGONE_EFFIGY,
    S2_ENC_NIBBIT,
    S2_ENC_NIBBIT_PAIR,
    S2_ENC_VANTOM,
    S2_ENC_WURM,
    S2_ENCOUNTER_NAMES,
    S2_HAND_PAD_ID,
    S2_HEAVY_BLADE,
    S2_INFLAME,
    S2_IRON_WAVE,
    S2_IRONCLAD_MAX_HP,
    S2_MOLTEN_FIST,
    S2_NUM_CARD_CODES,
    S2_NUM_ENCOUNTERS,
    S2_NUM_INTENT_TYPES,
    S2_PHASE_CAMP,
    S2_PHASE_COMBAT,
    S2_PHASE_MAP,
    S2_PHASE_REWARD,
    S2_PHASE_SHOP,
    S2_POMMEL_STRIKE,
    S2_REWARD_CARD_IDS,
    S2_SHRUG_IT_OFF,
    S2_SWORD_BOOMERANG,
    S2_TREMBLE,
    S2_TWIN_STRIKE,
    S2CombatState,
    S2RunEnv,
    S2RunState,
    create_s2_combat,
    s2_action_mask,
    s2_cid,
    s2_encode,
    s2_is_upg,
    s2_starter_deck,
    s2_upgrade,
    step_s2_combat,
)

_LOG_WHP_SPAN = math.log(W_HP_MAX / W_HP_MIN)

# Feature dimensions tailored for real STS2 Overgrowth (Slippery, Slow, 36 card codes incl. Wound!)
S2_GLOBAL_DIM = 10 + 4 + 3 + 8 + S2_NUM_ENCOUNTERS + (S2_NUM_CARD_CODES * 2) + (MAX_ENEMIES * (11 + S2_NUM_INTENT_TYPES))
S2_SURR_DIM = S2_NUM_CARD_CODES + 1 + 3 + 2 + NUM_POTION_TYPES + S2_NUM_ENCOUNTERS + 4
S2_MACRO_FEAT_DIM = 12 + 10
S2_FLAT_MACRO_DIM = 6 + 7 + 3 + 8 + S2_NUM_CARD_CODES * 3 + 5


def s2_extract_combat_obs(state: S2CombatState, sp: ShadowPrice) -> tuple[np.ndarray, np.ndarray]:
    hand_c = np.full(MAX_HAND_SIZE, S2_HAND_PAD_ID, dtype=np.int64)
    for i in range(min(len(state.hand), MAX_HAND_SIZE)):
        hand_c[i] = state.hand[i]
    v = np.zeros(S2_GLOBAL_DIM, dtype=np.float32)
    idx = 0
    v[idx] = state.player_hp / max(1.0, float(state.player_max_hp))
    v[idx + 1] = state.player_hp / 80.0
    v[idx + 2] = state.energy / 5.0
    v[idx + 3] = state.block / 30.0
    v[idx + 4] = state.strength / 10.0
    v[idx + 5] = 1.0 if state.no_draw else 0.0
    v[idx + 6] = min(state.turn, 20) / 20.0
    v[idx + 7] = len(state.hand) / 10.0
    v[idx + 8] = len(state.draw_pile) / 20.0
    v[idx + 9] = len(state.discard_pile) / 20.0
    idx += 10

    whp = min(W_HP_MAX, max(W_HP_MIN, sp.w_hp))
    v[idx] = whp / W_HP_MAX
    v[idx + 1] = math.log(whp / W_HP_MIN) / _LOG_WHP_SPAN
    v[idx + 2] = sp.w_pot / W_POT_MAX
    v[idx + 3] = sp.w_risk / W_RISK_MAX
    idx += 4

    v[idx] = 1.0 if (state.relic_mask & (1 << RELIC_BURNING_BLOOD)) else 0.0
    v[idx + 1] = 1.0 if (state.relic_mask & (1 << RELIC_VAJRA)) else 0.0
    v[idx + 2] = 1.0 if (state.relic_mask & (1 << RELIC_LANTERN)) else 0.0
    idx += 3

    for p in range(MAX_POTION_SLOTS):
        pot = state.potions[p]
        if pot == POTION_NONE:
            v[idx] = 1.0
        else:
            v[idx + 1 + pot] = 1.0
        idx += 4

    v[idx + state.encounter_id] = 1.0
    idx += S2_NUM_ENCOUNTERS

    for c in state.draw_pile:
        v[idx + c] += 0.2
    idx += S2_NUM_CARD_CODES
    for c in state.discard_pile:
        v[idx + c] += 0.2
    idx += S2_NUM_CARD_CODES

    stride = 11 + S2_NUM_INTENT_TYPES
    for slot in range(MAX_ENEMIES):
        if slot < len(state.enemies):
            e = state.enemies[slot]
            if e.alive:
                v[idx] = 1.0
                v[idx + 1] = e.hp / 185.0
                v[idx + 2] = e.hp / max(1.0, float(e.max_hp))
                v[idx + 3] = e.block / 30.0
                v[idx + 4] = e.strength / 10.0
                v[idx + 5] = e.vulnerable / 5.0
                v[idx + 6] = e.slippery / 9.0           # Crucial for Vantom!
                v[idx + 7] = 1.0 if e.slippery > 0 else 0.0
                v[idx + 8] = 1.0 if e.has_slow else 0.0 # Crucial for Bygone Effigy!
                v[idx + 9] = e.slow_stacks / 6.0
                tot_dmg = max(0, e.intent_damage + e.strength) * e.intent_hits if e.intent_hits > 0 else 0
                v[idx + 10] = tot_dmg / 30.0
                v[idx + 11 + e.intent_type] = 1.0
        idx += stride
    return hand_c, v


class S2CombatNet(nn.Module):
    def __init__(self, hidden: int = 128) -> None:
        super().__init__()
        self.emb = nn.Embedding(S2_NUM_CARD_CODES + 1, 24, padding_idx=S2_HAND_PAD_ID)
        self.g_enc = nn.Sequential(
            nn.Linear(S2_GLOBAL_DIM, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
        )
        self.card_head = nn.Sequential(nn.Linear(hidden + 24 + 4, 64), nn.SiLU(), nn.Linear(64, MAX_ENEMIES))
        self.util_head = nn.Sequential(nn.Linear(hidden + 4, 64), nn.SiLU(), nn.Linear(64, 7))
        self.val_head = nn.Sequential(nn.Linear(hidden + 24 + 4, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, hc: torch.Tensor, gv: torch.Tensor, mask: torch.Tensor):
        sp = gv[:, 10:14]
        g = self.g_enc(gv)
        he = self.emb(hc)
        ge = g.unsqueeze(1).expand(-1, MAX_HAND_SIZE, -1)
        spe = sp.unsqueeze(1).expand(-1, MAX_HAND_SIZE, -1)
        cl = self.card_head(torch.cat([ge, he, spe], dim=-1)).reshape(-1, 30)
        ul = self.util_head(torch.cat([g, sp], dim=-1))
        logits = torch.cat([cl, ul], dim=-1).masked_fill(~mask, -1e9)
        npad = (hc != S2_HAND_PAD_ID).float().unsqueeze(-1)
        hp = (he * npad).sum(dim=1) / npad.sum(dim=1).clamp_min(1.0)
        val = self.val_head(torch.cat([g, hp, sp], dim=-1)).squeeze(-1)
        return logits, val

    @torch.no_grad()
    def act(self, s: S2CombatState, sp: ShadowPrice, mask: np.ndarray, deterministic: bool = False, rng=None):
        hc, gv = s2_extract_combat_obs(s, sp)
        logits, val = self.forward(
            torch.from_numpy(hc).unsqueeze(0),
            torch.from_numpy(gv).unsqueeze(0),
            torch.from_numpy(mask).unsqueeze(0),
        )
        probs = torch.softmax(logits, dim=-1)[0].numpy().astype(np.float64)
        if deterministic:
            a = int(torch.argmax(logits, dim=-1).item())
            return a, float(np.log(max(probs[a], 1e-12))), float(val.item())
        probs = np.where(mask, probs, 0.0)
        ps = probs.sum()
        if ps <= 0:
            legal = np.flatnonzero(mask)
            a = int(legal[int(rng.integers(0, len(legal)))])
            return a, -float(np.log(len(legal))), float(val.item())
        probs /= ps
        a = int(rng.choice(NUM_COMBAT_ACTIONS, p=probs))
        return a, float(np.log(max(probs[a], 1e-12))), float(val.item())


def s2_surr_vec(deck, relic_mask, hp, max_hp, potions, enc_id, sp: ShadowPrice) -> np.ndarray:
    v = np.zeros(S2_SURR_DIM, dtype=np.float32)
    for c in deck:
        v[c] += 0.2
    idx = S2_NUM_CARD_CODES
    v[idx] = len(deck) / 20.0
    idx += 1
    v[idx] = 1.0 if (relic_mask & (1 << RELIC_BURNING_BLOOD)) else 0.0
    v[idx + 1] = 1.0 if (relic_mask & (1 << RELIC_VAJRA)) else 0.0
    v[idx + 2] = 1.0 if (relic_mask & (1 << RELIC_LANTERN)) else 0.0
    idx += 3
    v[idx] = hp / max(1.0, float(max_hp))
    v[idx + 1] = hp / 80.0
    idx += 2
    for p in potions:
        if 0 <= p < NUM_POTION_TYPES:
            v[idx + p] += 0.5
    idx += NUM_POTION_TYPES
    v[idx + enc_id] = 1.0
    idx += S2_NUM_ENCOUNTERS
    whp = min(W_HP_MAX, max(W_HP_MIN, sp.w_hp))
    v[idx] = whp / W_HP_MAX
    v[idx + 1] = math.log(whp / W_HP_MIN) / _LOG_WHP_SPAN
    v[idx + 2] = sp.w_pot / W_POT_MAX
    v[idx + 3] = sp.w_risk / W_RISK_MAX
    return v


class S2Surrogate(nn.Module):
    def __init__(self, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(S2_SURR_DIM, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, 4),
        )

    def forward(self, x: torch.Tensor):
        r = self.net(x)
        wl = r[:, 0]
        mh = F.softplus(r[:, 1]) * 10.0
        p90 = mh + F.softplus(r[:, 2]) * 10.0
        mp = torch.sigmoid(r[:, 3]) * 2.0
        return wl, mh, p90, mp

    @torch.no_grad()
    def predict(self, xs: np.ndarray):
        wl, mh, p90, mp = self.forward(torch.from_numpy(xs))
        return torch.sigmoid(wl).numpy(), mh.numpy(), p90.numpy(), mp.numpy()


class S2MacroNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(S2_MACRO_FEAT_DIM, 1)
        self.mlp = nn.Sequential(nn.Linear(S2_MACRO_FEAT_DIM, 64), nn.SiLU(), nn.Linear(64, 1))
        with torch.no_grad():
            self.lin.weight.zero_()
            self.lin.bias.zero_()
            w = self.lin.weight[0]
            w[0], w[1] = 1.0, -0.8
            w[4], w[5], w[6] = 1.2, -0.6, -0.4
            w[8], w[9], w[10] = 2.8, -0.5, -0.4
            w[12], w[14], w[15], w[16], w[21] = 1.5, 0.25, -0.25, 0.6, 0.5
            for p in self.mlp.parameters():
                p.mul_(0.1)

    def score(self, f: torch.Tensor) -> torch.Tensor:
        return (self.lin(f) + self.mlp(f)).squeeze(-1)


_S2_ARCHETYPES = (
    (S2_SWORD_BOOMERANG, S2_TWIN_STRIKE, S2_INFLAME, S2_ANGER, S2_HEAVY_BLADE),
    (S2_TREMBLE, S2_MOLTEN_FIST, S2_BREAKTHROUGH, S2_POMMEL_STRIKE, S2_IRON_WAVE),
    (S2_SHRUG_IT_OFF, S2_BODY_SLAM, S2_BATTLE_TRANCE, S2_BLOODLETTING, S2_ANGER),
    S2_REWARD_CARD_IDS,
)


def s2_gen_deck(rng: np.random.Generator) -> list[int]:
    deck = s2_starter_deck()
    pool = _S2_ARCHETYPES[int(rng.integers(0, len(_S2_ARCHETYPES)))]
    for _ in range(int(rng.integers(0, 3))):
        if len(deck) > 6:
            deck.pop(int(rng.integers(0, len(deck))))
    for _ in range(int(rng.integers(3, 12))):
        if len(deck) >= 20:
            break
        cid = pool[int(rng.integers(0, len(pool)))] if float(rng.random()) < 0.75 else S2_REWARD_CARD_IDS[int(rng.integers(0, len(S2_REWARD_CARD_IDS)))]
        deck.append(s2_encode(cid, float(rng.random()) < 0.25))
    for _ in range(int(rng.integers(0, 3))):
        un = [i for i, c in enumerate(deck) if not s2_is_upg(c)]
        if un:
            idx = un[int(rng.integers(0, len(un)))]
            deck[idx] = s2_upgrade(deck[idx])
    return deck


def s2_sample_sp(rng: np.random.Generator) -> ShadowPrice:
    log_whp = float(rng.uniform(math.log(W_HP_MIN), math.log(W_HP_MAX)))
    return ShadowPrice(
        w_hp=math.exp(log_whp),
        w_pot=float(rng.uniform(W_POT_MIN, W_POT_MAX)),
        w_risk=float(rng.uniform(W_RISK_MIN, W_RISK_MAX)),
    )


def _s2_potential(s: S2CombatState, sp: ShadowPrice) -> float:
    heal = 6 if s.has_burning_blood else 0
    ps = min(s.player_max_hp, s.hp_start + heal)
    pn = min(s.player_max_hp, s.player_hp + heal)
    return -sp.w_hp * float(max(0, ps - pn)) - sp.w_pot * float(s.potions_used)


def train_s2_combat_ppo(
    net: S2CombatNet,
    opt: torch.optim.Optimizer,
    rng: np.random.Generator,
    num_updates: int,
    steps_per_upd: int,
    ascension: int,
    deck_pool: list[list[int]],
    macro_decks: list[list[int]] | None = None,
    ent_start: float = 0.015,
    ent_end: float = 0.004,
) -> tuple[float, int]:
    enc_probs = (0.14, 0.14, 0.14, 0.23, 0.35)
    mask = np.zeros(NUM_COMBAT_ACTIONS, dtype=np.bool_)
    wins: list[float] = []
    total_steps = 0

    def reset_one():
        enc = int(rng.choice(S2_NUM_ENCOUNTERS, p=enc_probs))
        if macro_decks and float(rng.random()) < 0.70:
            deck = macro_decks[int(rng.integers(0, len(macro_decks)))].copy()
        elif float(rng.random()) < 0.75:
            deck = deck_pool[int(rng.integers(0, len(deck_pool)))].copy()
        else:
            deck = s2_gen_deck(rng)
        hp = int(rng.integers(32, S2_IRONCLAD_MAX_HP + 1))
        pots = [int(rng.integers(0, NUM_POTION_TYPES)) if float(rng.random()) < 0.38 else POTION_NONE for _ in range(2)]
        rm = 1 << RELIC_BURNING_BLOOD
        if float(rng.random()) < 0.30: rm |= 1 << RELIC_VAJRA
        if float(rng.random()) < 0.30: rm |= 1 << RELIC_LANTERN
        sp = s2_sample_sp(rng)
        st = create_s2_combat(enc, deck, hp, S2_IRONCLAD_MAX_HP, pots, rm, rng, ascension)
        return st, sp

    state, sp = reset_one()
    prev_phi = _s2_potential(state, sp)

    for upd in range(num_updates):
        N = steps_per_upd
        hc_a = np.zeros((N, MAX_HAND_SIZE), dtype=np.int64)
        gv_a = np.zeros((N, S2_GLOBAL_DIM), dtype=np.float32)
        m_a = np.zeros((N, NUM_COMBAT_ACTIONS), dtype=np.bool_)
        a_a = np.zeros(N, dtype=np.int64)
        lp_a = np.zeros(N, dtype=np.float32)
        v_a = np.zeros(N, dtype=np.float32)
        r_a = np.zeros(N, dtype=np.float32)
        d_a = np.zeros(N, dtype=np.float32)

        for t in range(N):
            s2_action_mask(state, mask)
            hc, gv = s2_extract_combat_obs(state, sp)
            act, lp, val = net.act(state, sp, mask, deterministic=False, rng=rng)
            hc_a[t], gv_a[t], m_a[t], a_a[t], lp_a[t], v_a[t] = hc, gv, mask, act, lp, val
            step_s2_combat(state, act, rng)
            total_steps += 1
            if state.done:
                term_r = compute_combat_reward(sp, state.hp_start, state.player_hp, state.player_max_hp, state.potions_used, not state.won, state.has_burning_blood, 0)
                r_a[t] = term_r - prev_phi
                d_a[t] = 1.0
                wins.append(1.0 if state.won else 0.0)
                state, sp = reset_one()
                prev_phi = _s2_potential(state, sp)
            else:
                cp = _s2_potential(state, sp)
                r_a[t] = cp - prev_phi
                prev_phi = cp

        nv = 0.0 if d_a[-1] > 0.5 else net.act(state, sp, s2_action_mask(state, mask), deterministic=True)[2]
        adv = np.zeros(N, dtype=np.float32)
        gae = 0.0
        for t in range(N - 1, -1, -1):
            nt = 1.0 - d_a[t]
            nxt = nv if t == N - 1 else v_a[t + 1]
            delta = r_a[t] + 0.998 * nxt * nt - v_a[t]
            gae = delta + 0.998 * 0.95 * nt * gae
            adv[t] = gae
        ret = adv + v_a
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        hc_t, gv_t, m_t = torch.from_numpy(hc_a), torch.from_numpy(gv_a), torch.from_numpy(m_a)
        a_t, olp_t, adv_t, ret_t = torch.from_numpy(a_a), torch.from_numpy(lp_a), torch.from_numpy(adv), torch.from_numpy(ret)
        ec = ent_start + (upd / max(1, num_updates - 1)) * (ent_end - ent_start)
        idxs = np.arange(N)
        for _ in range(4):
            rng.shuffle(idxs)
            for st in range(0, N, 256):
                mb = idxs[st : st + 256]
                logits, vals = net(hc_t[mb], gv_t[mb], m_t[mb])
                lpa = torch.log_softmax(logits, dim=-1)
                pa = torch.softmax(logits, dim=-1)
                nlp = lpa.gather(1, a_t[mb].unsqueeze(1)).squeeze(1)
                ent = -(pa * lpa.clamp_min(-20.0)).sum(dim=-1).mean()
                ratio = torch.exp(nlp - olp_t[mb])
                pg = -torch.min(ratio * adv_t[mb], torch.clamp(ratio, 0.8, 1.2) * adv_t[mb]).mean()
                vf = 0.5 * ((vals - ret_t[mb]) ** 2).mean()
                loss = pg + 0.5 * vf - ec * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()

    return (float(np.mean(wins[-200:])) if wins else 0.0), total_steps


_EVAL_SP = ShadowPrice(0.05, 0.18, 5.0)
_BOSS_SP = ShadowPrice(0.015, 0.06, 8.5)


def s2_macro_feats(s: S2RunState, legal: np.ndarray, surr: S2Surrogate) -> np.ndarray:
    xs = []
    previews = []
    encs = (S2_ENC_WURM, S2_ENC_NIBBIT, S2_ENC_NIBBIT_PAIR, S2_ENC_BYGONE_EFFIGY, S2_ENC_VANTOM)
    sps = (_EVAL_SP, _EVAL_SP, _EVAL_SP, _EVAL_SP, _BOSS_SP)
    cc = 60 if s.ascension >= 9 else 50
    rc = 90 if s.ascension >= 9 else 75
    for a in legal:
        act = int(a)
        deck, hp, gold, pots = s.deck.copy(), s.hp, s.gold, s.potions.copy()
        is_e = is_sk = rb = 0.0
        if s.phase == S2_PHASE_REWARD:
            if 0 <= act < len(s.reward_cards): deck.append(s.reward_cards[act])
            else: is_sk = 1.0
        elif s.phase == S2_PHASE_MAP:
            if act == 0: is_e, gold, rb = 1.0, gold + 35, 1.0
        elif s.phase == S2_PHASE_CAMP:
            if act == 0: hp = min(s.max_hp, hp + int(s.max_hp * 0.30))
            else:
                code = s2_encode(act - 1, False)
                if code in deck: deck[deck.index(code)] = s2_upgrade(code)
        elif s.phase == S2_PHASE_SHOP:
            if 0 <= act <= 2: gold -= cc; deck.append(s.shop_cards[act])
            elif act == 3:
                gold -= cc
                for i in range(2):
                    if pots[i] == POTION_NONE: pots[i] = s.shop_potion; break
            elif act == 4: is_sk = 1.0
            else:
                gold -= rc
                if (act - 5) in deck: deck.remove(act - 5)
        previews.append((deck, hp, gold, pots, is_e, is_sk, rb))
        for enc, sp in zip(encs, sps):
            xs.append(s2_surr_vec(deck, s.relic_mask, hp, s.max_hp, pots, enc, sp))
    wp, mh, p90, mp = surr.predict(np.stack(xs, axis=0))
    feats = np.zeros((len(legal), S2_MACRO_FEAT_DIM), dtype=np.float32)
    rem_c = (1 if s.floor < 6 else 0) + (1 if s.floor < 9 else 0)
    for i, (deck, hp, gold, pots, is_e, is_sk, rb) in enumerate(previews):
        b = i * 5
        feats[i] = [
            float(wp[b:b+3].mean()), float(mh[b:b+3].mean()) / 80.0, float(p90[b:b+3].mean()) / 80.0, float(mp[b:b+3].mean()) / 2.0,
            float(wp[b+3]), float(mh[b+3]) / 80.0, float(p90[b+3]) / 80.0, float(mp[b+3]) / 2.0,
            float(wp[b+4]), float(mh[b+4]) / 80.0, float(p90[b+4]) / 80.0, float(mp[b+4]) / 2.0,
            hp / 80.0, hp / max(1.0, float(s.max_hp)), gold / 100.0, len(deck) / 20.0,
            sum(1 for p in pots if p != POTION_NONE) / 2.0, rem_c / 2.0, s.floor / 10.0, is_e, is_sk, rb,
        ]
    return feats


def _choose_s2_sp(s: S2RunState) -> ShadowPrice:
    nt = s.node_type(s.floor)
    if nt == 4:  # Vantom Boss
        return ShadowPrice(0.015, 0.05, 9.0)
    if nt == 1:  # Bygone Effigy Elite
        return ShadowPrice(0.08, 0.14, 6.5)
    return ShadowPrice(0.10, 0.30, 5.0) if s.hp < 55 else ShadowPrice(0.06, 0.35, 4.5)


class S2FlatNet(nn.Module):
    def __init__(self, hidden: int = 128) -> None:
        super().__init__()
        self.cnet = S2CombatNet(hidden)
        self.menc = nn.Sequential(
            nn.Linear(S2_FLAT_MACRO_DIM, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
        )
        self.mact = nn.Linear(hidden, NUM_COMBAT_ACTIONS)
        self.mval = nn.Linear(hidden, 1)

    def forward(self, is_c, hc, gv, mv, mask):
        cl, cv = self.cnet(hc, gv, mask)
        mh = self.menc(mv)
        ml = self.mact(mh).masked_fill(~mask, -1e9)
        mval = self.mval(mh).squeeze(-1)
        return torch.where(is_c.unsqueeze(-1), cl, ml), torch.where(is_c, cv, mval)


def _s2_flat_obs(s: S2RunState):
    if s.phase == S2_PHASE_COMBAT and s.combat is not None:
        hc, gv = s2_extract_combat_obs(s.combat, _EVAL_SP)
        return True, hc, gv, np.zeros(S2_FLAT_MACRO_DIM, dtype=np.float32)
    v = np.zeros(S2_FLAT_MACRO_DIM, dtype=np.float32)
    v[s.phase] = 1.0
    v[6:13] = [s.floor / 10.0, s.hp / 80.0, s.hp / max(1.0, float(s.max_hp)), s.gold / 100.0,
               ((1 if s.floor < 6 else 0) + (1 if s.floor < 9 else 0)) / 2.0, float(s.branch1), float(s.branch2)]
    idx = 13
    v[idx] = 1.0 if (s.relic_mask & 1) else 0.0
    v[idx + 1] = 1.0 if (s.relic_mask & 2) else 0.0
    v[idx + 2] = 1.0 if (s.relic_mask & 4) else 0.0
    idx += 3
    for p in range(2):
        pot = s.potions[p]
        v[idx + (0 if pot == POTION_NONE else 1 + pot)] = 1.0
        idx += 4
    for c in s.deck: v[idx + c] += 0.2
    idx += S2_NUM_CARD_CODES
    for i, c in enumerate(s.reward_cards): v[idx + c] = (i + 1) / 3.0
    idx += S2_NUM_CARD_CODES
    for i, c in enumerate(s.shop_cards):
        if c >= 0: v[idx + c] = (i + 1) / 3.0
    idx += S2_NUM_CARD_CODES
    v[idx + (0 if s.shop_potion == POTION_NONE else 1 + s.shop_potion)] = 1.0
    v[idx + 4] = 1.0 if s.shop_removed else 0.0
    return False, np.full(MAX_HAND_SIZE, S2_HAND_PAD_ID, dtype=np.int64), np.zeros(S2_GLOBAL_DIM, dtype=np.float32), v


def train_s2_flat_ppo(net: S2FlatNet, rng: np.random.Generator, num_updates: int, steps_per_upd: int, ascension: int, shaping: float) -> int:
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    env = S2RunEnv(rng, ascension=ascension)
    mask = np.zeros(NUM_COMBAT_ACTIONS, dtype=np.bool_)
    s = env.reset()
    c_steps = 0
    for upd in range(num_updates):
        N = steps_per_upd
        ic_a = np.zeros(N, dtype=np.bool_)
        hc_a = np.zeros((N, MAX_HAND_SIZE), dtype=np.int64)
        gv_a = np.zeros((N, S2_GLOBAL_DIM), dtype=np.float32)
        mv_a = np.zeros((N, S2_FLAT_MACRO_DIM), dtype=np.float32)
        m_a = np.zeros((N, NUM_COMBAT_ACTIONS), dtype=np.bool_)
        a_a = np.zeros(N, dtype=np.int64)
        lp_a = np.zeros(N, dtype=np.float32)
        v_a = np.zeros(N, dtype=np.float32)
        r_a = np.zeros(N, dtype=np.float32)
        d_a = np.zeros(N, dtype=np.float32)
        for t in range(N):
            env.action_mask(mask)
            ic, hc, gv, mv = _s2_flat_obs(s)
            with torch.no_grad():
                logits, val = net(torch.tensor([ic]), torch.from_numpy(hc).unsqueeze(0), torch.from_numpy(gv).unsqueeze(0), torch.from_numpy(mv).unsqueeze(0), torch.from_numpy(mask).unsqueeze(0))
                probs = torch.softmax(logits, dim=-1)[0].numpy().astype(np.float64)
                probs = np.where(mask, probs, 0.0)
                probs /= max(probs.sum(), 1e-12)
                act = int(rng.choice(NUM_COMBAT_ACTIONS, p=probs))
                lp = float(np.log(max(probs[act], 1e-12)))
                val_f = float(val.item())
            ic_a[t], hc_a[t], gv_a[t], mv_a[t], m_a[t], a_a[t], lp_a[t], v_a[t] = ic, hc, gv, mv, mask, act, lp, val_f
            if ic: c_steps += 1
            s, rew, done, info = env.step(act)
            if shaping > 0 and info.get("combat_finished") and info.get("combat_won"):
                rew += max(0.0, 0.20 - shaping * float(info["effective_hp_loss"]))
            r_a[t], d_a[t] = rew, (1.0 if done else 0.0)
            if done:
                s = env.reset()
        adv = np.zeros(N, dtype=np.float32)
        gae = 0.0
        for t in range(N - 1, -1, -1):
            nt = 1.0 - d_a[t]
            nxt = 0.0 if t == N - 1 else v_a[t + 1]
            delta = r_a[t] + 0.995 * nxt * nt - v_a[t]
            gae = delta + 0.995 * 0.95 * nt * gae
            adv[t] = gae
        ret = adv + v_a
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        ic_t, hc_t, gv_t, mv_t, m_t = torch.from_numpy(ic_a), torch.from_numpy(hc_a), torch.from_numpy(gv_a), torch.from_numpy(mv_a), torch.from_numpy(m_a)
        a_t, olp_t, adv_t, ret_t = torch.from_numpy(a_a), torch.from_numpy(lp_a), torch.from_numpy(adv), torch.from_numpy(ret)
        idxs = np.arange(N)
        for _ in range(4):
            rng.shuffle(idxs)
            for st in range(0, N, 256):
                mb = idxs[st : st + 256]
                logits, vals = net(ic_t[mb], hc_t[mb], gv_t[mb], mv_t[mb], m_t[mb])
                lpa = torch.log_softmax(logits, dim=-1)
                pa = torch.softmax(logits, dim=-1)
                nlp = lpa.gather(1, a_t[mb].unsqueeze(1)).squeeze(1)
                ent = -(pa * lpa.clamp_min(-20.0)).sum(dim=-1).mean()
                ratio = torch.exp(nlp - olp_t[mb])
                pg = -torch.min(ratio * adv_t[mb], torch.clamp(ratio, 0.8, 1.2) * adv_t[mb]).mean()
                loss = pg + 0.5 * 0.5 * ((vals - ret_t[mb]) ** 2).mean() - 0.012 * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
    return c_steps


def eval_sts2(name: str, act_fn, num_runs: int, ascension: int, base_seed: int = 30_000):
    wins = 0
    floors = []
    vantom_turns = 0
    slippery_wastes = 0
    molten_opps = 0
    molten_errs = 0
    drafted = Counter()
    mask = np.zeros(NUM_COMBAT_ACTIONS, dtype=np.bool_)

    for r in range(num_runs):
        rng = np.random.default_rng(base_seed + r)
        env = S2RunEnv(rng, ascension=ascension)
        s = env.reset()
        steps = 0
        while not s.done and steps < 1200:
            env.action_mask(mask)
            act = act_fn(s, mask, rng)
            if s.phase == S2_PHASE_COMBAT and s.combat is not None:
                c = s.combat
                if c.encounter_id == S2_ENC_VANTOM:
                    if act == END_TURN_ACTION:
                        vantom_turns += 1
                    elif act < 30:
                        cid = s2_cid(c.hand[act // 3])
                        if cid in (S2_HEAVY_BLADE, S2_MOLTEN_FIST) and c.enemies[0].slippery > 0:
                            slippery_wastes += 1
                    elif 30 <= act < 36:
                        if c.potions[(act - 30) // 3] == POTION_FIRE and c.enemies[0].slippery > 0:
                            slippery_wastes += 1
                if act < 30:
                    hi, ti = act // 3, act % 3
                    cid = s2_cid(c.hand[hi])
                    if cid == S2_MOLTEN_FIST:
                        molten_opps += 1
                        has_vuln_setup = any(
                            s2_cid(cd) in (S2_BASH, S2_TREMBLE) and c.energy >= S2_CARD_TABLE[cd].cost
                            for cd in c.hand
                        )
                        if c.enemies[ti].vulnerable == 0 and has_vuln_setup:
                            molten_errs += 1
            s, _, _, _ = env.step(act)
            steps += 1
        floors.append(s.floor)
        if s.won:
            wins += 1
        for code in s.deck:
            cid = s2_cid(code)
            if cid >= 3 and cid != 17:
                drafted[S2_CARD_TABLE[cid * 2].name] += 1

    return {
        "name": name,
        "win_pct": 100.0 * wins / num_runs,
        "avg_floor": float(np.mean(floors)),
        "slippery_waste_per_100": 100.0 * slippery_wastes / max(1, vantom_turns),
        "molten_err_pct": 100.0 * molten_errs / max(1, molten_opps),
        "top_cards": drafted.most_common(5),
    }


def trace_sts2_run(cnet: S2CombatNet, surr: S2Surrogate, macro: S2MacroNet, seed: int, ascension: int) -> tuple[str, bool]:
    rng = np.random.default_rng(seed)
    env = S2RunEnv(rng, ascension=ascension)
    s = env.reset()
    mask = np.zeros(NUM_COMBAT_ACTIONS, dtype=np.bool_)
    lines = [f"=== REAL STS2 OVERGROWTH (Act 1a Ironclad) RUN TRACE (seed={seed}, A{ascension}) ==="]
    last_f = -1
    last_t = (-1, -1)
    while not s.done:
        env.action_mask(mask)
        if s.phase == S2_PHASE_COMBAT and s.combat is not None:
            c = s.combat
            sp = _choose_s2_sp(s)
            if s.floor != last_f:
                last_f = s.floor
                wp, mh, p90, mp = surr.predict(s2_surr_vec(s.deck, s.relic_mask, s.hp, s.max_hp, s.potions, c.encounter_id, sp)[None, :])
                lines.append(
                    f"\n[Floor {s.floor} COMBAT: {S2_ENCOUNTER_NAMES[c.encounter_id]}] "
                    f"HP={s.hp}/{s.max_hp} Gold={s.gold} Pots={[POTION_NAMES[p] if p>=0 else '-' for p in s.potions]} Deck({len(s.deck)})"
                )
                lines.append(f"  ShadowPrice(w_hp={sp.w_hp:.3f}, w_pot={sp.w_pot:.2f}, w_risk={sp.w_risk:.1f}) | M_eval: win={wp[0]:.1%}, mean_hp={mh[0]:.1f}")
            if (s.floor, c.turn) != last_t:
                last_t = (s.floor, c.turn)
                ed = ", ".join(
                    f"{S2_ENCOUNTER_NAMES[c.encounter_id] if len(c.enemies)==1 else f'Nibbit{i}'}({e.hp}/{e.max_hp}hp, blk={e.block}, str={e.strength}, vuln={e.vulnerable}"
                    + (f", SLIP={e.slippery}" if e.slippery > 0 else "")
                    + (f", SLOW={e.slow_stacks}" if e.has_slow else "")
                    + f", int={e.intent_damage}x{e.intent_hits})"
                    for i, e in enumerate(c.enemies) if e.alive
                )
                lines.append(f"  T{c.turn} (E={c.energy}, HP={c.player_hp}, Str={c.strength}) Hand={[S2_CARD_TABLE[x].name for x in c.hand]} | {ed}")
            act, _, _ = cnet.act(c, sp, mask, deterministic=True, rng=rng)
            if act == END_TURN_ACTION: astr = "End Turn"
            elif act < 30: astr = f"Play {S2_CARD_TABLE[c.hand[act//3]].name}" + (f" -> {act%3}" if S2_CARD_TABLE[c.hand[act//3]].targeted else "")
            else: astr = f"Use {POTION_NAMES[c.potions[(act-30)//3]]}"
            lines.append(f"    [pi_combat] {astr}")
            s, _, _, info = env.step(act)
            if info.get("combat_finished"):
                lines.append(f"  => {'WIN' if info['combat_won'] else 'LOSS'} | HP->{s.hp} (eff_loss={info['effective_hp_loss']})")
        else:
            legal = np.flatnonzero(mask)
            feats = s2_macro_feats(s, legal, surr)
            sc = macro.score(torch.from_numpy(feats)).detach().numpy()
            bi = int(np.argmax(sc))
            act = int(legal[bi])
            if s.phase == S2_PHASE_REWARD:
                opts = [S2_CARD_TABLE[c].name for c in s.reward_cards] + ["Skip"]
                lines.append(f"[Floor {s.floor} REWARD] " + ", ".join(f"{opts[i]}(VantomWin={feats[i,8]:.1%})" for i in range(len(legal))) + f" => {opts[bi]}")
            elif s.phase == S2_PHASE_MAP:
                lines.append(f"[Floor {s.floor} BRANCH] => {'Path A (Bygone Effigy Elite)' if act==0 else 'Path B (Shop)'}")
            elif s.phase == S2_PHASE_CAMP:
                lines.append(f"[Floor {s.floor} CAMPFIRE] HP={s.hp}/{s.max_hp} => {'Rest' if act==0 else f'Smith {S2_CARD_TABLE[(act-1)*2].name}+'}")
            elif s.phase == S2_PHASE_SHOP:
                lines.append(f"[Floor {s.floor} SHOP] Gold={s.gold} => action {act}")
            s, _, _, _ = env.step(act)
    lines.append(f"\n=== FINAL: {'VICTORY' if s.won else 'DEFEAT'} at Floor {s.floor}, HP={s.hp}/{s.max_hp}, Deck={[S2_CARD_TABLE[c].name for c in s.deck]} ===")
    return "\n".join(lines), s.won


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ascension", type=int, default=9)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    asc = args.ascension
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    print(f"=== REAL STS2 Act 1a (Overgrowth) Ironclad MiniTest (Ascension {asc}) ===")

    t0 = time.perf_counter()
    warmup_decks = [s2_gen_deck(rng) for _ in range(1000)]
    cnet = S2CombatNet()
    copt = torch.optim.Adam(cnet.parameters(), lr=1e-3)
    w0, steps_dual = train_s2_combat_ppo(cnet, copt, rng, num_updates=48, steps_per_upd=2048, ascension=asc, deck_pool=warmup_decks)
    print(f"[Phase 0] Combat single-fight win_rate={w0:.3f} (steps={steps_dual:,})")

    surr = S2Surrogate()
    macro = S2MacroNet()
    macro_decks: list[list[int]] = []

    for it in range(2):
        # Phase 1: Surrogate distillation on STS2 Overgrowth encounters
        pool = (macro_decks + warmup_decks[:250]) if macro_decks else warmup_decks
        xs, yw, ym, yp90, ypot = [], [], [], [], []
        mask = np.zeros(NUM_COMBAT_ACTIONS, dtype=np.bool_)
        enc_p = (0.14, 0.14, 0.14, 0.23, 0.35)
        for _ in range(220):
            deck = pool[int(rng.integers(0, len(pool)))].copy()
            enc = int(rng.choice(S2_NUM_ENCOUNTERS, p=enc_p))
            hp = int(rng.integers(32, S2_IRONCLAD_MAX_HP + 1))
            pots = [int(rng.integers(0, NUM_POTION_TYPES)) if float(rng.random()) < 0.38 else POTION_NONE for _ in range(2)]
            rm = 1 << RELIC_BURNING_BLOOD
            if float(rng.random()) < 0.3: rm |= 1 << RELIC_VAJRA
            if float(rng.random()) < 0.3: rm |= 1 << RELIC_LANTERN
            sp = s2_sample_sp(rng)
            wins_mc, hps_mc, pots_mc = 0, [], []
            for _ in range(6):
                st = create_s2_combat(enc, deck, hp, S2_IRONCLAD_MAX_HP, pots, rm, rng, asc)
                while not st.done:
                    s2_action_mask(st, mask)
                    a, _, _ = cnet.act(st, sp, mask, deterministic=True, rng=rng)
                    step_s2_combat(st, a, rng)
                    steps_dual += 1
                if st.won: wins_mc += 1
                hps_mc.append(float(st.effective_hp_loss()))
                pots_mc.append(float(st.potions_used))
            xs.append(s2_surr_vec(deck, rm, hp, S2_IRONCLAD_MAX_HP, pots, enc, sp))
            yw.append(wins_mc / 6.0)
            ym.append(float(np.mean(hps_mc)))
            yp90.append(float(np.percentile(hps_mc, 90)))
            ypot.append(float(np.mean(pots_mc)))
        X_t = torch.from_numpy(np.stack(xs))
        yw_t, ym_t, yp_t, ypo_t = torch.tensor(yw, dtype=torch.float32), torch.tensor(ym, dtype=torch.float32), torch.tensor(yp90, dtype=torch.float32), torch.tensor(ypot, dtype=torch.float32)
        sopt = torch.optim.Adam(surr.parameters(), lr=2e-3, weight_decay=1e-4)
        for _ in range(30):
            wl, pm, pp, ppo = surr(X_t)
            loss = F.binary_cross_entropy_with_logits(wl, yw_t) + F.mse_loss(pm/30.0, ym_t/30.0) + F.mse_loss(pp/30.0, yp_t/30.0) + 0.5*F.mse_loss(ppo, ypo_t)
            sopt.zero_grad(); loss.backward(); sopt.step()
        wp_p, pm_p, _, _ = surr.predict(np.stack(xs))

        # Phase 2: Quick Macro REINFORCE on real decks + Phase 3 collect real macro decks & retrain combat
        mopt = torch.optim.Adam(macro.parameters(), lr=3e-3)
        b_lp, b_r = [], []
        for ep in range(240):
            env = S2RunEnv(rng, ascension=asc)
            st = env.reset()
            elps = []
            for _ in range(60):
                if st.done: break
                if st.phase == S2_PHASE_COMBAT and st.combat is not None:
                    sp = _choose_s2_sp(st)
                    wp, mh, p90, mp = surr.predict(s2_surr_vec(st.deck, st.relic_mask, st.hp, st.max_hp, st.potions, st.combat.encounter_id, sp)[None, :])
                    if float(rng.random()) >= wp[0]:
                        st.hp, st.done, st.won = 0, True, False
                        break
                    st.hp = max(1, min(st.max_hp, int(round(min(st.max_hp, st.hp + 6) - mh[0]))))
                    nt = st.node_type(st.floor)
                    if nt == 4:
                        st.done, st.won = True, True
                        break
                    st.gold += 35 if nt == 1 else 15
                    idxs = rng.choice(len(S2_REWARD_CARD_IDS), size=3, replace=False)
                    st.reward_cards = [s2_encode(S2_REWARD_CARD_IDS[int(i)], False) for i in idxs]
                    st.combat = None; st.phase = S2_PHASE_REWARD
                    continue
                legal = np.flatnonzero(env.action_mask())
                if len(legal) == 1:
                    env.step(int(legal[0])); continue
                feats = s2_macro_feats(st, legal, surr)
                lg = macro.score(torch.from_numpy(feats))
                lp_all = torch.log_softmax(lg, dim=-1)
                pr = torch.softmax(lg, dim=-1).detach().numpy().astype(np.float64)
                pr /= pr.sum()
                pi = int(rng.choice(len(legal), p=pr))
                elps.append(lp_all[pi])
                env.step(int(legal[pi]))
            ret = (1.0 + 0.2 * st.hp / 80.0) if st.won else (-1.0 + 0.08 * (st.floor - 1))
            if elps:
                b_lp.append(torch.stack(elps).sum()); b_r.append(ret)
            if len(b_lp) >= 20:
                rt = torch.tensor(b_r, dtype=torch.float32)
                adv = (rt - rt.mean()) / (rt.std() + 1e-6)
                loss = -(torch.stack(b_lp) * adv).mean()
                mopt.zero_grad(); loss.backward(); mopt.step()
                b_lp.clear(); b_r.clear()

        # Collect 25 real macro decks + retrain combat
        for _ in range(25):
            env = S2RunEnv(rng, ascension=asc)
            st = env.reset()
            while not st.done:
                env.action_mask(mask)
                if st.phase == S2_PHASE_COMBAT and st.combat is not None:
                    a, _, _ = cnet.act(st.combat, _choose_s2_sp(st), mask, deterministic=True, rng=rng)
                    steps_dual += 1
                else:
                    legal = np.flatnonzero(mask)
                    sc = macro.score(torch.from_numpy(s2_macro_feats(st, legal, surr))).detach().numpy()
                    a = int(legal[int(np.argmax(sc))])
                env.step(a)
            macro_decks.append(st.deck.copy())
        w_re, st_re = train_s2_combat_ppo(cnet, copt, rng, num_updates=16, steps_per_upd=2048, ascension=asc, deck_pool=warmup_decks, macro_decks=macro_decks, ent_start=0.007, ent_end=0.002)
        steps_dual += st_re
        print(f"[EM Iter {it+1}/2] Surr win_mae={np.mean(np.abs(wp_p-yw)):.3f} hp_mae={np.mean(np.abs(pm_p-ym)):.2f} | Combat retrain win={w_re:.3f}")
    t_dual = time.perf_counter() - t0

    # Train matched-step Baselines on real STS2 Overgrowth!
    b_upds = max(10, int(round(steps_dual / 2048)))
    print(f"\n[Baselines] Training Flat Sparse & Flat Shaped PPO for {b_upds} updates (~matched {steps_dual:,} steps)...")
    t_b0 = time.perf_counter()
    flat_sparse = S2FlatNet()
    sp_steps = train_s2_flat_ppo(flat_sparse, np.random.default_rng(args.seed + 10), b_upds, 2048, asc, shaping=0.0)
    t_sp = time.perf_counter() - t_b0

    t_b1 = time.perf_counter()
    flat_shaped = S2FlatNet()
    sh_steps = train_s2_flat_ppo(flat_shaped, np.random.default_rng(args.seed + 20), b_upds, 2048, asc, shaping=0.015)
    t_sh = time.perf_counter() - t_b1

    # Evaluate all 3 models over 150 fixed-seed real STS2 Overgrowth runs!
    def flat_act(net):
        def _fn(s, mask, rng):
            ic, hc, gv, mv = _s2_flat_obs(s)
            with torch.no_grad():
                lg, _ = net(torch.tensor([ic]), torch.from_numpy(hc).unsqueeze(0), torch.from_numpy(gv).unsqueeze(0), torch.from_numpy(mv).unsqueeze(0), torch.from_numpy(mask).unsqueeze(0))
                return int(torch.argmax(lg, dim=-1).item())
        return _fn

    def dual_act(s, mask, rng):
        if s.phase == S2_PHASE_COMBAT and s.combat is not None:
            return cnet.act(s.combat, _choose_s2_sp(s), mask, deterministic=True, rng=rng)[0]
        legal = np.flatnonzero(mask)
        sc = macro.score(torch.from_numpy(s2_macro_feats(s, legal, surr))).detach().numpy()
        return int(legal[int(np.argmax(sc))])

    res = [
        (eval_sts2("STS2 Baseline (Sparse)", flat_act(flat_sparse), 150, asc), sp_steps, t_sp),
        (eval_sts2("STS2 Baseline-Shaped", flat_act(flat_shaped), 150, asc), sh_steps, t_sh),
        (eval_sts2("STS2 Dual-AI (Ours)", dual_act, 150, asc), steps_dual, t_dual),
    ]

    print("\n" + "=" * 112)
    print(f"REAL STS2 ACT 1a (OVERGROWTH — IRONCLAD, A{asc}) DIAGNOSTIC BENCHMARK (150 fixed-seed runs)")
    print("=" * 112)
    print(f"{'Model':<24} | {'Win%':>6} | {'AvgFlr':>6} | {'SlipWaste/100':>13} | {'MoltenErr%':>10} | {'Steps':>8} | {'Time(s)':>7}")
    print("-" * 112)
    for r, stp, dt in res:
        print(f"{r['name']:<24} | {r['win_pct']:6.1f} | {r['avg_floor']:6.2f} | {r['slippery_waste_per_100']:13.2f} | {r['molten_err_pct']:10.2f} | {stp:8d} | {dt:7.1f}")
    print("=" * 112)
    for r, _, _ in res:
        print(f"Top Drafted Cards ({r['name']}): {r['top_cards']}")

    # Save a winning STS2 Vantom trace
    for sid in range(30_000, 30_060):
        log, won = trace_sts2_run(cnet, surr, macro, seed=sid, ascension=asc)
        if won and "Bygone Effigy" in log:
            with open("/Users/a1-6/Desktop/toy-spire/.trace_sts2.txt", "w") as f:
                f.write(log)
            print(f"\nSaved STS2 Overgrowth victory trace (seed={sid}, incl. Bygone Effigy + Vantom) to .trace_sts2.txt")
            return
    for sid in range(30_000, 30_100):
        log, won = trace_sts2_run(cnet, surr, macro, seed=sid, ascension=asc)
        if won:
            with open("/Users/a1-6/Desktop/toy-spire/.trace_sts2.txt", "w") as f:
                f.write(log)
            print(f"\nSaved STS2 Overgrowth victory trace (seed={sid}) to .trace_sts2.txt")
            return


if __name__ == "__main__":
    main()
