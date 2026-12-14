"""Shadow-Price-Conditioned Combat Actor-Critic network (slot-equivariant card head)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from env import MAX_ENEMIES, MAX_HAND_SIZE, NUM_CARD_CODES, NUM_COMBAT_ACTIONS, CombatState, ShadowPrice
from .features import COMBAT_GLOBAL_DIM, HAND_PAD_ID, extract_combat_features


class CombatPolicyNet(nn.Module):
    """Lightweight, transparent Actor-Critic for 37-action Combat with shared Card Embeddings."""

    def __init__(
        self,
        global_dim: int = COMBAT_GLOBAL_DIM,
        card_emb_dim: int = 24,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.card_emb = nn.Embedding(NUM_CARD_CODES + 1, card_emb_dim, padding_idx=HAND_PAD_ID)
        self.global_enc = nn.Sequential(
            nn.Linear(global_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        # Slot-equivariant card action head: maps [global_h, card_emb_i, shadow_price_4] -> 3 target logits
        self.card_head = nn.Sequential(
            nn.Linear(hidden_dim + card_emb_dim + 4, 64),
            nn.SiLU(),
            nn.Linear(64, MAX_ENEMIES),
        )
        # Potion (6) + End Turn (1) = 7 logits (direct shadow_price skip connection)
        self.util_head = nn.Sequential(
            nn.Linear(hidden_dim + 4, 64),
            nn.SiLU(),
            nn.Linear(64, NUM_COMBAT_ACTIONS - MAX_HAND_SIZE * MAX_ENEMIES),
        )
        # Critic value head (direct shadow_price skip connection)
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim + card_emb_dim + 4, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        hand_codes: torch.Tensor,  # (B, 10) int64
        global_vec: torch.Tensor,  # (B, global_dim) float32
        action_mask: torch.Tensor, # (B, 37) bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sp_vec = global_vec[:, 13:17]                       # (B, 4) direct ShadowPrice features
        g = self.global_enc(global_vec)                     # (B, H)
        h_emb = self.card_emb(hand_codes)                   # (B, 10, E)

        # Expand global context & shadow price to each hand slot
        g_exp = g.unsqueeze(1).expand(-1, MAX_HAND_SIZE, -1)
        sp_exp = sp_vec.unsqueeze(1).expand(-1, MAX_HAND_SIZE, -1)
        card_in = torch.cat([g_exp, h_emb, sp_exp], dim=-1) # (B, 10, H+E+4)
        card_logits = self.card_head(card_in).reshape(-1, MAX_HAND_SIZE * MAX_ENEMIES)
        util_logits = self.util_head(torch.cat([g, sp_vec], dim=-1))  # (B, 7)
        logits = torch.cat([card_logits, util_logits], dim=-1)        # (B, 37)

        masked_logits = logits.masked_fill(~action_mask, -1e9)

        # Mean-pool active hand embeddings for value estimate
        non_pad = (hand_codes != HAND_PAD_ID).float().unsqueeze(-1)
        hand_pool = (h_emb * non_pad).sum(dim=1) / non_pad.sum(dim=1).clamp_min(1.0)
        value = self.value_head(torch.cat([g, hand_pool, sp_vec], dim=-1)).squeeze(-1)
        return masked_logits, value

    @torch.no_grad()
    def act(
        self,
        state: CombatState,
        shadow_price: ShadowPrice,
        action_mask: np.ndarray,
        deterministic: bool = False,
        rng: np.random.Generator | None = None,
    ) -> tuple[int, float, float]:
        hand_np, glob_np = extract_combat_features(state, shadow_price)
        hand_t = torch.from_numpy(hand_np).unsqueeze(0)
        glob_t = torch.from_numpy(glob_np).unsqueeze(0)
        mask_t = torch.from_numpy(action_mask).unsqueeze(0)

        logits, val = self.forward(hand_t, glob_t, mask_t)
        probs = torch.softmax(logits, dim=-1)
        if deterministic:
            action = int(torch.argmax(logits, dim=-1).item())
            log_prob = float(torch.log(probs[0, action].clamp_min(1e-12)).item())
        else:
            if rng is not None:
                p_np = probs[0].numpy().astype(np.float64)
                p_np = np.where(action_mask, p_np, 0.0)
                s = p_np.sum()
                if s <= 0.0:
                    legal = np.flatnonzero(action_mask)
                    action = int(legal[int(rng.integers(0, len(legal)))])
                    log_prob = -float(np.log(len(legal)))
                else:
                    p_np /= s
                    action = int(rng.choice(NUM_COMBAT_ACTIONS, p=p_np))
                    log_prob = float(np.log(max(p_np[action], 1e-12)))
            else:
                dist = Categorical(probs=probs)
                act_t = dist.sample()
                action = int(act_t.item())
                log_prob = float(dist.log_prob(act_t).item())
        return action, log_prob, float(val.item())

    @torch.no_grad()
    def action_probs(
        self,
        state: CombatState,
        shadow_price: ShadowPrice,
        action_mask: np.ndarray,
    ) -> np.ndarray:
        hand_np, glob_np = extract_combat_features(state, shadow_price)
        hand_t = torch.from_numpy(hand_np).unsqueeze(0)
        glob_t = torch.from_numpy(glob_np).unsqueeze(0)
        mask_t = torch.from_numpy(action_mask).unsqueeze(0)
        logits, _ = self.forward(hand_t, glob_t, mask_t)
        return torch.softmax(logits, dim=-1)[0].numpy()
