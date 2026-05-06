#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

Neural network model for Gorge Chase PPO.
峡谷追猎 PPO 神经网络模型。
"""
import torch
import torch.nn as nn
from agent_ppo.conf.conf import Config


def make_fc_layer(in_features, out_features):
    """Linear layer with orthogonal weight initialisation.
    正交初始化的全连接层。
    """
    fc = nn.Linear(in_features, out_features)
    nn.init.orthogonal_(fc.weight.data)
    nn.init.zeros_(fc.bias.data)
    return fc


class Model(nn.Module):
    """CNN + MLP Actor-Critic for the Canyon Chase environment."""

    def __init__(self, device=None):
        super().__init__()
        self.model_name = "canyon_chase_ppo_cnn"
        self.device = device

        # ── Scalar branch: 109 → 128 ──────────────────────────────────
        self.scalar_encoder = nn.Sequential(
            make_fc_layer(Config.SCALAR_DIM, Config.SCALAR_HIDDEN),
            nn.ReLU(),
            make_fc_layer(Config.SCALAR_HIDDEN, Config.SCALAR_HIDDEN),
            nn.ReLU(),
        )

        # ── CNN branch: (5,21,21) → 64 ───────────────────────────────
        # Conv output sizes (21 input):
        #   Conv(s=1,p=1) → 21×21  (ch 5→16)
        #   Conv(s=2,p=1) → 11×11  (ch 16→32)
        #   Conv(s=2,p=1) →  6×6   (ch 32→32)
        #   AdaptiveAvgPool(2) → 2×2  → flatten → 128
        self.cnn = nn.Sequential(
            nn.Conv2d(Config.MAP_CHANNELS, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(2),
            nn.Flatten(),
        )
        self.cnn_fc = nn.Sequential(
            make_fc_layer(32 * 2 * 2, Config.CNN_OUT_DIM),
            nn.ReLU(),
        )

        # ── Trunk: concat(128+64=192) → 256 → 128 ────────────────────
        trunk_in = Config.SCALAR_HIDDEN + Config.CNN_OUT_DIM  # 192
        self.trunk = nn.Sequential(
            make_fc_layer(trunk_in, Config.TRUNK_HIDDEN),
            nn.ReLU(),
            make_fc_layer(Config.TRUNK_HIDDEN, Config.TRUNK_OUT),
            nn.ReLU(),
        )

        # ── Heads ─────────────────────────────────────────────────────
        self.actor_head = make_fc_layer(Config.TRUNK_OUT, Config.ACTION_NUM)
        self.critic_head = make_fc_layer(Config.TRUNK_OUT, Config.VALUE_NUM)

        # Kaiming init for conv layers
        for m in self.cnn.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    # ------------------------------------------------------------------
    def forward(self, obs, inference=False):
        """Forward pass.

        Args:
            obs: (batch, DIM_OF_OBSERVATION) float tensor
                 first SCALAR_DIM dims = scalar features
                 remaining MAP_DIM dims = flattened 5×21×21 map
        Returns:
            logits: (batch, ACTION_NUM)
            value:  (batch, VALUE_NUM)
        """
        # Split input
        scalar_feat = obs[:, : Config.SCALAR_DIM]                       # (B, 109)
        map_feat = obs[:, Config.SCALAR_DIM:]                           # (B, 2205)
        map_feat = map_feat.view(
            -1, Config.MAP_CHANNELS, Config.MAP_SIZE, Config.MAP_SIZE   # (B,5,21,21)
        )

        # Encode
        scalar_emb = self.scalar_encoder(scalar_feat)                   # (B, 128)
        map_emb = self.cnn_fc(self.cnn(map_feat))                       # (B,  64)

        # Combine → trunk → heads
        combined = torch.cat([scalar_emb, map_emb], dim=1)              # (B, 192)
        trunk_out = self.trunk(combined)                                 # (B, 128)

        logits = self.actor_head(trunk_out)                             # (B,  16)
        value = self.critic_head(trunk_out)                             # (B,   1)

        return logits, value

    def set_train_mode(self):
        self.train()

    def set_eval_mode(self):
        self.eval()
