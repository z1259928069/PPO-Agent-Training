#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

Configuration for Gorge Chase PPO.
峡谷追猎 PPO 配置。
"""

class Config:
    # ───── Feature dimensions / 特征维度 ─────
    HERO_DIM = 8
    TREASURE_DIM = 60  # 10 treasures × 6
    MONSTER_DIM = 20  # 2 monsters × 10
    SKILL_BUFF_DIM = 6
    PROGRESS_DIM = 15
    SCALAR_DIM = HERO_DIM + TREASURE_DIM + MONSTER_DIM + SKILL_BUFF_DIM + PROGRESS_DIM  # 109

    MAP_CHANNELS = 5
    MAP_SIZE = 21
    MAP_DIM = MAP_CHANNELS * MAP_SIZE * MAP_SIZE  # 2205

    DIM_OF_OBSERVATION = SCALAR_DIM + MAP_DIM  # 2314
    FEATURES = [DIM_OF_OBSERVATION]
    FEATURE_SPLIT_SHAPE = FEATURES
    FEATURE_LEN = sum(FEATURE_SPLIT_SHAPE)

    # ───── Action space / 动作空间 ─────
    ACTION_NUM = 16  # 8 move + 8 flash

    # ───── Value head / 价值头 ─────
    VALUE_NUM = 1

    # ───── PPO hyperparameters / PPO 超参数 ─────
    GAMMA = 0.995
    LAMDA = 0.95
    INIT_LEARNING_RATE_START = 0.0003
    BETA_START = 0.008
    CLIP_PARAM = 0.2
    VF_COEF = 0.5
    GRAD_CLIP_RANGE = 0.5

    # ───── Map constants / 地图常量 ─────
    FULL_MAP_SIZE = 128
    VIEW_RANGE = 10
    MAX_TREASURES = 10
    MAX_MONSTERS = 2
    MAP_DIAG = 181.0  # sqrt(128^2 + 128^2)

    # ───── Reward weights / 奖励权重 ─────
    TREASURE_COLLECT_REWARD = 3.0
    TREASURE_PROXIMITY_COEF = 0.15
    BUFF_COLLECT_REWARD = 0.5
    SURVIVE_REWARD = 0.005
    MONSTER_DIST_COEF = 0.05
    WALL_PENALTY = -0.05
    DEATH_PENALTY = -2.0
    REPEAT_PENALTY_COEF = -0.01

    # ───── Network dimensions / 网络维度 ─────
    SCALAR_HIDDEN = 128
    CNN_OUT_DIM = 64
    TRUNK_HIDDEN = 256
    TRUNK_OUT = 128
