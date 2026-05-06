#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

Feature preprocessor and reward design for Gorge Chase PPO.
峡谷追猎 PPO 特征预处理与奖励设计。
"""
import math
import numpy as np
from agent_ppo.conf.conf import Config


# ---------------------------------------------------------------------------
#  Helper: safe attribute / dict accessor
# ---------------------------------------------------------------------------
def _get(obj, key, default=None):
    """Access attribute or dict key, return *default* on failure."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


class Preprocessor:
    def __init__(self):
        self.reset()

    # ------------------------------------------------------------------
    def reset(self):
        """Reset per-episode state. 每局开始时重置状态。"""
        self.step_no = 0
        self.last_hero_x = -1.0
        self.last_hero_z = -1.0
        self.last_treasure_score = 0.0
        self.last_treasures_collected = 0
        self.last_collected_buff = 0
        self.last_monster_dists = [Config.MAP_DIAG] * Config.MAX_MONSTERS
        self.last_nearest_treasure_dist = Config.MAP_DIAG
        self.visit_count = {}
        self.stuck_counter = 0
        self.buff_remaining = 0
        self.flash_cd_counter = 0
        # env-level params (refreshed on first step from env_info)
        self.max_step = 1000
        self.monster_interval = 300

    # ------------------------------------------------------------------
    def feature_process(self, env_obs, last_action):
        """Process env_obs → (feature[2314], legal_action[16], reward[1]).

        将 env_obs 转换为特征向量、合法动作掩码和即时奖励。
        """
        self.step_no += 1

        # ── 1. Parse top-level observation ────────────────────────────
        observation = _get(env_obs, "observation")
        if observation is None:
            return (
                np.zeros(Config.DIM_OF_OBSERVATION, dtype=np.float32),
                [1.0] * 8 + [0.0] * 8,
                [0.0],
            )

        frame_state = _get(observation, "frame_state")
        env_info = _get(observation, "env_info")
        raw_map = _get(observation, "map_info")
        raw_legal = _get(observation, "legal_act")

        # ── 2. Hero ───────────────────────────────────────────────────
        heroes_data = _get(frame_state, "heroes", [])
        if isinstance(heroes_data, (list, tuple)):
            hero = heroes_data[0] if len(heroes_data) > 0 else None
        else:
            hero = heroes_data  # single protobuf message

        hero_pos = _get(hero, "pos")
        hero_x = float(_get(hero_pos, "x", 64))
        hero_z = float(_get(hero_pos, "z", 64))

        # ── 3. Env info scalars ───────────────────────────────────────
        step_no = int(_get(env_info, "step_no", _get(observation, "step_no", self.step_no)))
        max_step = int(_get(env_info, "max_step", 1000))
        total_score = float(_get(env_info, "total_score", 0.0))
        step_score = float(_get(env_info, "step_score", 0.0))
        treasure_score = float(_get(env_info, "treasure_score", 0.0))
        treasures_collected = int(_get(env_info, "treasures_collected", 0))
        total_treasure = int(_get(env_info, "total_treasure", 10))
        flash_count = int(_get(env_info, "flash_count", 0))
        flash_cooldown_cfg = int(_get(env_info, "flash_cooldown", 100))
        collected_buff = int(_get(env_info, "collected_buff", 0))
        monster_interval = int(_get(env_info, "monster_interval", 300))

        if self.step_no == 1:
            self.max_step = max_step
            self.monster_interval = monster_interval

        # ── 4. Legal action mask (16 dims) ────────────────────────────
        legal_action = self._parse_legal_action(raw_legal)
        flash_ready = float(any(la > 0.5 for la in legal_action[8:]))

        # ── 5. Flash cooldown tracking ────────────────────────────────
        if last_action is not None and 8 <= int(last_action) <= 15:
            self.flash_cd_counter = flash_cooldown_cfg
        if self.flash_cd_counter > 0:
            self.flash_cd_counter -= 1
        flash_cd_ratio = min(self.flash_cd_counter / max(flash_cooldown_cfg, 1), 1.0)

        # ── 6. Speed buff tracking ────────────────────────────────────
        if collected_buff > self.last_collected_buff:
            self.buff_remaining = 50
        if self.buff_remaining > 0:
            self.buff_remaining -= 1
        has_speed_buff = float(self.buff_remaining > 0)

        # ── 7. Stuck detection ────────────────────────────────────────
        if self.last_hero_x >= 0:
            moved = abs(hero_x - self.last_hero_x) + abs(hero_z - self.last_hero_z)
            if moved < 0.5:
                self.stuck_counter += 1
            else:
                self.stuck_counter = 0
        stuck_flag = float(self.stuck_counter >= 2)

        # ── 8. Visit count (4×4 grid cells) ──────────────────────────
        cell = (int(hero_x) // 4, int(hero_z) // 4)
        self.visit_count[cell] = self.visit_count.get(cell, 0) + 1

        # ── 9. Parse monsters ─────────────────────────────────────────
        monsters_data = _get(frame_state, "monsters", []) or []
        monster_feats = []  # list of 10-dim feature lists
        monster_dists = []
        is_post_speedup = False

        for i in range(Config.MAX_MONSTERS):
            if i < len(monsters_data):
                m = monsters_data[i]
                m_pos = _get(m, "pos")
                mx = float(_get(m_pos, "x", -1))
                mz = float(_get(m_pos, "z", -1))
                m_speed = float(_get(m, "speed", 1))
                if m_speed >= 2:
                    is_post_speedup = True

                is_active = 1.0
                if i == 1 and step_no < self.monster_interval:
                    is_active = 0.0

                if is_active > 0.5 and mx >= 0 and mz >= 0:
                    dx = mx - hero_x
                    dz = mz - hero_z
                    dist = math.sqrt(dx * dx + dz * dz) + 1e-6
                    is_in_view = float(
                        abs(dx) <= Config.VIEW_RANGE and abs(dz) <= Config.VIEW_RANGE
                    )
                    angle = math.atan2(dz, dx)
                    last_d = self.last_monster_dists[i]
                    is_approaching = float(dist < last_d - 0.5) if last_d < Config.MAP_DIAG else 0.0

                    if dist < 5:
                        danger = 1.0
                    elif dist < 15:
                        danger = 0.5
                    elif dist < 30:
                        danger = 0.2
                    else:
                        danger = 0.0

                    monster_feats.append([
                        is_active, is_in_view,
                        dx / Config.FULL_MAP_SIZE, dz / Config.FULL_MAP_SIZE,
                        dist / Config.MAP_DIAG,
                        math.sin(angle), math.cos(angle),
                        m_speed / 2.0, is_approaching, danger,
                    ])
                    monster_dists.append(dist)
                else:
                    monster_feats.append([0.0] * 10)
                    monster_dists.append(Config.MAP_DIAG)
            else:
                monster_feats.append([0.0] * 10)
                monster_dists.append(Config.MAP_DIAG)

        min_monster_dist = min(monster_dists) if monster_dists else Config.MAP_DIAG

        # ── 10. Parse organs (treasures & buffs) ──────────────────────
        organs_data = _get(frame_state, "organs", []) or []
        treasures = []  # (dist, dx, dz, global_x, global_z)
        buffs = []

        for organ in organs_data:
            sub_type = int(_get(organ, "sub_type", 0))
            status = int(_get(organ, "status", 0))
            o_pos = _get(organ, "pos")
            ox = float(_get(o_pos, "x", -1))
            oz = float(_get(o_pos, "z", -1))

            if ox < 0 or oz < 0 or status != 1:
                continue

            dx = ox - hero_x
            dz = oz - hero_z
            dist = math.sqrt(dx * dx + dz * dz) + 1e-6

            if sub_type == 1:
                treasures.append((dist, dx, dz, ox, oz))
            elif sub_type == 2:
                buffs.append((dist, dx, dz, ox, oz))

        treasures.sort(key=lambda t: t[0])
        nearest_treasure_dist = treasures[0][0] if treasures else Config.MAP_DIAG

        # ==============================================================
        #  Build scalar feature vector  (109 dims)
        # ==============================================================
        scalar = np.zeros(Config.SCALAR_DIM, dtype=np.float32)
        idx = 0

        # ── A. Hero state (8) ─────────────────────────────────────────
        scalar[idx] = hero_x / Config.FULL_MAP_SIZE;                idx += 1
        scalar[idx] = hero_z / Config.FULL_MAP_SIZE;                idx += 1
        scalar[idx] = treasures_collected / 10.0;                   idx += 1
        scalar[idx] = has_speed_buff;                               idx += 1
        scalar[idx] = flash_ready;                                  idx += 1
        scalar[idx] = flash_cd_ratio;                               idx += 1
        scalar[idx] = stuck_flag;                                   idx += 1
        scalar[idx] = (1.0 + has_speed_buff) / 2.0;                idx += 1  # speed norm

        # ── B. Treasure info (60 = 10 × 6) ───────────────────────────
        for i in range(Config.MAX_TREASURES):
            if i < len(treasures):
                t_dist, t_dx, t_dz, _, _ = treasures[i]
                t_angle = math.atan2(t_dz, t_dx)
                scalar[idx] = 1.0;                                  idx += 1  # available
                scalar[idx] = t_dx / Config.FULL_MAP_SIZE;          idx += 1
                scalar[idx] = t_dz / Config.FULL_MAP_SIZE;          idx += 1
                scalar[idx] = t_dist / Config.MAP_DIAG;             idx += 1
                scalar[idx] = math.sin(t_angle);                    idx += 1
                scalar[idx] = math.cos(t_angle);                    idx += 1
            else:
                idx += 6  # zeros (not available)

        # ── C. Monster info (20 = 2 × 10) ────────────────────────────
        for i in range(Config.MAX_MONSTERS):
            for v in monster_feats[i]:
                scalar[idx] = v;                                    idx += 1

        # ── D. Skill / buff (6) ──────────────────────────────────────
        scalar[idx] = flash_count / 10.0;                           idx += 1
        scalar[idx] = float(len(buffs) > 0);                       idx += 1  # buff on map
        if buffs:
            buffs.sort(key=lambda b: b[0])
            b_dist, b_dx, b_dz, _, _ = buffs[0]
            b_angle = math.atan2(b_dz, b_dx)
            scalar[idx] = b_dist / Config.MAP_DIAG;                idx += 1
            scalar[idx] = math.sin(b_angle);                       idx += 1
            scalar[idx] = math.cos(b_angle);                       idx += 1
        else:
            idx += 3
        scalar[idx] = has_speed_buff;                               idx += 1

        # ── E. Game progress (15) ────────────────────────────────────
        progress = step_no / max(max_step, 1)
        pre_phase = float(step_no < self.monster_interval)
        post_phase = float(is_post_speedup)
        mid_phase = float((not pre_phase) and (not is_post_speedup))
        remaining = total_treasure - treasures_collected

        scalar[idx] = progress;                                     idx += 1
        scalar[idx] = pre_phase;                                    idx += 1
        scalar[idx] = mid_phase;                                    idx += 1
        scalar[idx] = post_phase;                                   idx += 1
        scalar[idx] = remaining / 10.0;                             idx += 1
        scalar[idx] = total_score / 2500.0;                         idx += 1
        scalar[idx] = step_score / 1500.0;                          idx += 1
        scalar[idx] = treasure_score / 1000.0;                      idx += 1
        scalar[idx] = total_score / max(step_no, 1) / 2.5;         idx += 1  # score rate

        # nearest treasure in view?
        nearest_in_view = 0.0
        if treasures:
            _, tdx, tdz, _, _ = treasures[0]
            if abs(tdx) <= Config.VIEW_RANGE and abs(tdz) <= Config.VIEW_RANGE:
                nearest_in_view = 1.0
        scalar[idx] = nearest_in_view;                              idx += 1

        scalar[idx] = min_monster_dist / Config.MAP_DIAG;           idx += 1
        esc = (1.0 / max(min_monster_dist, 1.0)) * (1.0 + post_phase)
        scalar[idx] = min(esc, 1.0);                                idx += 1  # escape urgency

        steps_to_m2 = max(self.monster_interval - step_no, 0)
        scalar[idx] = steps_to_m2 / max(self.monster_interval, 1);  idx += 1

        # monster speed ratio (0.5 normal, 1.0 sped-up)
        cur_m_speed = 2.0 if is_post_speedup else 1.0
        scalar[idx] = cur_m_speed / 2.0;                            idx += 1

        # approaching danger (mid-phase + monsters nearby)
        scalar[idx] = float(mid_phase and min_monster_dist < 30);   idx += 1

        # ==============================================================
        #  Build 5-channel map  (5 × 21 × 21)
        # ==============================================================
        maps = np.zeros(
            (Config.MAP_CHANNELS, Config.MAP_SIZE, Config.MAP_SIZE), dtype=np.float32
        )

        # Ch0: Passability
        maps[0] = self._parse_map_info(raw_map)

        # Ch1: Treasure positions (mark within local view)
        for t in treasures:
            _, _, _, tx, tz = t
            lr = int(round(tz - hero_z)) + Config.VIEW_RANGE
            lc = int(round(tx - hero_x)) + Config.VIEW_RANGE
            if 0 <= lr < Config.MAP_SIZE and 0 <= lc < Config.MAP_SIZE:
                maps[1, lr, lc] = 1.0

        # Ch2: Monster danger heatmap (Gaussian, σ=3)
        yy, xx = np.mgrid[0 : Config.MAP_SIZE, 0 : Config.MAP_SIZE]
        yy = yy.astype(np.float32)
        xx = xx.astype(np.float32)
        for i in range(Config.MAX_MONSTERS):
            if monster_feats[i][0] > 0.5:  # is_active
                m_dx_real = monster_feats[i][2] * Config.FULL_MAP_SIZE
                m_dz_real = monster_feats[i][3] * Config.FULL_MAP_SIZE
                m_local_r = m_dz_real + Config.VIEW_RANGE
                m_local_c = m_dx_real + Config.VIEW_RANGE
                dist_sq = (yy - m_local_r) ** 2 + (xx - m_local_c) ** 2
                maps[2] = np.maximum(maps[2], np.exp(-dist_sq / 18.0))

        # Ch3: Buff positions
        for b in buffs:
            _, _, _, bx, bz = b
            lr = int(round(bz - hero_z)) + Config.VIEW_RANGE
            lc = int(round(bx - hero_x)) + Config.VIEW_RANGE
            if 0 <= lr < Config.MAP_SIZE and 0 <= lc < Config.MAP_SIZE:
                maps[3, lr, lc] = 1.0

        # Ch4: Hero center marker
        maps[4, Config.VIEW_RANGE, Config.VIEW_RANGE] = 1.0

        # ── Concatenate scalar + flattened map ────────────────────────
        feature = np.concatenate([scalar, maps.flatten()])

        # ==============================================================
        #  Compute shaped reward
        # ==============================================================
        reward = self._compute_reward(
            hero_x, hero_z, step_no,
            treasure_score, treasures_collected, collected_buff,
            min_monster_dist, nearest_treasure_dist, monster_dists,
            stuck_flag, last_action, post_phase, env_obs,
        )

        # ── Update state for next step ────────────────────────────────
        self.last_hero_x = hero_x
        self.last_hero_z = hero_z
        self.last_treasure_score = treasure_score
        self.last_treasures_collected = treasures_collected
        self.last_collected_buff = collected_buff
        self.last_monster_dists = monster_dists[: Config.MAX_MONSTERS]
        while len(self.last_monster_dists) < Config.MAX_MONSTERS:
            self.last_monster_dists.append(Config.MAP_DIAG)
        self.last_nearest_treasure_dist = nearest_treasure_dist

        return feature, legal_action, [reward]

    # ==================================================================
    #  Reward shaping
    # ==================================================================
    def _compute_reward(
        self, hero_x, hero_z, step_no,
        treasure_score, treasures_collected, collected_buff,
        min_monster_dist, nearest_treasure_dist, monster_dists,
        stuck_flag, last_action, post_phase, env_obs,
    ):
        reward = 0.0

        # ── base survival ─────────────────────────────────────────────
        reward += Config.SURVIVE_REWARD

        # ── treasure collection  (sparse, dominant signal) ────────────
        new_treasures = treasures_collected - self.last_treasures_collected
        if new_treasures > 0:
            time_bonus = max(0.0, 1.0 - step_no / max(self.max_step, 1))
            reward += new_treasures * (Config.TREASURE_COLLECT_REWARD + time_bonus)

        # ── buff collection ───────────────────────────────────────────
        new_buffs = collected_buff - self.last_collected_buff
        if new_buffs > 0:
            reward += new_buffs * Config.BUFF_COLLECT_REWARD

        # ── treasure proximity shaping (dense, gated by safety) ───────
        if (
            self.last_nearest_treasure_dist < Config.MAP_DIAG
            and nearest_treasure_dist < Config.MAP_DIAG
            and min_monster_dist > 8
        ):
            delta_t = self.last_nearest_treasure_dist - nearest_treasure_dist
            reward += Config.TREASURE_PROXIMITY_COEF * float(np.clip(delta_t, -2.0, 2.0))

        # ── monster distance shaping (dense) ──────────────────────────
        for i in range(min(len(monster_dists), len(self.last_monster_dists))):
            if (
                monster_dists[i] < Config.MAP_DIAG
                and self.last_monster_dists[i] < Config.MAP_DIAG
            ):
                delta_m = monster_dists[i] - self.last_monster_dists[i]
                reward += Config.MONSTER_DIST_COEF * float(np.clip(delta_m, -3.0, 3.0))

        # ── wall / stuck penalty ──────────────────────────────────────
        if stuck_flag > 0.5 and last_action is not None and int(last_action) >= 0:
            reward += Config.WALL_PENALTY

        # ── repeat visit penalty ──────────────────────────────────────
        cell = (int(hero_x) // 4, int(hero_z) // 4)
        visits = self.visit_count.get(cell, 0)
        if visits > 3:
            reward += Config.REPEAT_PENALTY_COEF * (visits - 3)

        # ── death penalty (terminal) ──────────────────────────────────
        terminated = _get(env_obs, "terminated", False)
        if terminated:
            reward += Config.DEATH_PENALTY

        return float(reward)

    # ==================================================================
    #  Internal helpers
    # ==================================================================
    @staticmethod
    def _parse_legal_action(raw_legal):
        """Parse legal_act to 16-dim float list."""
        if raw_legal is not None:
            try:
                out = []
                for i in range(Config.ACTION_NUM):
                    if i < len(raw_legal):
                        out.append(float(bool(raw_legal[i])))
                    else:
                        out.append(0.0)
                return out
            except (TypeError, IndexError):
                pass
        # fallback: all moves legal, no flash
        return [1.0] * 8 + [0.0] * 8

    @staticmethod
    def _parse_map_info(raw_map):
        """Parse 21×21 map_info → numpy float32 array."""
        grid = np.ones((Config.MAP_SIZE, Config.MAP_SIZE), dtype=np.float32)
        if raw_map is not None:
            try:
                for i in range(min(Config.MAP_SIZE, len(raw_map))):
                    row = raw_map[i]
                    for j in range(min(Config.MAP_SIZE, len(row))):
                        grid[i, j] = float(row[j])
            except (TypeError, IndexError):
                pass
        return grid
