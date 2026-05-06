#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

Training workflow for Gorge Chase PPO.
峡谷追猎 PPO 训练工作流。
"""
import os
import copy
import random
import time

import numpy as np

from agent_ppo.feature.definition import SampleData, sample_process
from tools.metrics_utils import get_training_metrics
from tools.train_env_conf_validate import read_usr_conf
from common_python.utils.workflow_disaster_recovery import handle_disaster_recovery

# ── Curriculum definition ─────────────────────────────────────────────────
# Each stage: episode upper-bound, (treasure_min, treasure_max),
#             (buff_min, buff_max), (monster_interval_min, max),
#             (monster_speedup_min, max), max_step
_CURRICULUM = [
    {
        "ep_end": 150,
        "treasure": (9, 10),
        "buff": (2, 2),
        "m_interval": (220, 300),
        "m_speedup": (360, 460),
        "max_step": 2000,
    },
    {
        "ep_end": 500,
        "treasure": (8, 10),
        "buff": (1, 2),
        "m_interval": (160, 280),
        "m_speedup": (240, 420),
        "max_step": 2000,
    },
    {
        "ep_end": 900,
        "treasure": (7, 10),
        "buff": (1, 2),
        "m_interval": (120, 220),
        "m_speedup": (180, 320),
        "max_step": 2000,
    },
    {
        "ep_end": 99999999,
        "treasure": (6, 10),
        "buff": (0, 2),
        "m_interval": (120, 320),
        "m_speedup": (140, 420),
        "max_step": 1000,
    },
]

_TRAIN_MAPS = [1, 2, 3, 4, 5, 6, 7, 8]
_VAL_MAPS = [9, 10]
VAL_EVERY = 10       # run 1 validation episode every N episodes
MODEL_SAVE_INTERVAL = 1800  # seconds


# ── Workflow entry point ──────────────────────────────────────────────────
def workflow(envs, agents, logger=None, monitor=None, *args, **kwargs):
    """Framework entry point.  框架入口函数。"""
    last_save_model_time = time.time()
    env = envs[0]
    agent = agents[0]

    usr_conf = read_usr_conf("agent_ppo/conf/train_env_conf.toml", logger)
    if usr_conf is None:
        logger.error(
            "usr_conf is None, please check agent_ppo/conf/train_env_conf.toml"
        )
        return

    episode_runner = EpisodeRunner(
        env=env,
        agent=agent,
        usr_conf=usr_conf,
        logger=logger,
        monitor=monitor,
    )

    while True:
        for g_data in episode_runner.run_episodes():
            agent.send_sample_data(g_data)
            g_data.clear()
            now = time.time()
            if now - last_save_model_time >= MODEL_SAVE_INTERVAL:
                agent.save_model()
                last_save_model_time = now


# ── Episode runner ────────────────────────────────────────────────────────
class EpisodeRunner:
    def __init__(self, env, agent, usr_conf, logger, monitor):
        self.env = env
        self.agent = agent
        self.base_usr_conf = copy.deepcopy(usr_conf)
        self.logger = logger
        self.monitor = monitor
        self.episode_cnt = 0
        self.last_report_monitor_time = 0
        self.last_get_training_metrics_time = 0

    # ------------------------------------------------------------------
    def _curr_stage(self):
        for s in _CURRICULUM:
            if self.episode_cnt < s["ep_end"]:
                return s
        return _CURRICULUM[-1]

    # ------------------------------------------------------------------
    def _build_conf(self, is_val=False):
        """Deep-copy base config and override for curriculum / validation."""
        conf = copy.deepcopy(self.base_usr_conf)
        # Support both wrapped {"env_conf": {...}} and flat dict formats
        env_conf = conf.get("env_conf", conf) if isinstance(conf, dict) else conf

        if is_val:
            env_conf["map"] = _VAL_MAPS
            env_conf["map_random"] = True
            env_conf["treasure_count"] = 10
            env_conf["buff_count"] = 2
            env_conf["buff_cooldown"] = 200
            env_conf["talent_cooldown"] = 100
            env_conf["monster_interval"] = 300
            env_conf["monster_speedup"] = 500
            env_conf["max_step"] = 1000
        else:
            s = self._curr_stage()
            env_conf["map"] = _TRAIN_MAPS
            env_conf["map_random"] = True
            env_conf["treasure_count"] = random.randint(*s["treasure"])
            env_conf["buff_count"] = random.randint(*s["buff"])
            env_conf["monster_interval"] = random.randint(*s["m_interval"])
            env_conf["monster_speedup"] = random.randint(*s["m_speedup"])
            env_conf["max_step"] = s["max_step"]

        return conf

    # ------------------------------------------------------------------
    def run_episodes(self):
        """Generator: run one episode at a time, yield training samples.
        生成器：每次运行一局，yield 训练样本。
        """
        while True:
            # ── fetch training metrics periodically ───────────────────
            now = time.time()
            if now - self.last_get_training_metrics_time >= 60:
                training_metrics = get_training_metrics()
                self.last_get_training_metrics_time = now
                if training_metrics is not None:
                    self.logger.info(f"training_metrics is {training_metrics}")

            # ── decide episode type ───────────────────────────────────
            is_val = (self.episode_cnt > 0 and self.episode_cnt % VAL_EVERY == 0)
            episode_conf = self._build_conf(is_val)

            # ── reset env ────────────────────────────────────────────
            env_obs = self.env.reset(episode_conf)

            if handle_disaster_recovery(env_obs, self.logger):
                continue

            # ── reset agent & load latest model ──────────────────────
            self.agent.reset(env_obs)
            self.agent.load_model(id="latest")

            # ── initial observation ───────────────────────────────────
            obs_data, remain_info = self.agent.observation_process(env_obs)

            collector = []
            self.episode_cnt += 1
            done = False
            step = 0
            total_reward = 0.0
            tag = "[VAL] " if is_val else "[TRAIN]"
            stage_info = "val" if is_val else f"stage≤{self._curr_stage()['ep_end']}"
            self.logger.info(
                f"{tag} Episode {self.episode_cnt} start  ({stage_info})"
            )

            # ── episode loop ──────────────────────────────────────────
            while not done:
                act_data = self.agent.predict(list_obs_data=[obs_data])[0]
                act = self.agent.action_process(act_data)

                env_reward, env_obs = self.env.step(act)

                if handle_disaster_recovery(env_obs, self.logger):
                    break

                terminated = env_obs["terminated"]
                truncated = env_obs["truncated"]
                step += 1
                done = terminated or truncated

                # Process next observation → get shaped reward
                _obs_data, _remain_info = self.agent.observation_process(env_obs)
                reward = np.array(
                    _remain_info.get("reward", [0.0]), dtype=np.float32
                )
                total_reward += float(reward[0])

                final_reward = np.zeros(1, dtype=np.float32)

                if done:
                    result_str = "TERMINATED" if terminated else "TRUNCATED"
                    # Extract env score for logging
                    obs_obj = (
                        env_obs.get("observation")
                        if isinstance(env_obs, dict)
                        else getattr(env_obs, "observation", None)
                    )
                    ei = getattr(obs_obj, "env_info", None) if obs_obj else None
                    t_score = float(getattr(ei, "treasure_score", 0)) if ei else 0.0
                    s_score = float(getattr(ei, "step_score", 0)) if ei else 0.0
                    t_count = int(getattr(ei, "treasures_collected", 0)) if ei else 0

                    self.logger.info(
                        f"{tag} [GAMEOVER] ep:{self.episode_cnt} steps:{step} "
                        f"result:{result_str} shaped_reward:{total_reward:.3f} "
                        f"treasure_score:{t_score:.0f} step_score:{s_score:.0f} "
                        f"treasures_collected:{t_count}"
                    )

                # ── only collect samples for training episodes ────────
                if not is_val:
                    frame = SampleData(
                        obs=np.array(obs_data.feature, dtype=np.float32),
                        legal_action=np.array(
                            obs_data.legal_action, dtype=np.float32
                        ),
                        act=np.array([act_data.action[0]], dtype=np.float32),
                        reward=reward,
                        done=np.array([float(done)], dtype=np.float32),
                        reward_sum=np.zeros(1, dtype=np.float32),
                        value=np.array(act_data.value, dtype=np.float32).flatten()[:1],
                        next_value=np.zeros(1, dtype=np.float32),
                        advantage=np.zeros(1, dtype=np.float32),
                        prob=np.array(act_data.prob, dtype=np.float32),
                    )
                    collector.append(frame)

                if done:
                    if not is_val and collector:
                        collector[-1].reward = collector[-1].reward + final_reward

                    # Monitor report
                    now = time.time()
                    if now - self.last_report_monitor_time >= 60 and self.monitor:
                        monitor_data = {
                            "reward": round(
                                total_reward + float(final_reward[0]), 4
                            ),
                            "episode_steps": step,
                            "episode_cnt": self.episode_cnt,
                            "is_val": int(is_val),
                        }
                        self.monitor.put_data({os.getpid(): monitor_data})
                        self.last_report_monitor_time = now

                    # Yield training samples; skip for validation
                    if not is_val and collector:
                        collector = sample_process(collector)
                        yield collector
                    break

                obs_data = _obs_data
                remain_info = _remain_info
