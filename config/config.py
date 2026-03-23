"""
Flappy Bird RL Project - Configuration Module

超参数配置管理，支持多组实验对比
"""

from dataclasses import dataclass
from typing import List, Optional
import torch


@dataclass
class Config:
    """基础配置类"""
    
    # 环境配置
    env_id: str = "FlappyBird-v0"
    
    # 训练配置
    num_episodes: int = 1000
    max_steps_per_episode: int = 10000  # 防止无限循环
    
    # 网络配置
    hidden_size: int = 128
    observation_space: int = 12  # FlappyBird observation维度
    
    # 学习配置
    learning_rate: float = 1e-3
    gamma: float = 0.99  # 折扣因子
    batch_size: int = 64
    
    # 经验回放配置
    replay_buffer_size: int = 50000
    
    # 目标网络配置
    target_update_freq: int = 500  # 多少步更新一次目标网络
    
    # 探索配置 (epsilon-greedy)
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay_steps: int = 10000  # epsilon从1.0衰减到0.01的步数
    
    # 设备配置
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 保存配置
    save_freq: int = 100  # 每多少个episode保存一次
    eval_freq: int = 50   # 每多少个episode评估一次
    eval_episodes: int = 100  # 评估时的episode数量
    
    # 成功标准
    target_score: float = 5.0  # 目标平均分数
    
    def get_epsilon(self, step: int) -> float:
        """获取当前step的epsilon值（线性衰减）"""
        fraction = min(1.0, step / self.epsilon_decay_steps)
        return self.epsilon_start + fraction * (self.epsilon_end - self.epsilon_start)


class ExperimentConfig:
    """实验配置 - 用于超参数搜索"""
    
    # 学习率候选值
    LEARNING_RATES = [1e-3, 5e-4, 1e-4]
    
    # 批量大小候选值
    BATCH_SIZES = [32, 64, 128]
    
    # 回放缓冲区大小候选值
    REPLAY_BUFFER_SIZES = [10000, 50000, 100000]
    
    # 目标网络更新频率候选值
    TARGET_UPDATE_FREQS = [100, 500, 1000]
    
    @classmethod
    def get_dqn_baseline(cls) -> Config:
        """DQN基线配置"""
        return Config(
            learning_rate=1e-3,
            batch_size=64,
            replay_buffer_size=50000,
            target_update_freq=500,
        )
    
    @classmethod
    def get_double_dqn_baseline(cls) -> Config:
        """Double DQN基线配置"""
        return Config(
            learning_rate=1e-3,
            batch_size=64,
            replay_buffer_size=50000,
            target_update_freq=500,
        )