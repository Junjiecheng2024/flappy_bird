"""
Flappy Bird RL Project - Base Agent Module

Agent基类，定义RL智能体的通用接口
"""

from abc import ABC, abstractmethod
import torch
import numpy as np
from typing import Tuple, Optional, Dict, Any

from models.network import QNetwork
from utils.replay_buffer import ReplayBuffer
from config.config import Config


class BaseAgent(ABC):
    """
    强化学习智能体基类
    
    定义智能体的通用接口和公共功能
    """
    
    def __init__(self, config: Config):
        """
        Args:
            config: 配置对象
        """
        self.config = config
        self.device = torch.device(config.device)
        
        # 创建Q网络
        self.q_network = QNetwork(
            observation_space=config.observation_space,
            action_space=2,  # FlappyBird: 0=不动, 1=扇翅
            hidden_size=config.hidden_size
        ).to(self.device)
        
        # 优化器
        self.optimizer = torch.optim.Adam(
            self.q_network.parameters(),
            lr=config.learning_rate
        )
        
        # 经验回放缓冲区
        self.replay_buffer = ReplayBuffer(capacity=config.replay_buffer_size)
        
        # 训练统计
        self.total_steps = 0
        self.training_step = 0
        
        # 用于记录训练曲线
        self.loss_history = []
        self.q_value_history = []
        self.epsilon_history = []
    
    @abstractmethod
    def select_action(self, state: np.ndarray, epsilon: float = 0.0) -> int:
        """
        选择动作
        
        Args:
            state: 当前状态 (observation)
            epsilon: 探索率
            
        Returns:
            动作索引
        """
        pass
    
    @abstractmethod
    def update(self) -> Dict[str, float]:
        """
        执行一次训练更新
        
        Returns:
            包含训练指标的字典
        """
        pass
    
    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ) -> None:
        """存储transition到回放缓冲区"""
        self.replay_buffer.push(state, action, reward, next_state, done)
    
    def is_ready_for_training(self) -> bool:
        """检查是否可以开始训练（缓冲区是否足够）"""
        return self.replay_buffer.is_ready(self.config.batch_size)
    
    def save(self, filepath: str) -> None:
        """保存模型"""
        torch.save({
            'q_network': self.q_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'total_steps': self.total_steps,
            'training_step': self.training_step,
        }, filepath)
    
    def load(self, filepath: str) -> None:
        """加载模型"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.total_steps = checkpoint.get('total_steps', 0)
        self.training_step = checkpoint.get('training_step', 0)
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取训练统计信息"""
        return {
            'total_steps': self.total_steps,
            'training_step': self.training_step,
            'buffer_size': len(self.replay_buffer),
            'avg_loss': np.mean(self.loss_history[-100:]) if self.loss_history else 0,
            'avg_q_value': np.mean(self.q_value_history[-100:]) if self.q_value_history else 0,
        }