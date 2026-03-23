"""
Flappy Bird RL Project - Replay Buffer Module

经验回放缓冲区，用于存储和采样 transition
"""

import numpy as np
from collections import deque
from typing import Tuple, List
import torch


class ReplayBuffer:
    """
    经验回放缓冲区
    
    使用固定大小的循环缓冲区存储 transitions
    采样时随机抽取batch进行学习，打破时间相关性
    """
    
    def __init__(self, capacity: int):
        """
        Args:
            capacity: 缓冲区最大容量
        """
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)
        self.position = 0
    
    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ) -> None:
        """
        添加一个 transition 到缓冲区
        
        Args:
            state: 当前状态 (observation)
            action: 采取的动作
            reward: 获得的奖励
            next_state: 下一状态
            done: 是否结束
        """
        transition = (state, action, reward, next_state, done)
        self.buffer.append(transition)
    
    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """
        随机采样一个batch的 transitions
        
        Args:
            batch_size: batch大小
            
        Returns:
            tuple of tensors: (states, actions, rewards, next_states, dones)
        """
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        
        states = []
        actions = []
        rewards = []
        next_states = []
        dones = []
        
        for idx in indices:
            state, action, reward, next_state, done = self.buffer[idx]
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            next_states.append(next_state)
            dones.append(done)
        
        return (
            torch.FloatTensor(np.array(states)),
            torch.LongTensor(actions),
            torch.FloatTensor(rewards),
            torch.FloatTensor(np.array(next_states)),
            torch.FloatTensor(dones, dtype=torch.float32)
        )
    
    def __len__(self) -> int:
        """返回当前缓冲区中的样本数量"""
        return len(self.buffer)
    
    def is_ready(self, batch_size: int) -> bool:
        """检查缓冲区是否足够进行采样"""
        return len(self.buffer) >= batch_size


class PrioritizedReplayBuffer(ReplayBuffer):
    """
    优先级经验回放缓冲区 (PER)
    
    基于TD误差的优先级进行采样，优先学习高误差样本
    
    这是一个可选的扩展模块
    """
    
    def __init__(self, capacity: int, alpha: float = 0.6, beta: float = 0.4):
        """
        Args:
            capacity: 缓冲区最大容量
            alpha: 优先级指数 (0=均匀采样, 1=完全优先级)
            beta: 重要性采样指数 (用于补偿非均匀采样)
        """
        super().__init__(capacity)
        self.alpha = alpha
        self.beta = beta
        self.priorities = deque(maxlen=capacity)
        self.max_priority = 1.0
    
    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        td_error: float = None
    ) -> None:
        """添加transition，使用初始优先级（最大优先级）"""
        if td_error is None:
            td_error = self.max_priority
        
        priority = (abs(td_error) + 1e-5) ** self.alpha
        super().push(state, action, reward, next_state, done)
        self.priorities.append(priority)
        self.max_priority = max(self.max_priority, priority)
    
    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """基于优先级采样"""
        priorities = np.array(self.priorities)
        probs = priorities / priorities.sum()
        
        indices = np.random.choice(len(self.buffer), batch_size, p=probs)
        
        # 计算重要性采样权重
        weights = (len(self.buffer) * probs[indices]) ** (-self.beta)
        weights = weights / weights.max()
        
        states = []
        actions = []
        rewards = []
        next_states = []
        dones = []
        
        for idx in indices:
            state, action, reward, next_state, done = self.buffer[idx]
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            next_states.append(next_state)
            dones.append(done)
        
        return (
            torch.FloatTensor(np.array(states)),
            torch.LongTensor(actions),
            torch.FloatTensor(rewards),
            torch.FloatTensor(np.array(next_states)),
            torch.FloatTensor(dones, dtype=torch.float32),
            torch.FloatTensor(weights),
            indices
        )
    
    def update_priorities(self, indices: List[int], td_errors: List[float]) -> None:
        """更新已采样样本的优先级"""
        for idx, error in zip(indices, td_errors):
            priority = (abs(error) + 1e-5) ** self.alpha
            self.priorities[idx] = priority
            self.max_priority = max(self.max_priority, priority)