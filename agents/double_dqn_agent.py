"""
Flappy Bird RL Project - Double DQN Agent Module

实现 Double DQN 算法

核心改进:
- DQN问题: max操作导致Q值过估计
- Double DQN解决方案: 解耦动作选择和评估
  - 用在线网络选择最优动作
  - 用目标网络评估该动作的Q值
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, Any

from agents.base_agent import BaseAgent
from config.config import Config


class DoubleDQNAgent(BaseAgent):
    """
    Double DQN 智能体
    
    与DQN的区别在于目标Q值的计算方式:
    - DQN: r + γ * max_a' Q_target(s', a')
    - Double DQN: r + γ * Q_target(s', argmax_a' Q_online(s', a'))
    
    这样可以减少Q值的过估计问题
    """
    
    def __init__(self, config: Config):
        """
        Args:
            config: 配置对象
        """
        super().__init__(config)
        
        # 创建目标网络
        self.target_network = QNetwork(
            observation_space=config.observation_space,
            action_space=2,
            hidden_size=config.hidden_size
        ).to(self.device)
        
        # 初始化目标网络权重
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()
        
        # 训练统计
        self.target_update_counter = 0
    
    def select_action(self, state: np.ndarray, epsilon: float = 0.0) -> int:
        """
        使用epsilon-greedy策略选择动作
        
        Args:
            state: 当前状态 (observation)
            epsilon: 探索率
            
        Returns:
            动作索引 (0=不动, 1=扇翅)
        """
        state_tensor = torch.FloatTensor(state).to(self.device)
        
        if np.random.random() < epsilon:
            return np.random.randint(0, 2)
        else:
            with torch.no_grad():
                q_values = self.q_network(state_tensor.unsqueeze(0))
                return q_values.argmax(dim=1).item()
    
    def update(self) -> Dict[str, float]:
        """
        执行一次训练更新 (Double DQN算法核心)
        
        Double DQN更新公式:
        Q(s,a) ← Q(s,a) + α * (r + γ * Q_target(s', argmax_a' Q_online(s',a')) - Q(s,a))
        
        与DQN的区别:
        - DQN用max选择和评估: max_a' Q_target(s',a')
        - Double DQN解耦: argmax_a' Q_online(s',a') 选择, Q_target评估
        
        Returns:
            包含 loss 和其他指标的字典
        """
        if not self.is_ready_for_training():
            return {'loss': 0.0, 'q_value': 0.0}
        
        # 从回放缓冲区采样
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            self.config.batch_size
        )
        
        # 移动到设备
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)
        
        # ========== Double DQN 核心 ==========
        # 1. 用在线网络选择下一状态的最优动作
        with torch.no_grad():
            # 在线网络选出最大Q值对应的动作
            next_actions_online = self.q_network(next_states).argmax(dim=1)
        
        # 2. 用目标网络评估该动作的Q值
        with torch.no_grad():
            # 关键区别: 不再使用max，而是用在线网络选出的动作
            # target网络的Q值 = target网络对"在线网络选出的动作"的评估
            next_q_values = self.target_network(next_states).gather(
                1, 
                next_actions_online.unsqueeze(1)
            ).squeeze(1)
            
            # 计算目标Q值
            target_q_values = rewards + (1 - dones) * self.config.gamma * next_q_values
        
        # 3. 计算当前Q值并更新
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # 计算损失
        loss = F.mse_loss(current_q_values, target_q_values)
        
        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        # 更新目标网络
        self.target_update_counter += 1
        if self.target_update_counter >= self.config.target_update_freq:
            self.target_network.load_state_dict(self.q_network.state_dict())
            self.target_update_counter = 0
        
        # 记录统计
        self.training_step += 1
        self.loss_history.append(loss.item())
        self.q_value_history.append(current_q_values.mean().item())
        
        return {
            'loss': loss.item(),
            'q_value': current_q_values.mean().item(),
            'target_q_value': target_q_values.mean().item(),
        }
    
    def update_target_network(self) -> None:
        """手动更新目标网络"""
        self.target_network.load_state_dict(self.q_network.state_dict())