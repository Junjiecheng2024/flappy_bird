"""
Flappy Bird RL Project - DQN Agent Module

实现标准的 Deep Q-Network 算法

核心组件:
- Q-Network: 近似Q值函数
- Target Network: 稳定训练目标
- Experience Replay: 打破时间相关性
- Epsilon-Greedy: 探索策略
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, Any

from agents.base_agent import BaseAgent
from config.config import Config


class DQNAgent(BaseAgent):
    """
    DQN 智能体
    
    使用目标网络和经验回放进行Q学习
    目标网络定期从Q网络更新
    """
    
    def __init__(self, config: Config):
        """
        Args:
            config: 配置对象
        """
        super().__init__(config)
        
        # 创建目标网络（与Q网络结构相同）
        self.target_network = QNetwork(
            observation_space=config.observation_space,
            action_space=2,
            hidden_size=config.hidden_size
        ).to(self.device)
        
        # 初始化目标网络权重（与Q网络相同）
        self.target_network.load_state_dict(self.q_network.state_dict())
        
        # 目标网络设置为评估模式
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
            # 随机探索
            return np.random.randint(0, 2)
        else:
            # 贪婪选择
            with torch.no_grad():
                q_values = self.q_network(state_tensor.unsqueeze(0))
                return q_values.argmax(dim=1).item()
    
    def update(self) -> Dict[str, float]:
        """
        执行一次训练更新 (DQN算法核心)
        
        DQN更新公式:
        Q(s,a) ← Q(s,a) + α * (r + γ * max_a' Q_target(s',a') - Q(s,a))
        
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
        
        # ========== DQN 核心 ==========
        # 计算当前Q值: Q(s,a)
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # 计算目标Q值: r + γ * max_a' Q_target(s',a')
        with torch.no_grad():
            # 使用目标网络计算下一状态的Q值
            # max操作选出最大值（这是过估计的来源之一）
            next_q_values = self.target_network(next_states).max(dim=1)[0]
            
            # 目标: r + γ * max_a' Q_target(s',a')
            # 如果done，则没有未来奖励
            target_q_values = rewards + (1 - dones) * self.config.gamma * next_q_values
        
        # 计算损失: MSE(Q(s,a), target)
        loss = F.mse_loss(current_q_values, target_q_values)
        
        # 反向传播更新
        self.optimizer.zero_grad()
        loss.backward()
        
        # 梯度裁剪，防止梯度爆炸
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)
        
        self.optimizer.step()
        
        # 更新目标网络
        self.target_update_counter += 1
        if self.target_update_counter >= self.config.target_update_freq:
            self.target_network.load_state_dict(self.q_network.state_dict())
            self.target_update_counter = 0
        
        # 记录训练统计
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