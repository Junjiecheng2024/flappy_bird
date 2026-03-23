"""
Flappy Bird RL Project - Q-Network Module

实现DQN使用的深度Q网络
采用三层全连接网络架构: 12 -> 128 -> 128 -> 128 -> 2
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class QNetwork(nn.Module):
    """
    深度Q网络
    
    结构: 3层全连接网络
    - Input: observation_space (12维)
    - Hidden: 128 units (3层)
    - Output: action_space (2维Q值)
    """
    
    def __init__(
        self,
        observation_space: int = 12,  # FlappyBird observation维度
        action_space: int = 2,       # FlappyBird action维度 (扇翅/不扇翅)
        hidden_size: int = 128
    ):
        super(QNetwork, self).__init__()
        
        self.observation_space = observation_space
        self.action_space = action_space
        self.hidden_size = hidden_size
        
        # 三层全连接网络
        self.fc1 = nn.Linear(observation_space, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, hidden_size)
        self.fc4 = nn.Linear(hidden_size, action_space)
        
        # 权重初始化
        self._initialize_weights()
    
    def _initialize_weights(self):
        """使用He初始化"""
        for layer in [self.fc1, self.fc2, self.fc3]:
            nn.init.kaiming_normal_(layer.weight, mode='fan_in', nonlinearity='relu')
            nn.init.constant_(layer.bias, 0)
        
        # 输出层使用较小初始化
        nn.init.kaiming_normal_(self.fc4.weight, mode='fan_in', nonlinearity='linear')
        nn.init.constant_(self.fc4.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: observation tensor, shape (batch_size, observation_space)
            
        Returns:
            Q-values for each action, shape (batch_size, action_space)
        """
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = self.fc4(x)
        return x
    
    def get_action(self, observation: torch.Tensor, epsilon: float = 0.0) -> int:
        """
        使用epsilon-greedy策略选择动作
        
        Args:
            observation: 单个observation (不包含batch维度)
            epsilon: 探索概率
            
        Returns:
            选择的动作索引
        """
        if torch.rand(1).item() < epsilon:
            # 随机探索
            return torch.randint(0, self.action_space, (1,)).item()
        else:
            # 贪婪选择
            with torch.no_grad():
                q_values = self.forward(observation.unsqueeze(0))
                return q_values.argmax(dim=1).item()


class DuelingQNetwork(nn.Module):
    """
    Dueling DQN网络架构
    
    将Q值分解为状态值函数V(s)和优势函数A(s,a)
    Q(s,a) = V(s) + A(s,a) - mean(A(s,a'))
    
    这是一个可选的扩展模块
    """
    
    def __init__(
        self,
        observation_space: int = 12,
        action_space: int = 2,
        hidden_size: int = 128
    ):
        super(DuelingQNetwork, self).__init__()
        
        self.action_space = action_space
        
        # 共享特征提取层
        self.feature = nn.Sequential(
            nn.Linear(observation_space, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU()
        )
        
        # 价值函数 V(s)
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1)
        )
        
        # 优势函数 A(s,a)
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, action_space)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature(x)
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)
        
        # Q(s,a) = V(s) + A(s,a) - mean(A(s,a'))
        q_values = value + (advantage - advantage.mean(dim=-1, keepdim=True))
        return q_values