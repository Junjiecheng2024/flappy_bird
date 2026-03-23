"""
Flappy Bird RL - Agents Package
"""

from agents.base_agent import BaseAgent
from agents.dqn_agent import DQNAgent
from agents.double_dqn_agent import DoubleDQNAgent

__all__ = [
    'BaseAgent',
    'DQNAgent',
    'DoubleDQNAgent',
]