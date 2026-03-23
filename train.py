"""
Flappy Bird RL Project - Training Module

训练循环实现
"""

import os
import time
import numpy as np
from typing import Optional, Dict, Any
from collections import deque

import gymnasium as gym
from flappy_bird_gymnasium import flappybird

from config.config import Config
from agents.dqn_agent import DQNAgent
from agents.double_dqn_agent import DoubleDQNAgent
from utils.visualizer import Visualizer


class Trainer:
    """
    训练管理器
    
    负责:
    - 单个智能体的训练循环
    - 评估和保存最佳模型
    - 记录训练指标
    """
    
    def __init__(
        self,
        agent: DQNAgent,
        config: Config,
        env_id: str = "FlappyBird-v0",
        results_dir: str = "results"
    ):
        """
        Args:
            agent: 要训练的智能体
            config: 配置
            env_id: 环境ID
            results_dir: 结果保存目录
        """
        self.agent = agent
        self.config = config
        self.env_id = env_id
        self.results_dir = results_dir
        
        # 创建环境
        self.env = gym.make(env_id)
        
        # 可视化工具
        self.visualizer = Visualizer(save_dir=results_dir)
        
        # 训练记录
        self.episode_rewards = []
        self.episode_lengths = []
        self.eval_rewards = []
        
        # 最佳分数跟踪
        self.best_eval_reward = 0.0
        self.best_model_path = None
        
        # 用于平滑的队列
        self.reward_window = deque(maxlen=100)
        
    def train(self, num_episodes: int = None) -> Dict[str, Any]:
        """
        训练循环
        
        Args:
            num_episodes: 训练episode数量，默认使用config中的值
            
        Returns:
            训练结果字典
        """
        if num_episodes is None:
            num_episodes = self.config.num_episodes
        
        print(f"开始训练: {num_episodes} episodes")
        print(f"设备: {self.config.device}")
        print(f"智能体类型: {type(self.agent).__name__}")
        print("-" * 50)
        
        training_start_time = time.time()
        
        for episode in range(1, num_episodes + 1):
            episode_start_time = time.time()
            
            # 重置环境
            state, _ = self.env.reset()
            
            total_reward = 0
            episode_length = 0
            done = False
            
            # epsilon衰减
            epsilon = self.config.get_epsilon(self.agent.total_steps)
            
            while not done and episode_length < self.config.max_steps_per_episode:
                # 选择动作
                action = self.agent.select_action(state, epsilon)
                
                # 执行动作
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated
                
                # 存储transition
                self.agent.store_transition(state, action, reward, next_state, done)
                
                # 训练更新
                if self.agent.is_ready_for_training():
                    self.agent.update()
                
                state = next_state
                total_reward += reward
                episode_length += 1
                self.agent.total_steps += 1
            
            # 记录episode结果
            self.episode_rewards.append(total_reward)
            self.episode_lengths.append(episode_length)
            self.reward_window.append(total_reward)
            
            # 定期评估
            if episode % self.config.eval_freq == 0:
                eval_reward = self.evaluate(n_episodes=self.config.eval_episodes)
                self.eval_rewards.append(eval_reward)
                
                # 保存最佳模型
                if eval_reward > self.best_eval_reward:
                    self.best_eval_reward = eval_reward
                    self.save_best_model()
                
                print(f"Episode {episode}/{num_episodes} | "
                      f"Reward: {total_reward:.1f} | "
                      f"Avg Reward (100): {np.mean(self.reward_window):.1f} | "
                      f"Eval Reward: {eval_reward:.1f} | "
                      f"Steps: {episode_length} | "
                      f"Epsilon: {epsilon:.3f}")
            else:
                if episode % 10 == 0:
                    print(f"Episode {episode}/{num_episodes} | "
                          f"Reward: {total_reward:.1f} | "
                          f"Avg Reward (100): {np.mean(self.reward_window):.1f} | "
                          f"Steps: {episode_length}")
            
            # 定期保存
            if episode % self.config.save_freq == 0:
                self.save_checkpoint(episode)
        
        training_time = time.time() - training_start_time
        
        print("-" * 50)
        print(f"训练完成! 用时: {training_time/60:.1f} 分钟")
        print(f"最佳评估分数: {self.best_eval_reward:.1f}")
        
        return self._get_training_results()
    
    def evaluate(self, n_episodes: int = 100) -> float:
        """
        评估智能体性能
        
        Args:
            n_episodes: 评估episode数量
            
        Returns:
            平均分数
        """
        eval_rewards = []
        
        for _ in range(n_episodes):
            state, _ = self.env.reset()
            total_reward = 0
            done = False
            steps = 0
            
            while not done and steps < self.config.max_steps_per_episode:
                # 评估时使用贪婪策略（不探索）
                action = self.agent.select_action(state, epsilon=0.0)
                state, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated
                total_reward += reward
                steps += 1
            
            eval_rewards.append(total_reward)
        
        return np.mean(eval_rewards)
    
    def save_best_model(self) -> None:
        """保存最佳模型"""
        os.makedirs(self.results_dir, exist_ok=True)
        model_path = os.path.join(
            self.results_dir, 
            f"best_model_{type(self.agent).__name__}.pt"
        )
        self.agent.save(model_path)
        self.best_model_path = model_path
    
    def save_checkpoint(self, episode: int) -> None:
        """保存检查点"""
        os.makedirs(self.results_dir, exist_ok=True)
        checkpoint_path = os.path.join(
            self.results_dir,
            f"checkpoint_ep{episode}_{type(self.agent).__name__}.pt"
        )
        self.agent.save(checkpoint_path)
    
    def _get_training_results(self) -> Dict[str, Any]:
        """获取训练结果摘要"""
        return {
            'algorithm': type(self.agent).__name__,
            'num_episodes': len(self.episode_rewards),
            'total_steps': self.agent.total_steps,
            'training_time': time.time(),
            'best_eval_reward': self.best_eval_reward,
            'final_avg_reward': np.mean(self.episode_rewards[-100:]),
            'best_episode_reward': max(self.episode_rewards),
            'episode_rewards': self.episode_rewards,
            'episode_lengths': self.episode_lengths,
            'eval_rewards': self.eval_rewards,
            'best_model_path': self.best_model_path,
        }
    
    def close(self) -> None:
        """关闭环境"""
        self.env.close()


def train_dqn(config: Config = None, results_dir: str = "results/dqn") -> Dict[str, Any]:
    """训练DQN智能体"""
    if config is None:
        config = Config()
    
    agent = DQNAgent(config)
    trainer = Trainer(agent, config, results_dir=results_dir)
    
    try:
        results = trainer.train()
        return results
    finally:
        trainer.close()


def train_double_dqn(config: Config = None, results_dir: str = "results/double_dqn") -> Dict[str, Any]:
    """训练Double DQN智能体"""
    if config is None:
        config = Config()
    
    agent = DoubleDQNAgent(config)
    trainer = Trainer(agent, config, results_dir=results_dir)
    
    try:
        results = trainer.train()
        return results
    finally:
        trainer.close()