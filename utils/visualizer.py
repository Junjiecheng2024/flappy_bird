"""
Flappy Bird RL Project - Visualizer Module

可视化工具: 绘制训练曲线、生成GIF等
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Optional, Tuple
from collections import deque


class Visualizer:
    """
    训练可视化工具
    
    功能:
    - 绘制reward曲线
    - 绘制loss曲线
    - 绘制Q值变化
    - 比较不同算法/超参数
    """
    
    def __init__(self, save_dir: str = "results"):
        """
        Args:
            save_dir: 保存图片的目录
        """
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
        # 用于平滑绘图的数据
        self.smoothing_window = 10
    
    def smooth_data(self, data: List[float], window: int = None) -> np.ndarray:
        """对数据进行移动平均平滑"""
        if window is None:
            window = self.smoothing_window
        
        if len(data) < window:
            return np.array(data)
        
        smoothed = np.convolve(data, np.ones(window)/window, mode='valid')
        # 补齐前面几个点
        smoothed = np.concatenate([
            np.full(window - 1, data[0]),
            smoothed
        ])
        return smoothed
    
    def plot_reward_curve(
        self,
        rewards: List[float],
        eval_rewards: List[float] = None,
        title: str = "Training Reward",
        save_path: Optional[str] = None,
        show: bool = False
    ) -> plt.Figure:
        """
        绘制reward曲线
        
        Args:
            rewards: 每个episode的reward列表
            eval_rewards: 评估时的reward列表
            title: 图表标题
            save_path: 保存路径
            show: 是否显示
            
        Returns:
            matplotlib Figure对象
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        episodes = range(1, len(rewards) + 1)
        
        # 绘制原始数据
        ax.plot(episodes, rewards, alpha=0.3, color='blue', label='Episode Reward')
        
        # 绘制平滑后的数据
        if len(rewards) > self.smoothing_window:
            smoothed = self.smooth_data(rewards)
            ax.plot(episodes, smoothed, color='blue', linewidth=2, label='Smoothed')
        
        # 绘制评估曲线
        if eval_rewards:
            eval_episodes = [i * (len(rewards) // len(eval_rewards)) 
                          for i in range(1, len(eval_rewards) + 1)]
            ax.plot(eval_episodes, eval_rewards, color='red', 
                   linewidth=2, marker='o', markersize=3, label='Eval Reward')
        
        ax.set_xlabel('Episode', fontsize=12)
        ax.set_ylabel('Reward', fontsize=12)
        ax.set_title(title, fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150)
        
        if show:
            plt.show()
        
        return fig
    
    def plot_loss_curve(
        self,
        losses: List[float],
        title: str = "Training Loss",
        save_path: Optional[str] = None,
        show: bool = False
    ) -> plt.Figure:
        """绘制loss曲线"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        steps = range(1, len(losses) + 1)
        
        # 每隔一定步数采样，避免绘图过慢
        step = max(1, len(losses) // 1000)
        sampled_losses = [losses[i] for i in range(0, len(losses), step)]
        sampled_steps = [steps[i] for i in range(0, len(steps), step)]
        
        ax.plot(sampled_steps, sampled_losses, alpha=0.5, color='orange')
        
        # 平滑曲线
        if len(sampled_losses) > self.smoothing_window:
            smoothed = self.smooth_data(sampled_losses)
            ax.plot(sampled_steps, smoothed, color='orange', linewidth=2)
        
        ax.set_xlabel('Training Step', fontsize=12)
        ax.set_ylabel('Loss', fontsize=12)
        ax.set_title(title, fontsize=14)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150)
        
        if show:
            plt.show()
        
        return fig
    
    def plot_q_value_curve(
        self,
        q_values: List[float],
        title: str = "Q-Value Estimate",
        save_path: Optional[str] = None,
        show: bool = False
    ) -> plt.Figure:
        """绘制Q值估计曲线"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        steps = range(1, len(q_values) + 1)
        
        step = max(1, len(q_values) // 1000)
        sampled_q = [q_values[i] for i in range(0, len(q_values), step)]
        sampled_steps = [steps[i] for i in range(0, len(steps), step)]
        
        ax.plot(sampled_steps, sampled_q, alpha=0.5, color='green')
        
        if len(sampled_q) > self.smoothing_window:
            smoothed = self.smooth_data(sampled_q)
            ax.plot(sampled_steps, smoothed, color='green', linewidth=2)
        
        ax.set_xlabel('Training Step', fontsize=12)
        ax.set_ylabel('Q Value', fontsize=12)
        ax.set_title(title, fontsize=14)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150)
        
        if show:
            plt.show()
        
        return fig
    
    def plot_algorithm_comparison(
        self,
        results: Dict[str, Dict[str, List[float]]],
        metric: str = "rewards",
        title: str = "Algorithm Comparison",
        save_path: Optional[str] = None,
        show: bool = False
    ) -> plt.Figure:
        """
        比较不同算法的效果
        
        Args:
            results: {
                'DQN': {'rewards': [...], 'losses': [...]},
                'Double DQN': {'rewards': [...], 'losses': [...]}
            }
            metric: 比较的指标 (rewards/losses/q_values)
            title: 图表标题
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        colors = ['blue', 'red', 'green', 'orange', 'purple']
        
        for i, (name, data) in enumerate(results.items()):
            if metric in data and len(data[metric]) > 0:
                episodes = range(1, len(data[metric]) + 1)
                color = colors[i % len(colors)]
                
                # 每隔一定步数采样
                step = max(1, len(data[metric]) // 500)
                sampled = [data[metric][j] for j in range(0, len(data[metric]), step)]
                sampled_episodes = [episodes[j] for j in range(0, len(episodes), step)]
                
                ax.plot(sampled_episodes, sampled, alpha=0.5, color=color, label=f'{name}')
                
                # 平滑曲线
                if len(sampled) > self.smoothing_window:
                    smoothed = self.smooth_data(sampled)
                    ax.plot(sampled_episodes, smoothed, color=color, linewidth=2)
        
        ax.set_xlabel('Episode', fontsize=12)
        ax.set_ylabel(metric.capitalize(), fontsize=12)
        ax.set_title(title, fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150)
        
        if show:
            plt.show()
        
        return fig
    
    def plot_hyperparameter_impact(
        self,
        results: Dict[str, float],
        param_name: str,
        title: Optional[str] = None,
        save_path: Optional[str] = None,
        show: bool = False
    ) -> plt.Figure:
        """
        绘制超参数对性能的影响
        
        Args:
            results: {param_value: avg_reward}
            param_name: 超参数名称
        """
        fig, ax = plt.subplots(figsize=(8, 6))
        
        values = list(results.keys())
        scores = list(results.values())
        
        ax.bar(range(len(values)), scores, color='steelblue')
        ax.set_xticks(range(len(values)))
        ax.set_xticklabels([str(v) for v in values])
        ax.set_xlabel(param_name, fontsize=12)
        ax.set_ylabel('Average Reward', fontsize=12)
        ax.set_title(title or f'Impact of {param_name}', fontsize=14)
        ax.grid(True, alpha=0.3, axis='y')
        
        # 添加数值标签
        for i, score in enumerate(scores):
            ax.text(i, score + 0.1, f'{score:.2f}', ha='center', fontsize=10)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150)
        
        if show:
            plt.show()
        
        return fig
    
    def save_training_summary(
        self,
        results: Dict[str, any],
        save_path: str = "training_summary.txt"
    ) -> None:
        """保存训练摘要"""
        with open(save_path, 'w') as f:
            f.write("=" * 50 + "\n")
            f.write("Training Summary\n")
            f.write("=" * 50 + "\n\n")
            
            for key, value in results.items():
                f.write(f"{key}: {value}\n")