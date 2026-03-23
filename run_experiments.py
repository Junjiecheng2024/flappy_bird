"""
Flappy Bird RL Project - Hyperparameter Experiment Module

超参数实验框架，用于系统性地测试不同超参数的影响
"""

import os
import time
import json
from typing import Dict, List, Tuple, Any
from itertools import product

import numpy as np

from config.config import Config, ExperimentConfig
from agents.dqn_agent import DQNAgent
from agents.double_dqn_agent import DoubleDQNAgent
from train import Trainer
from utils.visualizer import Visualizer


class ExperimentRunner:
    """
    实验运行器
    
    功能:
    - 运行算法对比实验 (DQN vs Double DQN)
    - 运行超参数敏感性实验
    - 保存和比较实验结果
    """
    
    def __init__(self, base_config: Config = None, results_dir: str = "experiments"):
        """
        Args:
            base_config: 基础配置
            results_dir: 实验结果保存目录
        """
        self.base_config = base_config or Config()
        self.results_dir = results_dir
        self.visualizer = Visualizer(save_dir=results_dir)
        
        os.makedirs(results_dir, exist_ok=True)
        
        # 实验结果存储
        self.experiment_results = {}
    
    def run_algorithm_comparison(
        self,
        num_episodes: int = 500,
        algorithms: List[str] = None
    ) -> Dict[str, Any]:
        """
        运行DQN vs Double DQN对比实验
        
        Args:
            num_episodes: 每个算法的训练episode数
            algorithms: 要比较的算法列表
            
        Returns:
            包含对比结果的字典
        """
        if algorithms is None:
            algorithms = ['DQN', 'Double DQN']
        
        print("=" * 60)
        print("Algorithm Comparison Experiment")
        print("=" * 60)
        
        results = {}
        
        for algo_name in algorithms:
            print(f"\n--- Training {algo_name} ---")
            
            # 创建智能体
            if algo_name == 'DQN':
                agent = DQNAgent(self.base_config)
            elif algo_name == 'Double DQN':
                agent = DoubleDQNAgent(self.base_config)
            else:
                raise ValueError(f"Unknown algorithm: {algo_name}")
            
            # 创建训练器
            algo_dir = os.path.join(self.results_dir, algo_name.lower().replace(' ', '_'))
            trainer = Trainer(agent, self.base_config, results_dir=algo_dir)
            
            try:
                # 训练
                start_time = time.time()
                train_results = trainer.train(num_episodes=num_episodes)
                training_time = time.time() - start_time
                
                # 保存结果
                results[algo_name] = {
                    'episode_rewards': train_results['episode_rewards'],
                    'eval_rewards': train_results['eval_rewards'],
                    'best_eval_reward': train_results['best_eval_reward'],
                    'training_time': training_time,
                }
                
                print(f"{algo_name} 训练完成! 用时: {training_time/60:.1f}分钟, "
                      f"最佳分数: {train_results['best_eval_reward']:.1f}")
                
            finally:
                trainer.close()
        
        # 绘制对比图
        self._plot_algorithm_comparison(results)
        
        # 保存结果
        self._save_experiment_results('algorithm_comparison', results)
        
        return results
    
    def run_hyperparameter_search(
        self,
        param_name: str,
        param_values: List[Any],
        algorithm: str = 'DQN',
        num_episodes: int = 300
    ) -> Dict[str, float]:
        """
        运行单个超参数的影响实验
        
        Args:
            param_name: 超参数名称
            param_values: 超参数候选值
            algorithm: 使用的基础算法
            num_episodes: 每个实验的episode数
            
        Returns:
            每个超参数值对应的平均分数
        """
        print("=" * 60)
        print(f"Hyperparameter Experiment: {param_name}")
        print("=" * 60)
        
        results = {}
        
        for value in param_values:
            print(f"\n--- Testing {param_name} = {value} ---")
            
            # 创建配置
            config = Config()
            setattr(config, param_name, value)
            
            # 创建智能体
            if algorithm == 'DQN':
                agent = DQNAgent(config)
            elif algorithm == 'Double DQN':
                agent = DoubleDQNAgent(config)
            else:
                raise ValueError(f"Unknown algorithm: {algorithm}")
            
            # 训练
            exp_dir = os.path.join(
                self.results_dir,
                f"hp_{param_name}_{value}"
            )
            trainer = Trainer(agent, config, results_dir=exp_dir)
            
            try:
                train_results = trainer.train(num_episodes=num_episodes)
                
                results[value] = {
                    'avg_reward': np.mean(train_results['episode_rewards'][-50:]),
                    'best_eval_reward': train_results['best_eval_reward'],
                    'final_eval_reward': train_results['eval_rewards'][-1] if train_results['eval_rewards'] else 0,
                }
                
                print(f"{param_name}={value}: 平均分数={results[value]['avg_reward']:.2f}, "
                      f"最佳评估分数={results[value]['best_eval_reward']:.1f}")
                
            finally:
                trainer.close()
        
        # 绘制超参数影响图
        self._plot_hyperparameter_impact(param_name, results)
        
        # 保存结果
        self._save_experiment_results(f'hp_{param_name}', results)
        
        return results
    
    def run_full_experiment_suite(
        self,
        num_episodes: int = 500
    ) -> Dict[str, Any]:
        """
        运行完整实验套件
        
        包括:
        1. DQN vs Double DQN 对比
        2. 学习率影响
        3. 批量大小影响
        4. 回放缓冲区大小影响
        5. 目标网络更新频率影响
        """
        print("=" * 60)
        print("Full Experiment Suite")
        print("=" * 60)
        
        all_results = {}
        
        # 1. 算法对比
        print("\n[1/5] Running algorithm comparison...")
        all_results['algorithm_comparison'] = self.run_algorithm_comparison(num_episodes)
        
        # 2. 学习率影响
        print("\n[2/5] Testing learning rate impact...")
        all_results['learning_rate'] = self.run_hyperparameter_search(
            'learning_rate',
            ExperimentConfig.LEARNING_RATES,
            num_episodes=num_episodes
        )
        
        # 3. 批量大小影响
        print("\n[3/5] Testing batch size impact...")
        all_results['batch_size'] = self.run_hyperparameter_search(
            'batch_size',
            ExperimentConfig.BATCH_SIZES,
            num_episodes=num_episodes
        )
        
        # 4. 回放缓冲区大小影响
        print("\n[4/5] Testing replay buffer size impact...")
        all_results['replay_buffer_size'] = self.run_hyperparameter_search(
            'replay_buffer_size',
            ExperimentConfig.REPLAY_BUFFER_SIZES,
            num_episodes=num_episodes
        )
        
        # 5. 目标网络更新频率影响
        print("\n[5/5] Testing target update frequency impact...")
        all_results['target_update_freq'] = self.run_hyperparameter_search(
            'target_update_freq',
            ExperimentConfig.TARGET_UPDATE_FREQS,
            num_episodes=num_episodes
        )
        
        # 保存所有结果
        self._save_experiment_results('full_suite', all_results)
        
        print("\n" + "=" * 60)
        print("All experiments completed!")
        print("=" * 60)
        
        return all_results
    
    def _plot_algorithm_comparison(self, results: Dict[str, Dict]) -> None:
        """绘制算法对比图"""
        formatted_results = {
            name: {'rewards': data['episode_rewards']}
            for name, data in results.items()
        }
        
        self.visualizer.plot_algorithm_comparison(
            formatted_results,
            metric='rewards',
            title='DQN vs Double DQN Comparison',
            save_path=os.path.join(self.results_dir, 'algorithm_comparison.png')
        )
    
    def _plot_hyperparameter_impact(
        self, 
        param_name: str, 
        results: Dict[str, Dict]
    ) -> None:
        """绘制超参数影响图"""
        # 转换为简单格式
        simple_results = {
            str(k): v['avg_reward'] 
            for k, v in results.items()
        }
        
        self.visualizer.plot_hyperparameter_impact(
            simple_results,
            param_name=param_name,
            save_path=os.path.join(self.results_dir, f'hp_{param_name}.png')
        )
    
    def _save_experiment_results(
        self, 
        experiment_name: str, 
        results: Dict
    ) -> None:
        """保存实验结果到JSON"""
        # 转换numpy数组为列表（JSON序列化）
        serializable_results = self._make_serializable(results)
        
        save_path = os.path.join(
            self.results_dir, 
            f'{experiment_name}_results.json'
        )
        
        with open(save_path, 'w') as f:
            json.dump(serializable_results, f, indent=2)
    
    def _make_serializable(self, obj):
        """递归地将numpy类型转换为Python原生类型"""
        if isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        else:
            return obj


def quick_experiment():
    """快速实验：训练DQN和Double DQN并对比"""
    runner = ExperimentRunner(results_dir="experiments/quick")
    
    # 简短训练用于验证代码正确性
    results = runner.run_algorithm_comparison(num_episodes=100)
    
    print("\n快速实验完成!")
    return results


def full_experiment():
    """完整实验：运行所有超参数实验"""
    runner = ExperimentRunner(results_dir="experiments/full")
    results = runner.run_full_experiment_suite(num_episodes=500)
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Run Flappy Bird RL Experiments')
    parser.add_argument('--mode', type=str, default='quick', 
                       choices=['quick', 'full'],
                       help='Experiment mode')
    args = parser.parse_args()
    
    if args.mode == 'quick':
        quick_experiment()
    else:
        full_experiment()