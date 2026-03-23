"""
Flappy Bird RL Project - Main Entry Point

主程序入口，提供多种运行模式
"""

import os
import sys
import argparse

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.config import Config, ExperimentConfig
from agents.dqn_agent import DQNAgent
from agents.double_dqn_agent import DoubleDQNAgent
from train import Trainer, train_dqn, train_double_dqn
from run_experiments import ExperimentRunner, quick_experiment, full_experiment


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='Flappy Bird with Deep Reinforcement Learning',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # 训练 DQN
  python main.py --mode train --algorithm dqn
  
  # 训练 Double DQN
  python main.py --mode train --algorithm double_dqn
  
  # 算法对比实验
  python main.py --mode experiment --experiment comparison
  
  # 完整超参数搜索
  python main.py --mode experiment --experiment full
  
  # 评估训练好的模型
  python main.py --mode eval --model results/dqn/best_model_DQNAgent.pt
        """
    )
    
    parser.add_argument(
        '--mode',
        type=str,
        default='train',
        choices=['train', 'experiment', 'eval'],
        help='运行模式: train(训练), experiment(实验), eval(评估)'
    )
    
    parser.add_argument(
        '--algorithm',
        type=str,
        default='dqn',
        choices=['dqn', 'double_dqn'],
        help='算法选择'
    )
    
    parser.add_argument(
        '--experiment',
        type=str,
        default='comparison',
        choices=['comparison', 'full', 'quick'],
        help='实验类型'
    )
    
    parser.add_argument(
        '--episodes',
        type=int,
        default=500,
        help='训练episode数量'
    )
    
    parser.add_argument(
        '--model',
        type=str,
        default=None,
        help='模型路径（用于评估）'
    )
    
    parser.add_argument(
        '--results-dir',
        type=str,
        default='results',
        help='结果保存目录'
    )
    
    parser.add_argument(
        '--lr',
        type=float,
        default=None,
        help='学习率（覆盖默认配置）'
    )
    
    parser.add_argument(
        '--batch-size',
        type=int,
        default=None,
        help='批量大小（覆盖默认配置）'
    )
    
    args = parser.parse_args()
    
    # 根据模式运行
    if args.mode == 'train':
        train_mode(args)
    elif args.mode == 'experiment':
        experiment_mode(args)
    elif args.mode == 'eval':
        eval_mode(args)


def train_mode(args):
    """训练模式"""
    print("=" * 60)
    print(f"Training Mode: {args.algorithm.upper()}")
    print("=" * 60)
    
    # 创建配置
    config = Config()
    if args.lr:
        config.learning_rate = args.lr
    if args.batch_size:
        config.batch_size = args.batch_size
    
    print(f"Configuration:")
    print(f"  - Learning Rate: {config.learning_rate}")
    print(f"  - Batch Size: {config.batch_size}")
    print(f"  - Replay Buffer Size: {config.replay_buffer_size}")
    print(f"  - Target Update Frequency: {config.target_update_freq}")
    print(f"  - Episodes: {args.episodes}")
    print()
    
    # 创建智能体
    if args.algorithm == 'dqn':
        agent = DQNAgent(config)
        results_dir = os.path.join(args.results_dir, 'dqn')
    else:
        agent = DoubleDQNAgent(config)
        results_dir = os.path.join(args.results_dir, 'double_dqn')
    
    # 训练
    trainer = Trainer(agent, config, results_dir=results_dir)
    
    try:
        results = trainer.train(num_episodes=args.episodes)
        
        print("\n" + "=" * 60)
        print("Training Summary")
        print("=" * 60)
        print(f"Algorithm: {args.algorithm.upper()}")
        print(f"Total Episodes: {results['num_episodes']}")
        print(f"Total Steps: {results['total_steps']}")
        print(f"Best Eval Reward: {results['best_eval_reward']:.1f}")
        print(f"Final Avg Reward (last 100): {np.mean(results['episode_rewards'][-100:]):.1f}")
        print(f"Best Episode Reward: {max(results['episode_rewards']):.1f}")
        print(f"Model saved to: {results['best_model_path']}")
        
    finally:
        trainer.close()


def experiment_mode(args):
    """实验模式"""
    print("=" * 60)
    print(f"Experiment Mode: {args.experiment}")
    print("=" * 60)
    
    if args.experiment == 'quick':
        results = quick_experiment()
    elif args.experiment == 'comparison':
        runner = ExperimentRunner(results_dir='experiments/comparison')
        results = runner.run_algorithm_comparison(num_episodes=args.episodes)
    elif args.experiment == 'full':
        results = full_experiment()
    
    print("\n" + "=" * 60)
    print("Experiments completed!")
    print("=" * 60)


def eval_mode(args):
    """评估模式"""
    if not args.model or not os.path.exists(args.model):
        print(f"Error: Model file not found: {args.model}")
        return
    
    print("=" * 60)
    print("Evaluation Mode")
    print("=" * 60)
    
    config = Config()
    
    # 根据模型文件名判断算法类型
    if 'double' in args.model.lower():
        agent = DoubleDQNAgent(config)
        algo_name = 'Double DQN'
    else:
        agent = DQNAgent(config)
        algo_name = 'DQN'
    
    print(f"Loading model: {args.model}")
    agent.load(args.model)
    
    # 评估
    trainer = Trainer(agent, config, results_dir='eval_results')
    
    try:
        eval_reward = trainer.evaluate(n_episodes=100)
        
        print("\n" + "=" * 60)
        print("Evaluation Results")
        print("=" * 60)
        print(f"Algorithm: {algo_name}")
        print(f"Model: {args.model}")
        print(f"Average Score (100 episodes): {eval_reward:.1f}")
        print(f"Target: >= 5.0 pipes")
        print(f"Status: {'PASSED' if eval_reward >= 5.0 else 'NOT PASSED'}")
        
    finally:
        trainer.close()


if __name__ == "__main__":
    import numpy as np
    main()