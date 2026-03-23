# Flappy Bird with Deep Reinforcement Learning

使用深度强化学习（DQN / Double DQN）训练AI代理玩Flappy Bird游戏。

## 📋 项目概述

这是一个SAMK大学强化学习课程的期末项目。项目使用PyTorch实现，基于Gymnasium兼容的Flappy Bird环境。

### 核心功能

- **DQN (Deep Q-Network)**: 标准深度Q学习算法
- **Double DQN**: 解决Q值过估计问题
- **超参数实验**: 系统性测试学习率、批量大小等的影响
- **可视化**: 训练曲线、GIF录制

## 📁 项目结构

```
flappy_bird/
├── config/
│   └── config.py          # 超参数配置
├── models/
│   └── network.py          # Q-Network定义
├── agents/
│   ├── base_agent.py      # 基类
│   ├── dqn_agent.py       # DQN智能体
│   └── double_dqn_agent.py # Double DQN智能体
├── utils/
│   ├── replay_buffer.py   # 经验回放
│   ├── visualizer.py      # 可视化工具
│   └── recorder.py        # GIF录制
├── train.py               # 训练主程序
├── run_experiments.py     # 超参数实验
└── main.py                # 入口
```

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 训练DQN

```bash
python main.py --mode train --algorithm dqn --episodes 500
```

### 3. 训练Double DQN

```bash
python main.py --mode train --algorithm double_dqn --episodes 500
```

### 4. 算法对比实验

```bash
python main.py --mode experiment --experiment comparison --episodes 300
```

### 5. 评估训练好的模型

```bash
python main.py --mode eval --model results/dqn/best_model_DQNAgent.pt
```

## ⚙️ 配置参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--lr` | 1e-3 | 学习率 |
| `--batch-size` | 64 | 批量大小 |
| `--episodes` | 500 | 训练episode数 |

## 📊 算法说明

### DQN

使用经验回放和目标网络来稳定训练：
- 目标Q值: `r + γ * max_a' Q_target(s', a')`

### Double DQN

解耦动作选择和评估，减少Q值过估计：
- 目标Q值: `r + γ * Q_target(s', argmax_a' Q_online(s', a'))`

## 🎯 成功标准

- 测试100轮平均分数 >= 5 pipes
- Double DQN的Q值估计 < DQN（验证过估计减少）

## 📝 许可

MIT License