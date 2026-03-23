# Flappy Bird RL 项目实施计划

> 基于演讲稿 `预演讲/speech_script.md` 制定

---

## 📁 项目结构

```
flappy_bird/
├── config/
│   └── config.py          # 超参数配置
├── env/
│   └── wrapper.py         # 环境封装
├── models/
│   ├── dqn.py             # DQN 模型
│   ├── double_dqn.py       # Double DQN 模型
│   └── network.py          # 共享网络架构
├── agents/
│   ├── base_agent.py      # 基类
│   ├── dqn_agent.py       # DQN 智能体
│   └── double_dqn_agent.py # Double DQN 智能体
├── utils/
│   ├── replay_buffer.py   # 经验回放缓冲区
│   ├── epsilon_schedules.py # epsilon衰减策略
│   └── visualizer.py      # 可视化工具
├── train.py               # 训练主程序
├── evaluate.py            # 评估脚本
├── run_experiments.py     # 超参数实验
└── main.py                # 主入口
```

---

## 🎯 核心模块设计

### 1. 环境配置 (config/config.py)

| 参数 | 候选值 | 说明 |
|------|--------|------|
| learning_rate | 1e-3, 5e-4, 1e-4 | 学习率 |
| batch_size | 32, 64, 128 | 批量大小 |
| replay_buffer_size | 10K, 50K, 100K | 回放缓冲区大小 |
| target_update_freq | 100, 500, 1000 | 目标网络更新频率 |
| epsilon_start | 1.0 | 初始探索率 |
| epsilon_end | 0.01 | 最终探索率 |
| gamma | 0.99 | 折扣因子 |

### 2. 网络架构 (models/network.py)

```python
# 三层全连接网络
QNetwork:
  - FC(输入, 128) → ReLU
  - FC(128, 128) → ReLU  
  - FC(128, 128) → ReLU
  - FC(128, 2) → 输出Q值
```

### 3. DQN vs Double DQN 核心差异

```mermaid
graph LR
    subgraph DQN
        A[选择最大Q] --> B[使用max操作]
        B --> C[过估计问题]
    end
    
    subgraph Double DQN
        D[在线网络选择动作] --> E[目标网络评估动作]
        E --> F[减少过估计]
    end
```

---

## 📋 实施步骤

### 阶段 1: 基础框架
- [ ] 创建项目目录结构
- [ ] 实现配置管理
- [ ] 实现经验回放缓冲区

### 阶段 2: 核心算法
- [ ] 实现 Q-Network
- [ ] 实现 DQN Agent (含目标网络、epsilon-greedy)
- [ ] 实现 Double DQN Agent (复用DQN逻辑，仅修改更新方式)

### 阶段 3: 训练与实验
- [ ] 实现训练循环
- [ ] 实现评估指标计算
- [ ] 实现超参数搜索框架

### 阶段 4: 可视化
- [ ] Loss 曲线绘制
- [ ] Reward 曲线绘制
- [ ] 训练过程 GIF 录制
- [ ] Q值估计对比图

### 阶段 5: 验证
- [ ] 目标分数: 100轮平均 >= 5分
- [ ] Double DQN Q值过估计 < DQN Q值过估计
- [ ] 生成最终模型 checkpoint

---

## 🧪 实验设计

### 实验 1: 算法对比
- DQN vs Double DQN (baseline超参数)

### 实验 2: 学习率影响
- 固定其他参数，变化学习率

### 实验 3: 批量大小影响
- 固定其他参数，变化批量大小

### 实验 4: 回放缓冲区大小影响
- 固定其他参数，变化缓冲区大小

### 实验 5: 目标网络更新频率
- 固定其他参数，变化更新频率

---

## ✅ 成功标准

| 指标 | 目标值 |
|------|--------|
| 测试得分 | 100轮平均 >= 5 pipes |
| Reward趋势 | 单调递增 |
| DDQN Q值 | < DQN Q值 (验证过估计减少) |
| 训练时间 | ~30分钟/轮实验 |

---

## 📦 依赖

```
torch>=2.0
gymnasium
flappy-bird-gymnasium
numpy
matplotlib
pygame (用于GIF录制)