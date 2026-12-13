# 强化学习 RL

监督学习回答"这是什么"，强化学习回答"该怎么做"：智能体通过和环境交互、根据奖励信号，学会一个让长期累积回报最大的策略。

这条主线的组织原则：**每个单元解决上一个单元留下的一个局限**。从"环境规则完全已知"出发，依次去掉"已知模型"、"状态可数"、"有奖励函数"、"可以交互"这些假设，每去掉一个，就多一类算法。

## 学习大纲

### 阶段零 · 准备

| # | 单元 | 内容 | 状态 |
| --- | --- | --- | --- |
| 00 | 全景与术语 | RL 在解决什么问题；一张术语表：model-based / model-free、value-based / policy-based、prediction / control、planning / learning、on / off-policy、online / offline、exploration / exploitation、全观测 / 部分观测；概率与线性代数的最低要求（期望、条件概率、矩阵的特征值与范数） | ⬜ |

术语不单独写笔记，在后面各单元用到时解释。[01-mdp-and-dp/knowledge.md](01-mdp-and-dp/knowledge.md) 第 1.10 节有一张完整的术语表。

### 阶段一 · 基础：模型已知

| # | 单元 | 核心问题 | 关键概念 | 动手 | 状态 |
| --- | --- | --- | --- | --- | --- |
| 01 | [MDP 与动态规划](01-mdp-and-dp/) | 模型已知时，怎么算出最优策略？ | MDP、回报与折扣、状态价值与动作价值、Bellman 方程（闭式解与迭代解）、Bellman 最优方程、压缩映射定理、最优策略的存在性与确定性、值迭代、策略迭代、截断策略迭代、广义策略迭代 | GridWorld 上实现值迭代、策略迭代、截断策略迭代 | 🚧 |

讲义：[01-mdp-and-dp/knowledge.md](01-mdp-and-dp/knowledge.md)。

### 阶段二 · 无模型：只能采样

| # | 单元 | 核心问题 | 关键概念 | 动手 | 状态 |
| --- | --- | --- | --- | --- | --- |
| 02 | Monte Carlo 方法 | 不知道模型，怎么只靠采样估计价值？ | K 臂老虎机与探索-利用（greedy / ε-greedy / softmax / UCB）、用采样均值代替期望、首次访问与每次访问 MC、Exploring Starts、ε-greedy 策略下的 MC 控制、GPI 的采样版 | 先用 K 臂老虎机玩探索-利用；再在 GridWorld 上 MC Basic → Exploring Starts → ε-greedy | ⬜ |
| 03 | 随机近似与 SGD | "边采样边更新"为什么会收敛？ | 增量均值、Robbins-Monro 算法及其收敛条件、SGD 与 GD / mini-batch 的关系、步长的选择 | Robbins-Monro 求均值；对比 GD / SGD / mini-batch 的收敛轨迹 | ⬜ |
| 04 | 时序差分 TD | 不等回合结束，每一步就更新，行不行？ | TD(0) 与 bootstrapping、TD 误差、Sarsa、Expected Sarsa、n-step Sarsa、Q-learning、on-policy vs off-policy、重要性采样、DP / MC / TD 的统一视角 | Sarsa、n-step Sarsa、Q-learning；Cliff Walking 上对比 on / off-policy | ⬜ |

第 03 单元是全线最容易被跳过、也最不该跳过的一个：TD 和 Q-learning 的更新式看起来像拍脑袋，其实都是 Robbins-Monro 算法在解 Bellman 方程。跳过它，后面只能背公式。

### 阶段三 · 函数近似：状态太多

| # | 单元 | 核心问题 | 关键概念 | 动手 | 状态 |
| --- | --- | --- | --- | --- | --- |
| 05 | 值函数近似与 DQN | 表格存不下，用函数拟合价值 | 目标函数与状态分布、TD-linear、半梯度、致命三要素、Sarsa / Q-learning with FA、DQN（经验回放、目标网络）、Double / Dueling / PER / n-step、Distributional RL、Rainbow | 线性 TD → DQN（CartPole）→ Double / Dueling / PER / n-step；Distributional 和 Rainbow 选读 | ⬜ |
| 06 | 策略梯度 | 能不能跳过价值，直接优化策略？ | 策略参数化、两种目标（平均价值 / 平均奖励）、策略梯度定理、REINFORCE、因果性、baseline 与方差、黑盒优化（CEM、有限差分）作对照 | REINFORCE，加 baseline 前后对比方差；用 CEM 做对照 | ⬜ |
| 07 | Actor-Critic | 策略梯度方差太大，怎么降？ | 用 critic 代替采样回报、QAC、Advantage AC、MC vs TD 的 critic、偏差-方差权衡、设计取舍 | QAC → A2C | ⬜ |

### 阶段四 · 现代深度 RL

| # | 单元 | 核心问题 | 关键概念 | 动手 | 状态 |
| --- | --- | --- | --- | --- | --- |
| 08 | 单调提升：TRPO 与 PPO | 策略更新一步迈太大就崩，怎么约束？ | 重要性采样的方差问题、性能差分引理、单调提升定理、KL 约束、自然梯度与共轭梯度、TRPO、PPO-clip、GAE | PPO + GAE（CartPole → 连续控制） | ⬜ |
| 09 | Off-policy 策略梯度 | 连续动作 + 复用旧样本，怎么兼得？ | off-policy AC 与重要性采样、Retrace、ACER、确定性策略梯度 DPG、DDPG、TD3 的三个修正、SAC 与最大熵 | DDPG → TD3 → SAC（Pendulum） | ⬜ |
| 10 | 模仿学习 | 有专家示范，没有奖励函数，怎么学？ | 行为克隆、协变量偏移、DAgger、三大难点（非马尔可夫、多模态、数据少）、goal-conditioned、逆强化学习简介 | BC 与 DAgger 对比 | ⬜ |

### 阶段五 · 拓展

| # | 单元 | 核心问题 | 关键概念 | 状态 |
| --- | --- | --- | --- | --- |
| 11 | Model-based RL | 能不能学一个模型，在想象里练？ | Dyna、模型误差的复合、MPC、MuZero、Dreamer 与世界模型 | ⬜ |
| 12 | 离线 RL | 不能交互、只有数据集，怎么学？ | 分布偏移与外推误差、CQL、IQL、Decision Transformer | ⬜ |
| 13 | 通往另外两条主线 | RL 在 LLM 和机器人里怎么用？ | RLHF（奖励模型 + PPO）、DPO、sim2real、域随机化 | ⬜ |

其他可选方向：探索（内在奖励、计数）、分层 RL、Meta-RL、多智能体、安全 RL、分布式训练。按需开单元。

第 10 单元（模仿学习）是通往具身智能主线的入口，第 13 单元的 RLHF 是通往 LLM 主线的入口。

## 依赖关系

```
00 全景与术语
 │
01 MDP 与动态规划
 │
 ├─► 02 Monte Carlo ──┐
 │                    ├─► 04 TD ─► 05 值函数近似 / DQN ─► 06 策略梯度 ─► 07 Actor-Critic ─┬─► 08 TRPO / PPO
 └─► 03 随机近似 ─────┘                                                                   └─► 09 DDPG / TD3 / SAC

10 模仿学习：学完 06 即可开始
11–13：学完 08、09 之后
```

## 每个单元怎么学

每个单元一个目录，一份讲义 `knowledge.md` 加代码：

1. **读讲义**：概念、公式、定理、证明要点、自测题。先通读建立框架，证明第一遍可以跳过
2. **自己推一遍**：合上讲义，把本单元的核心方程从定义推出来。推不出来的地方就是没懂的地方
3. **实现**：不看参考代码，从零写出算法并跑出结果。依赖尽量少，一条命令能跑
4. **做实验**：改参数、改环境，验证讲义里的结论，找反例
5. **写笔记**：实验结果、观察、踩过的坑和没想明白的问题，记在讲义的"实验与观察"一节

第 3、4、5 步是这个仓库存在的意义。

## 算法分类

```
                       强化学习
                          │
          ┌───────────────┴───────────────┐
      Model-free                      Model-based
          │                               │
   ┌──────┴──────┐                ┌───────┴───────┐
Value-based  Policy-based      模型已知          学习模型
 Q-learning   REINFORCE      动态规划(01)      Dyna / Dreamer
 DQN          TRPO / PPO                       MuZero
      └──┬──────┘
    Actor-Critic
    A2C / DDPG / TD3 / SAC
```

## 参考资料

这份大纲的编排参考了两个仓库：

- 赵世钰，[Mathematical Foundations of Reinforcement Learning](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning)：阶段一到阶段三的推导脉络和 grid world 例子来自这里
- 曾云辉，[Reinforcement_learning_tutorial](https://github.com/Yunhui1998/Reinforcement_learning_tutorial)：阶段四的单元划分和论文清单来自这里

其他：

- Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed.)，[官网免费](http://incompleteideas.net/book/the-book-2nd.html)
- Sergey Levine, UC Berkeley [CS285](https://rail.eecs.berkeley.edu/deeprlcourse/)，阶段四、五的课程
- [OpenAI Spinning Up](https://spinningup.openai.com/)，深度 RL 入门文档
- [CleanRL](https://github.com/vwxyzjn/cleanrl)，单文件算法实现，自己写完之后用来对答案
- [Gymnasium](https://gymnasium.farama.org/)，标准环境接口
