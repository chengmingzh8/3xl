# 3xL — 3x Leveraged Long Learning

> 做多学习，三倍杠杆。

这是我的 AI 学习记录。名字借自三倍杠杆做多 ETF：长期持有（Long）、加杠杆（3x）、标的是学习本身（Learning）。

三倍杠杆在这里有两层意思：

1. **三条主线**：强化学习、大语言模型、具身智能。三者互相加杠杆——RL 是 LLM 后训练和机器人控制的共同底座，LLM 给具身智能提供常识和规划，具身智能反过来是 RL 和 LLM 最硬的试金石。
2. **三种学法**：读（论文 / 教材）、写（笔记，用自己的话讲一遍）、做（从零实现，跑出结果）。只读不做的知识会像杠杆 ETF 一样在震荡中损耗。

## 路线

| 主线 | 状态 | 内容 |
| --- | --- | --- |
| [强化学习 RL](rl/) | 进行中 | 从 MDP 到 Actor-Critic，再延伸到 PPO / SAC、模仿学习、离线 RL。见[学习大纲](rl/README.md) |
| 大语言模型 LLM | 计划中 | Transformer、预训练、微调、RLHF、Agent |
| 具身智能 Embodied AI | 计划中 | 模仿学习、sim2real、VLA、世界模型 |

## 每一章的结构

每章是一个目录，包含：

- `knowledge.md`：讲义。先讲直觉，再给公式和定理，最后是实验观察、练习、自测题和常见误区。
- 可运行的代码：尽量从零实现，依赖尽量少，一条命令能跑。

## 运行代码

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python rl/01-mdp-and-dp/gridworld.py
```

## 说明

笔记是学习过程的记录，不是教科书，难免有错。发现问题欢迎提 issue。
