"""GridWorld 上的动态规划：值迭代 (Value Iteration) 与策略迭代 (Policy Iteration)。

运行：
    python rl/01-mdp-and-dp/gridworld.py

只依赖 numpy。环境模型 P、R 完全已知，所以这里是"规划"而不是"学习"——
智能体不需要和环境交互，直接对着模型解 Bellman 方程。
"""

import numpy as np

# 动作：上、右、下、左（顺时针排列，方便算"垂直方向"）
ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]
ARROWS = "↑→↓←"


class GridWorld:
    """一个带终点和陷阱的格子世界。

    - 每走一步奖励 step_reward（负数 = 催促智能体尽快到终点）
    - 进入终点 / 陷阱得到对应奖励，回合结束
    - slip：打滑概率。以 slip 的概率，实际动作会偏向左右两侧之一（各 slip/2）
    - 撞墙则留在原地
    """

    def __init__(
        self,
        rows=4,
        cols=4,
        goal=(3, 3),
        traps=((1, 1), (2, 3)),
        step_reward=-1.0,
        goal_reward=10.0,
        trap_reward=-10.0,
        slip=0.0,
    ):
        self.rows, self.cols = rows, cols
        self.goal, self.traps = goal, set(traps)
        self.n_states = rows * cols
        self.n_actions = len(ACTIONS)

        # P[s, a, s'] = 转移概率；R[s, a] = 期望即时奖励
        self.P = np.zeros((self.n_states, self.n_actions, self.n_states))
        self.R = np.zeros((self.n_states, self.n_actions))

        for s in range(self.n_states):
            cell = self.cell(s)
            if self.is_terminal(cell):
                # 终止状态：吸收态，原地打转且奖励为 0，于是 V(终止) = 0
                self.P[s, :, s] = 1.0
                continue
            for a in range(self.n_actions):
                # (实际执行的动作, 概率)
                outcomes = [
                    (a, 1.0 - slip),
                    ((a - 1) % 4, slip / 2),
                    ((a + 1) % 4, slip / 2),
                ]
                for actual, prob in outcomes:
                    nxt = self._move(cell, actual)
                    self.P[s, a, self.index(nxt)] += prob
                    self.R[s, a] += prob * self._reward(nxt, step_reward, goal_reward, trap_reward)

    def cell(self, s):
        return divmod(s, self.cols)

    def index(self, cell):
        return cell[0] * self.cols + cell[1]

    def is_terminal(self, cell):
        return cell == self.goal or cell in self.traps

    def _move(self, cell, a):
        r, c = cell[0] + ACTIONS[a][0], cell[1] + ACTIONS[a][1]
        if 0 <= r < self.rows and 0 <= c < self.cols:
            return (r, c)
        return cell  # 撞墙

    def _reward(self, nxt, step_reward, goal_reward, trap_reward):
        if nxt == self.goal:
            return goal_reward
        if nxt in self.traps:
            return trap_reward
        return step_reward

    def render(self, V, policy):
        """打印状态价值表和策略箭头图。"""
        print(np.round(V.reshape(self.rows, self.cols), 2))
        for r in range(self.rows):
            row = []
            for c in range(self.cols):
                if (r, c) == self.goal:
                    row.append("G")
                elif (r, c) in self.traps:
                    row.append("X")
                else:
                    row.append(ARROWS[policy[self.index((r, c))]])
            print(" ".join(row))


def q_from_v(env, V, gamma):
    """一步前瞻：Q(s,a) = R(s,a) + γ Σ_s' P(s'|s,a) V(s')"""
    return env.R + gamma * env.P @ V


def value_iteration(env, gamma=0.9, tol=1e-8):
    """值迭代：反复套用 Bellman 最优算子  V ← max_a Q(s,a)，直到不动点。"""
    V = np.zeros(env.n_states)
    for sweep in range(1, 10_000):
        V_new = q_from_v(env, V, gamma).max(axis=1)
        if np.abs(V_new - V).max() < tol:
            V = V_new
            break
        V = V_new
    return V, q_from_v(env, V, gamma).argmax(axis=1), sweep


def policy_iteration(env, gamma=0.9):
    """策略迭代：策略评估（解线性方程组）↔ 策略改进（对 Q 取贪心），交替直到策略不变。"""
    states = np.arange(env.n_states)
    policy = np.zeros(env.n_states, dtype=int)
    for it in range(1, 1_000):
        # 评估：V = R_π + γ P_π V  ⇒  (I - γ P_π) V = R_π
        P_pi = env.P[states, policy]
        R_pi = env.R[states, policy]
        V = np.linalg.solve(np.eye(env.n_states) - gamma * P_pi, R_pi)
        # 改进
        new_policy = q_from_v(env, V, gamma).argmax(axis=1)
        if np.array_equal(new_policy, policy):
            break
        policy = new_policy
    return V, policy, it


if __name__ == "__main__":
    np.set_printoptions(suppress=True)
    for slip in (0.0, 0.4):
        env = GridWorld(slip=slip)
        V_vi, pi_vi, sweeps = value_iteration(env)
        V_pi, pi_pi, iters = policy_iteration(env)
        assert np.allclose(V_vi, V_pi, atol=1e-6), "两种算法应收敛到同一个 V*"

        print(f"\n=== slip = {slip} ===")
        print(f"值迭代 {sweeps} 轮收敛；策略迭代 {iters} 轮收敛；V* 一致 ✓")
        env.render(V_vi, pi_vi)
