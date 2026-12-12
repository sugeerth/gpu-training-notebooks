"""pocketrl: reinforcement learning from zero to the 2026 frontier, small enough to read and fast enough for a CPU.

    bandits   one state: explore vs exploit (ε-greedy, UCB, Thompson, policy gradient)
    grid      grid worlds: value iteration, policy iteration, Monte Carlo, SARSA, Q-learning, Double Q
    deep      CartPole (numpy): DQN, REINFORCE, A2C, PPO
    llm       tiny language models + every LLM post-training recipe as composable bricks (GRPO, DAPO, GSPO, CISPO,
              SAPO, Dr. GRPO, RLOO, REINFORCE++, PPO, Clip-Cov, KL-Cov, forking tokens, Pass@k, QAE, OAPL, TTRL,
              curricula, async staleness, DPO/KTO/SimPO/ORPO, on-policy distillation)
    agentic   multi-step agents: GRPO vs GiGPO credit assignment
    cards     the family tree of methods with papers
    viz       one visual language for all of it
"""
__version__ = "0.1.0"

from . import agentic, bandits, cards, deep, grid, llm, viz  # noqa: F401
