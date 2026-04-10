import numpy as np


# 🔹 Helper functions
def softmax(x):
    exp_x = np.exp(x - np.max(x))
    return exp_x / np.sum(exp_x)


def relu(x):
    return np.maximum(0, x)


# 🔹 Actor-Critic (NumPy version)
class ActorCritic:
    def __init__(self, state_dim, action_dim):
        self.state_dim = state_dim
        self.action_dim = action_dim

        # Actor weights
        self.W1_a = np.random.randn(state_dim, 128) * 0.01
        self.W2_a = np.random.randn(128, action_dim) * 0.01

        # Critic weights
        self.W1_c = np.random.randn(state_dim, 128) * 0.01
        self.W2_c = np.random.randn(128, 1) * 0.01

    def actor(self, state):
        x = relu(np.dot(state, self.W1_a))
        logits = np.dot(x, self.W2_a)
        return softmax(logits)

    def critic(self, state):
        x = relu(np.dot(state, self.W1_c))
        return np.dot(x, self.W2_c)

    def act(self, state):
        probs = self.actor(state)

        action = np.random.choice(len(probs), p=probs)
        log_prob = np.log(probs[action] + 1e-10)

        return action, log_prob

    def evaluate(self, states, actions):
        logprobs = []
        values = []
        entropy = []

        for state, action in zip(states, actions):
            probs = self.actor(state)
            value = self.critic(state)

            logprobs.append(np.log(probs[action] + 1e-10))
            entropy.append(-np.sum(probs * np.log(probs + 1e-10)))
            values.append(value)

        return np.array(logprobs), np.array(values).flatten(), np.array(entropy)


# 🔹 PPO Agent (NumPy version)
class PPOAgent:
    def __init__(self, state_dim, action_dim, lr=0.0003, gamma=0.99, eps_clip=0.2):
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.lr = lr

        self.policy = ActorCritic(state_dim, action_dim)
        self.policy_old = ActorCritic(state_dim, action_dim)

        # copy weights
        self._copy_weights()

    def _copy_weights(self):
        self.policy_old.W1_a = self.policy.W1_a.copy()
        self.policy_old.W2_a = self.policy.W2_a.copy()
        self.policy_old.W1_c = self.policy.W1_c.copy()
        self.policy_old.W2_c = self.policy.W2_c.copy()

    def select_action(self, state, memory):
        action, logprob = self.policy_old.act(state)

        memory.states.append(state)
        memory.actions.append(action)
        memory.logprobs.append(logprob)

        return action

    def update(self, memory):
        rewards = []
        discounted = 0

        # 🔁 Discounted rewards
        for reward, done in zip(reversed(memory.rewards), reversed(memory.dones)):
            if done:
                discounted = 0
            discounted = reward + self.gamma * discounted
            rewards.insert(0, discounted)

        rewards = np.array(rewards)
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-5)

        old_states = np.array(memory.states)
        old_actions = np.array(memory.actions)
        old_logprobs = np.array(memory.logprobs)

        # 🔁 PPO update (simplified gradient step)
        for _ in range(2):
            logprobs, state_values, entropy = self.policy.evaluate(old_states, old_actions)

            ratios = np.exp(logprobs - old_logprobs)

            advantages = rewards - state_values

            surr1 = ratios * advantages
            surr2 = np.clip(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages

            loss = -np.minimum(surr1, surr2) + 0.5 * (state_values - rewards) ** 2

            # ⚠️ Simulated gradient descent (lightweight update)
            grad = np.mean(loss)

            # Update weights (very simple approximation)
            self.policy.W1_a -= self.lr * grad
            self.policy.W2_a -= self.lr * grad
            self.policy.W1_c -= self.lr * grad
            self.policy.W2_c -= self.lr * grad

        # sync old policy
        self._copy_weights()