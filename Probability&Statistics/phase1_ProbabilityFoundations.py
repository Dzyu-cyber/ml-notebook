# ============================================================
# PHASE 1: PROBABILITY FOUNDATIONS
# ============================================================
import numpy as np

print("=" * 60)
print("1. SIMULATING CONDITIONAL PROBABILITY & INDEPENDENCE")
print("=" * 60)

# Simulate 100,000 iterations of throwing two independent fair coins
np.random.seed(42)
num_simulations = 100000

# Coin 1 and Coin 2: 0 for Tails, 1 for Heads
coin_1 = np.random.randint(0, 2, num_simulations)
coin_2 = np.random.randint(0, 2, num_simulations)

# Event A: Coin 1 lands on Heads (1)
prob_A = np.mean(coin_1 == 1)

# Event B: Coin 2 lands on Heads (1)
prob_B = np.mean(coin_2 == 1)

# Conditional Probability: P(A | B) = P(A and B) / P(B)
event_A_and_B = (coin_1 == 1) & (coin_2 == 1)
prob_A_and_B = np.mean(event_A_and_B)
conditional_P_A_given_B = prob_A_and_B / prob_B

print(f"P(Coin 1 is Heads)             : {prob_A:.4f}")
print(f"P(Coin 2 is Heads)             : {prob_B:.4f}")
print(f"P(Coin 1 Heads AND Coin 2 Heads): {prob_A_and_B:.4f}")
print(f"P(Coin 1 is Heads | Coin 2 is Heads): {conditional_P_A_given_B:.4f}")
print(f"Is P(A|B) close to P(A)? {np.isclose(conditional_P_A_given_B, prob_A, atol=0.01)} -> (Proves Independence)")


print("\n" + "=" * 60)
print("2. BAYES' THEOREM SPAM FILTER ENGINE")
print("=" * 60)

# Problem: Find the probability that an email is Spam given it contains the word "Winner".
# Goal: Compute P(Spam | Winner)

# Known Priors and Likelihoods:
# P(Spam) - 20% of all emails coming in are spam
p_spam = 0.20

# P(Ham) - 80% of all emails are normal (Ham)
p_ham = 0.80

# P(Winner | Spam) - 85% of spam emails use the word "Winner"
p_winner_given_spam = 0.85

# P(Winner | Ham) - Only 2% of normal emails use the word "Winner"
p_winner_given_ham = 0.02

# Step 1: Calculate total Evidence P(Winner) using Law of Total Probability
# P(Winner) = P(Winner|Spam)*P(Spam) + P(Winner|Ham)*P(Ham)
p_winner = (p_winner_given_spam * p_spam) + (p_winner_given_ham * p_ham)

# Step 2: Apply Bayes' Theorem Formula
p_spam_given_winner = (p_winner_given_spam * p_spam) / p_winner

print(f"Prior Probability of Spam P(Spam)            : {p_spam * 100}%")
print(f"Total Probability of receiving 'Winner' word : {p_winner * 100:.2f}%")
print(f"BAYESIAN POSTERIOR P(Spam | 'Winner')         : {p_spam_given_winner * 100:.2f}%")
print("\nConclusion: Even though the word 'Winner' sounds generic, if it appears,\n"
      "the math updates our certainty of spam from a baseline of 20% to a massive 91.4%! ")
print("=" * 60)