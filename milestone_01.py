import pandas as pd
from scipy.stats import skew, kurtosis
import os

# ============================================
# DATA LOADING & ERROR HANDLING
# ============================================
try:
    # Requirement: Load from data/ subdirectory
    df = pd.read_csv('data/finflow_users.csv')
except FileNotFoundError:
    # Requirement: Handle FileNotFoundError with clear message
    print("Error: The dataset 'finflow_users.csv' was not found in the 'data/' folder.")
    exit()

# ============================================
# PART 1: SAMPLE SPACES & BASIC PROBABILITY
# ============================================

# Sample space for premium_user as Python set
sample_space_premium = set(df['premium_user'].unique())

# P(premium_user = 1)
p_premium = (df['premium_user'] == 1).mean()

# P(score_views >= 5)
p_high_engagement = (df['score_views'] >= 5).mean()

# P(risk_profile = 'aggressive')
p_aggressive = (df['risk_profile'] == 'aggressive').mean()

# Joint probability P(score_views >= 5 AND premium_user = 1)
p_joint = ((df['score_views'] >= 5) & (df['premium_user'] == 1)).mean()

# ============================================
# PART 2: CONDITIONAL PROBABILITY & BAYES
# ============================================

# P(premium_user = 1 | score_views >= 3)
engaged_mask = df['score_views'] >= 3
p_premium_given_engaged = df[engaged_mask]['premium_user'].mean()

# P(score_views >= 3 | premium_user = 1)
premium_mask = df['premium_user'] == 1
p_engaged_given_premium = df[premium_mask]['score_views'].ge(3).mean()

# P(score_views >= 3)
p_engaged = (df['score_views'] >= 3).mean()

# Verify Bayes' theorem
bayes_check = (p_engaged_given_premium * p_premium) / p_engaged

# Calculate odds ratio showing how engagement affects conversion odds
odds_engaged = p_premium_given_engaged / (1 - p_premium_given_engaged)
odds_baseline = p_premium / (1 - p_premium)
odds_ratio = odds_engaged / odds_baseline

# ============================================
# PART 3: RANDOM VARIABLE CLASSIFICATION
# ============================================

# Requirement: Specify Type, Support, Distribution, and Justification
classifications = {
    'days_active': {
        'type': 'discrete',
        'support': 'integers {0, 1, ..., 7}',
        'distribution': 'Binomial',
        'justification': 'Represents the number of successes (days active) in a fixed number of trials (7 days).'
    },
    'score_views': {
        'type': 'discrete',
        'support': 'non-negative integers {0, 1, 2, ...}',
        'distribution': 'Poisson',
        'justification': 'Count of independent events (score views) over a fixed period.'
    },
    'session_minutes': {
        'type': 'continuous',
        'support': 'real numbers [0, inf)',
        'distribution': 'Log-Normal',
        'justification': 'Time duration is infinitely divisible and typically exhibits a right-skewed distribution.'
    },
    'risk_profile': {
        'type': 'categorical',
        'support': 'set of labels {conservative, balanced, aggressive}',
        'distribution': 'Multinomial',
        'justification': 'Represents multiple discrete categories with no inherent numerical order.'
    },
    'premium_user': {
        'type': 'binary',
        'support': '{0, 1}',
        'distribution': 'Bernoulli',
        'justification': 'A single trial with exactly two possible outcomes (Success/Failure).'
    }
}

# ============================================
# VALIDATION (Assertions)
# ============================================
assert 0 <= p_premium <= 1, "P(premium) must be between 0 and 1"
assert 0 <= p_high_engagement <= 1, "P(high engagement) must be between 0 and 1"
assert 0 <= p_aggressive <= 1, "P(aggressive) must be between 0 and 1"
assert 0 <= p_joint <= 1, "Joint probability must be between 0 and 1"
assert abs(p_premium_given_engaged - bayes_check) < 0.01, "Bayes' theorem verification failed"
assert odds_ratio > 0, "Odds ratio must be positive"
assert all(classifications[var]['type'] for var in classifications), "All variables must be classified"

# ============================================
# OUTPUT & BUSINESS INTERPRETATION
# ============================================

print("="*70)
print("PART 1: BASIC PROBABILITIES")
print("="*70)
print(f"P(premium user): {p_premium:.1%}")
print(f"  Interpretation: This is the baseline likelihood that a random user is a premium member.")
print(f"\nP(high engagement): {p_high_engagement:.1%}")
print(f"  Interpretation: This indicates the segment of users exhibiting top-tier engagement with score views.")
print(f"\nP(aggressive risk profile): {p_aggressive:.1%}")
print(f"  Interpretation: This represents the portion of our audience with a high appetite for investment risk.")
print(f"\nJoint probability (high engagement AND premium): {p_joint:.1%}")
print(f"  Interpretation: This represents our most valuable users who both engage highly and pay for the service.")

print("\n" + "="*70)
print("PART 2: CONDITIONAL PROBABILITY & BAYES")
print("="*70)
print(f"P(premium | engaged): {p_premium_given_engaged:.1%}")
print(f"P(engaged | premium): {p_engaged_given_premium:.1%}")
print(f"\nBayes' theorem verification: {bayes_check:.3f} approx {p_premium_given_engaged:.3f} OK")
print(f"\nOdds ratio: {odds_ratio:.2f}x")
print(f"  Interpretation: Engaged users have {odds_ratio:.2f}x higher odds of being premium; we should prioritize score view engagement in the UX.")

print("\n" + "="*70)
print("PART 3: VARIABLE CLASSIFICATION")
print("="*70)
print(f"{'Variable':<20} {'Type':<15} {'Distribution':<15} {'Support'}")
print("-"*70)
for var, props in classifications.items():
    print(f"{var:<20} {props['type']:<15} {props['distribution']:<15} {props['support']}")
print("="*70)

# Requirement: Explicit explanation for score_views vs session_minutes
print("\nQuestion: Why is score_views discrete but session_minutes continuous?")
print("   Answer: score_views is discrete because it represents countable events occurring in whole integers, while session_minutes is continuous as it measures time, which is infinitely divisible on a real-number scale.")