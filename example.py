import numpy as np
from hmm import HMM

def generate_sequence(hmm, length):
    """Generate a sequence of observations from an HMM."""
    state = np.random.choice(hmm.N, p=hmm.pi)
    sequence = []
    for _ in range(length):
        obs = np.random.choice(hmm.M, p=hmm.B[state])
        sequence.append(obs)
        state = np.random.choice(hmm.N, p=hmm.A[state])
    return sequence

def main():
    print("--- Baum-Welch HMM Example ---")
    np.random.seed(123)

    # 1. Define a 'True' HMM known structure
    # Two coins (states): 
    # State 0 (Biased to Heads=0): P(H)=0.9, P(T)=0.1
    # State 1 (Biased to Tails=1): P(H)=0.1, P(T)=0.9
    true_hmm = HMM(num_states=2, num_observations=2)
    
    # Overwrite random init with specific values
    true_hmm.pi = np.array([0.5, 0.5])
    
    # Transition: stay in state with 0.9, switch with 0.1
    true_hmm.A = np.array([[0.9, 0.1],
                           [0.1, 0.9]])
    
    # Emission: State 0 -> Obs 0 (0.9), State 1 -> Obs 1 (0.9)
    true_hmm.B = np.array([[0.9, 0.1],
                           [0.1, 0.9]])

    print("True HMM Transition (A):\n", true_hmm.A)
    print("True HMM Emission (B):\n", true_hmm.B)

    # 2. Generate Data
    seq_len = 500
    obs_seq = generate_sequence(true_hmm, seq_len)
    print(f"\nGenerated sequence of length {seq_len}.")
    print(f"First 20 obs: {obs_seq[:20]}")

    # 3. Initialize and Train a New HMM
    print("\nInitializing new random HMM...")
    my_hmm = HMM(num_states=2, num_observations=2, random_seed=999)
    
    # Check initial likelihood
    _, scales = my_hmm._forward(obs_seq)
    init_ll = -np.sum(np.log(scales))
    print(f"Initial Log Likelihood: {init_ll:.4f}")

    print("Training...")
    history = my_hmm.train(obs_seq, max_iter=50, tol=1e-4)

    print("Training Complete.")
    print(f"Final Log Likelihood: {history[-1]:.4f}")
    
    print("\nLearned HMM Transition (A):\n", my_hmm.A)
    print("Learned HMM Emission (B):\n", my_hmm.B)
    
    # Note: The learned states might be permuted (State 0 could be State 1)
    # But the values should be close to 0.9 and 0.1
    print("\nHistory of Log-Likelihoods (first 5 and last 5):")
    print(history[:5], "...", history[-5:])

if __name__ == "__main__":
    main()
