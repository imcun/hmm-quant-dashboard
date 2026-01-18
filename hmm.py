import numpy as np

class HMM:
    def __init__(self, num_states, num_observations, random_seed=None):
        """
        Initialize the Hidden Markov Model with random parameters.

        Args:
            num_states (int): Number of hidden states.
            num_observations (int): Number of possible observation symbols.
            random_seed (int, optional): Seed for reproducibility.
        """
        if random_seed is not None:
            np.random.seed(random_seed)

        self.N = num_states
        self.M = num_observations

        # Initialize Transition Matrix A (N x N)
        # A[i][j] = P(state_t+1 = j | state_t = i)
        self.A = np.random.rand(self.N, self.N)
        self.A /= self.A.sum(axis=1, keepdims=True)

        # Initialize Emission Matrix B (N x M)
        # B[i][k] = P(obs_t = k | state_t = i)
        self.B = np.random.rand(self.N, self.M)
        self.B /= self.B.sum(axis=1, keepdims=True)

        # Initialize Initial State Distribution pi (N)
        # pi[i] = P(state_0 = i)
        self.pi = np.random.rand(self.N)
        self.pi /= self.pi.sum()

    def _forward(self, obs_seq):
        """
        Computes the forward probabilities with scaling.
        
        Args:
            obs_seq (list or np.array): Sequence of observations indices.
            
        Returns:
            alpha (np.array): Forward probabilities of shape (T, N).
            scales (np.array): Scaling factors of shape (T,).
        """
        T = len(obs_seq)
        alpha = np.zeros((T, self.N))
        scales = np.zeros(T)

        # Initialization
        alpha[0] = self.pi * self.B[:, obs_seq[0]]
        scales[0] = 1.0 / np.sum(alpha[0])
        alpha[0] *= scales[0]

        # Recursion
        for t in range(1, T):
            for j in range(self.N):
                alpha[t, j] = np.sum(alpha[t-1] * self.A[:, j]) * self.B[j, obs_seq[t]]
            
            scales[t] = 1.0 / np.sum(alpha[t])
            alpha[t] *= scales[t]

        return alpha, scales

    def _backward(self, obs_seq, scales):
        """
        Computes the backward probabilities with scaling.

        Args:
            obs_seq (list or np.array): Sequence of observed indices.
            scales (np.array): Scaling factors computed in forward pass.

        Returns:
            beta (np.array): Backward probabilities of shape (T, N).
        """
        T = len(obs_seq)
        beta = np.zeros((T, self.N))

        # Initialization
        beta[T-1] = 1.0 * scales[T-1]

        # Recursion
        for t in range(T-2, -1, -1):
            for i in range(self.N):
                beta[t, i] = np.sum(self.A[i, :] * self.B[:, obs_seq[t+1]] * beta[t+1, :])
            beta[t] *= scales[t]

        return beta

    def train(self, obs_seq, max_iter=100, tol=1e-4):
        """
        Trains the HMM parameters using the Baum-Welch algorithm (EM).

        Args:
            obs_seq (list or np.array): Sequence of observations.
            max_iter (int): Maximum number of iterations.
            tol (float): Tolerance for convergence (log likelihood).

        Returns:
            history (list): List of log likelihoods over iterations.
        """
        T = len(obs_seq)
        history = []
        old_log_likelihood = -np.inf

        for it in range(max_iter):
            # 1. Expectation Step (E-step)
            alpha, scales = self._forward(obs_seq)
            beta = self._backward(obs_seq, scales)

            # Compute current log likelihood
            # Log Likelihood = - sum(log(scale_factor))
            log_likelihood = -np.sum(np.log(scales))
            history.append(log_likelihood)

            if np.abs(log_likelihood - old_log_likelihood) < tol:
                break
            old_log_likelihood = log_likelihood

            # Compute gamma (P(state_t = i | O, model))
            # gamma[t, i]
            gamma = alpha * beta
            gamma /= np.sum(gamma, axis=1, keepdims=True)

            # Compute xi (P(state_t = i, state_t+1 = j | O, model))
            # xi[t, i, j]
            xi = np.zeros((T-1, self.N, self.N))
            for t in range(T-1):
                denominator = 0.0
                for i in range(self.N):
                    for j in range(self.N):
                        val = alpha[t, i] * self.A[i, j] * self.B[j, obs_seq[t+1]] * beta[t+1, j]
                        xi[t, i, j] = val
                        denominator += val
                xi[t] /= denominator

            # 2. Maximization Step (M-step)
            
            # Update Initial State Distribution (pi)
            self.pi = gamma[0]

            # Update Transition Matrix (A)
            sum_xi = np.sum(xi, axis=0) # Sum over time t=0 to T-2
            sum_gamma_subset = np.sum(gamma[:-1], axis=0) # Sum over t=0 to T-2
            # Add small epsilon to avoid division by zero
            self.A = sum_xi / (sum_gamma_subset[:, np.newaxis] + 1e-10)

            # Update Emission Matrix (B)
            # Numerator: sum over t where obs_t = k of gamma[t, i]
            # Denominator: sum over all t of gamma[t, i]
            sum_gamma_total = np.sum(gamma, axis=0) # Sum over t=0 to T-1
            
            for k in range(self.M):
                mask = (np.array(obs_seq) == k)
                self.B[:, k] = np.sum(gamma[mask], axis=0) / (sum_gamma_total + 1e-10)

        return history

    def predict(self, obs_seq):
        """
        Finds the most likely sequence of states utilizing the Viterbi algorithm.
        
        Args:
            obs_seq (list or np.array): Sequence of observations.
            
        Returns:
            path (list): Most likely sequence of hidden states.
        """
        T = len(obs_seq)
        
        # log_delta[t, i] = max_x1...xt-1 P(q1...qt=i, o1...ot)
        # We work in log space to avoid underflow
        log_delta = np.zeros((T, self.N))
        psi = np.zeros((T, self.N), dtype=int)
        
        # Initialization
        # Add small epsilon or handle log(0) explicitly
        with np.errstate(divide='ignore'):
            log_delta[0] = np.log(self.pi + 1e-10) + np.log(self.B[:, obs_seq[0]] + 1e-10)
            
            # Recursion
            log_A = np.log(self.A + 1e-10)
            log_B = np.log(self.B + 1e-10)

            for t in range(1, T):
                for j in range(self.N):
                    # For each state j at time t, find the best previous state i
                    # log(P(all to t-1, state t-1=i)) + log(P(trans i->j)) + log(P(obs t | j))
                    temp_probs = log_delta[t-1] + log_A[:, j]
                    psi[t, j] = np.argmax(temp_probs)
                    log_delta[t, j] = np.max(temp_probs) + log_B[j, obs_seq[t]]
        
        # Termination
        path = np.zeros(T, dtype=int)
        path[T-1] = np.argmax(log_delta[T-1])
        
        # Backtracking
        for t in range(T-2, -1, -1):
            path[t] = psi[t+1, path[t+1]]
            
        return path

    def predict_proba(self, obs_seq):
        """
        Computes the posterior probability of states for the last observation.
        
        Args:
            obs_seq (list or np.array): Sequence of observations.
            
        Returns:
            probs (np.array): Probability distribution over states for the last time step.
        """
        alpha, scales = self._forward(obs_seq)
        # Alpha is already scaled, so alpha[-1] sums to 1.
        return alpha[-1]

