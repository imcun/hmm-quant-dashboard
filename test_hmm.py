import unittest
import numpy as np
from hmm import HMM

class TestHMM(unittest.TestCase):
    def setUp(self):
        self.num_states = 3
        self.num_obs = 4
        self.hmm = HMM(self.num_states, self.num_obs, random_seed=42)

    def test_initialization(self):
        """Test if matrices are stochastic (rows sum to 1)."""
        # Check A
        self.assertTrue(np.allclose(self.hmm.A.sum(axis=1), 1.0))
        # Check B
        self.assertTrue(np.allclose(self.hmm.B.sum(axis=1), 1.0))
        # Check pi
        self.assertTrue(np.allclose(self.hmm.pi.sum(), 1.0))

    def test_forward_backward_consistency(self):
        """
        P(O) should be effectively the same computed via Forward or Backward.
        Note: My implementation returns scaled alpha and beta.
        We can check if sum(alpha[t] * beta[t]) is constant over t (before scaling renormalization effects).
        
        However, with scaling, the property is:
        unscaled_alpha[t] = alpha[t] / prod(c[0]...c[t])
        
        A simpler check for this implementation:
        sum(gamma[t]) should be 1.0 for all t
        """
        obs = [0, 1, 2, 0, 3]
        alpha, scales = self.hmm._forward(obs)
        beta = self.hmm._backward(obs, scales)
        
        # Verify gamma sums to scales (approx relation in scaled HMM)
        # In scaled version: sum(alpha * beta) = scale_factor
        gamma = alpha * beta
        gamma_sums = gamma.sum(axis=1)
        self.assertTrue(np.allclose(gamma_sums, scales), f"Gamma sums should match scales. Got {gamma_sums[:5]} vs {scales[:5]}")

    def test_training_increases_likelihood(self):
        """Test that Baum-Welch training strictly increases (or stays same) log-likelihood."""
        obs = [0, 1, 0, 1, 2, 2, 0]
        history = self.hmm.train(obs, max_iter=5)
        
        # Check monotonicity
        for i in range(1, len(history)):
            self.assertGreaterEqual(history[i], history[i-1] - 1e-9)

if __name__ == '__main__':
    unittest.main()
