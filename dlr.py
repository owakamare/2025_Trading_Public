import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.stats as stats; from scipy.stats import norm

class SignatureGrowthModel:
    def __init__(self, initial_signatures=5000, alpha=1.0630449594499, sigma=0.006):
        self.signatures = [initial_signatures]  # Observed data
        self.rounds_remaining = 49
        self.alpha = alpha  # Initial growth factor
        self.sigma = sigma  # Initial volatility
        self.goal = 100_000
        self.fair_prices_historic = []
    
    def v1_update_model(self, new_signature):
        """Update mean and variance as new data arrives."""
        if new_signature != self.signatures[0]:
            self.signatures.append(new_signature)
            self.rounds_remaining -= 1
        log_returns = np.diff(np.log(self.signatures))  # Log differences
        
        self.alpha = np.exp(np.mean(log_returns))  # Estimate alpha from mean log growth
        self.sigma = np.std(log_returns) if len(log_returns) > 1 else self.sigma  # Update sigma
        #print({new_signature_count})
    
    def v1_compute_fair_price(self, payoff=100):
        """
        Compute the fair price of DLR stock based on current signatures and rounds remaining.
        """
        mu = np.log(self.signatures[-1]) + self.rounds_remaining * (np.log(self.alpha) - 0.5 * self.sigma**2)
        std = np.sqrt(self.rounds_remaining) * self.sigma
        z = (np.log(self.goal) - mu) / std
        success_prob = 1 - norm.cdf(z)
        fair_price = payoff * success_prob
        self.fair_prices_historic.append(fair_price)
        return fair_price
    
    def v2_predict_signatures(self, steps=10, simulations=10_000):
        """Simulate future signature growth based on updated model.
        MIGHT NEED REVISION**Steps: How many future rounds we're simulating ahead
        """
        last_S = self.signatures[-1]
        predictions = np.zeros(simulations)
        
        for i in range(simulations):
            for _ in range(steps):
                last_S *= np.random.lognormal(np.log(self.alpha), self.sigma)
            predictions[i] = last_S
        
        return predictions

    def v2_estimate_success_probability(self, payoff=100):
        """Estimate probability of reaching goal."""
        new_signature_count = self.signatures[-1]
        success_prob_current = np.mean(np.array([self.v2_predict_signatures(new_signature_count, 0, 1)[0]]) >= self.goal)
        fair_price_current = success_prob_current * payoff

        predictions = self.v2_predict_signatures(new_signature_count)
        success_prob_future = np.mean(predictions >= self.goal)
        fair_price_future = success_prob_future * payoff
        self.fair_prices_historic[-1] = (self.fair_prices_historic[-1] + fair_price_future) / 2

        if len(self.fair_prices_historic) > 0:
            delta = fair_price_future - fair_price_current
            lambda_scale = np.std(self.fair_prices_historic) #how do i append actual data to this list
            confidence = np.tanh(delta / lambda_scale)
        else: 
            confidence = 0          

        print (f"V_2 Fair Price is {fair_price_future}, V_2 Confidence is {confidence}")
        return [fair_price_future, confidence]


# Example usage
# model = SignatureGrowthModel()
# new_data = [5200, 5400, 5600, 6000]  # Example new signatures over time

# for data in new_data:
#     model.update_model(data)

# goal = 10000
# prob = model.estimate_success_probability(goal)
# fair_price = model.calculate_fair_price()

# print(f"Updated Alpha: {model.alpha:.6f}, Updated Sigma: {model.sigma:.6f}")
# print(f"Probability of reaching {goal} signatures: {prob:.4%}")
# print(f"Fair price estimate: ${fair_price:.2f}")


# Simulation for demonstration
# def simulate_signature_growth(s0=5000, rounds=50, alpha=ALPHA, sigma=SIGMA, seed=42):
#     np.random.seed(seed)
#     signatures = [s0]
#     for _ in range(1, rounds):
#         noise = np.random.normal(0, sigma)
#         new_value = signatures[-1] * alpha * np.exp(noise)
#         signatures.append(new_value)
#     return signatures


# def plot_simulation(signatures):
#     rounds_total = len(signatures)
#     fair_prices = [compute_fair_price(sig, rounds_total - i) for i, sig in enumerate(signatures)]

#     fig, ax = plt.subplots(2, 1, figsize=(14, 8), sharex=True, dpi=150)
#     ax[0].plot(signatures, label='Signatures')
#     ax[0].axhline(SUCCESS_THRESHOLD, color='red', linestyle='--', label='Success Threshold')
#     ax[0].set_ylabel("Signature Count")
#     ax[0].legend()
#     ax[0].set_title("Signature Growth Over Time")

#     ax[1].plot(fair_prices, color='green', label='Fair Price')
#     ax[1].set_xlabel("Round")
#     ax[1].set_ylabel("Fair Price ($)")
#     ax[1].legend()
#     ax[1].set_title("DLR Fair Price Estimate Over Time")

#     plt.tight_layout()
#     plt.show()


# Real-time update from news data (CSV)
# def process_news_data(news_csv_path):
#     df = pd.read_csv(news_csv_path)
#     total_signatures = 5000
#     fair_prices = []
#     signature_history = [total_signatures]

#     for i, row in df.iterrows():
#         new_signatures = row['new_signatures']
#         total_signatures += new_signatures
#         rounds_remaining = len(df) - i - 1
#         fair_price = compute_fair_price(total_signatures, rounds_remaining)
#         fair_prices.append(fair_price)
#         signature_history.append(total_signatures)

#     return signature_history, fair_prices


# # Example usage
# if __name__ == '__main__':
#     # Simulate a signature growth process
#     simulated_signatures = simulate_signature_growth()
#     plot_simulation(simulated_signatures)

    # Uncomment the following to process actual CSV data:
    # signature_history, fair_prices = process_news_data("news_stream.csv")
    # plot_simulation(signature_history)
