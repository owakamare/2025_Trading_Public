import numpy as np
import pandas as pd
from scipy.optimize import minimize
from numpy.linalg import svd
from sklearn.linear_model import Ridge
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
import matplotlib.pyplot as plt

# === Helpers ===
def normalize_weights(w):
    norm = np.sum(np.abs(w))
    return w / norm if norm > 1e-8 else np.ones_like(w) / len(w)

def load_data(file_path):
    return pd.read_csv(file_path)

def compute_tick_returns(df):
    return df.pct_change().dropna().reset_index(drop=True)

def sample_shrinkage_cov(returns, lambda_shrink=0.5):
    sample_cov = returns.cov().to_numpy()
    diag = np.diag(np.diag(sample_cov))
    shrink_cov = lambda_shrink * diag + (1 - lambda_shrink) * sample_cov
    return shrink_cov + 1e-6 * np.eye(len(shrink_cov))

# === Extended Strategy Implementations ===
def strategy_black_litterman_prior(returns, forecast, tau=0.05):
    cov = sample_shrinkage_cov(returns)
    pi = returns.mean().to_numpy()  # equilibrium return estimate
    omega = np.diag(np.full(len(forecast), 0.1))  # view uncertainty
    posterior_mean = np.linalg.inv(np.linalg.inv(tau * cov) + np.linalg.inv(omega)) @ (
        np.linalg.inv(tau * cov) @ pi + np.linalg.inv(omega) @ forecast)
    return normalize_weights(posterior_mean)

def strategy_forecast_adjusted_momentum(idx, returns, forecast, window=60):
    mom = returns.iloc[idx - window: idx].mean()
    adjusted_signal = mom + forecast
    return normalize_weights(np.clip(adjusted_signal, 0, None))

def strategy_regime_weighted_momentum(idx, returns, forecast, window=60):
    vol = returns.iloc[idx - window: idx].std()
    regime = np.where(vol < np.median(vol), 1, 0.5)  # low-vol = upweight
    signal = returns.iloc[idx - window: idx].mean() * regime + forecast
    return normalize_weights(np.clip(signal, 0, None))

def strategy_naive_pairs(idx, returns, window=90):
    X = returns.iloc[idx - window:idx].to_numpy()
    corr = np.corrcoef(X.T)
    pairs = np.unravel_index(np.argsort(-corr, axis=None), corr.shape)
    w = np.zeros(X.shape[1])
    for i, j in zip(*pairs):
        if i != j and corr[i, j] > 0.95:
            spread = X[:, i] - X[:, j]
            zscore = (spread[-1] - spread.mean()) / (spread.std() + 1e-6)
            if np.abs(zscore) > 1:
                w[i] = -np.sign(zscore)
                w[j] = np.sign(zscore)
                break
    return normalize_weights(w)

def strategy_forecast_corrected_ridge(idx, returns, forecast, window=90):
    X = returns.iloc[idx - window: idx].to_numpy()
    y = forecast
    try:
        model = Ridge(alpha=10.0, fit_intercept=False)
        model.fit(X, np.tile(y, (X.shape[0], 1)))
        return normalize_weights(model.coef_.mean(axis=0))
    except Exception as e:
        print(f"[Corrected Ridge @ {idx}] failed: {e}")
        return np.ones(X.shape[1]) / X.shape[1]

# === Strategy Implementations ===
def strategy_momentum(idx, returns, mom_window=10, vol_window=60):
    mom = returns.iloc[idx - mom_window: idx].mean()
    vol = returns.iloc[idx - vol_window: idx].std() + 1e-6
    signal = mom / vol
    signal = signal.where(signal > 0, 0).clip(0, 1)
    return normalize_weights(signal.to_numpy())

def strategy_risk_parity(idx, returns, window):
    window_data = returns.iloc[idx - window: idx]
    cov = sample_shrinkage_cov(window_data)
    n = cov.shape[0]

    def risk_contrib(w):
        port_var = w @ cov @ w
        port_sd = np.sqrt(port_var) + 1e-8
        mrc = cov @ w / port_sd
        risk = w * mrc
        target = port_sd / n
        return ((risk - target) ** 2).sum()

    cons = {'type': 'eq', 'fun': lambda w: w.sum() - 1}
    res = minimize(risk_contrib, np.ones(n) / n, bounds=[(0, 1)] * n, constraints=cons)

    print(f"[Risk Parity @ {idx}] success: {res.success}, fun: {res.fun:.6f}, message: {res.message}")
    return normalize_weights(res.x if res.success else np.log(1 / (np.std(window_data, axis=0) + 1e-6)))

def strategy_residual_momentum(idx, returns, window=30, num_components=1):
    X = returns.iloc[idx - window: idx].to_numpy()
    X -= X.mean(axis=0)
    try:
        _, _, Vt = svd(X, full_matrices=False)
        components = Vt[:num_components]
        proj = components.T @ components @ X.T
        residuals = X.T - proj
        signal = residuals.std(axis=1)
        return normalize_weights(signal)
    except Exception as e:
        print(f"[Residual Momentum @ {idx}] failed: {e}")
        return np.ones(X.shape[1]) / X.shape[1]

def strategy_ridge_portfolio(idx, returns, window):
    X = returns.iloc[idx - window: idx].to_numpy()  # shape: (window, n_assets)
    y = returns.iloc[idx].to_numpy()  # shape: (n_assets,)
    try:
        weights = []
        for i in range(X.shape[1]):
            Xi = X[:, i].reshape(-1, 1)  # (window, 1)
            yi = np.full((window,), y[i])  # (window,)
            model = Ridge(alpha=10.0, fit_intercept=False)
            model.fit(Xi, yi)
            weights.append(model.coef_[0])
        return normalize_weights(np.array(weights))
    except Exception as e:
        print(f"[Ridge Portfolio @ {idx}] failed: {e}")
        return np.ones(X.shape[1]) / X.shape[1]


def strategy_hrp(idx, returns, window):
    X = returns.iloc[idx - window: idx]
    cov = sample_shrinkage_cov(X)
    corr = np.corrcoef(X.T)
    dist = np.sqrt(0.5 * (1 - corr))
    dist = (dist + dist.T) / 2
    np.fill_diagonal(dist, 0.0)
    link = linkage(squareform(dist), method='single')

    def get_quasi_diag(link):
        sort_ix = pd.Series([link[-1, 0], link[-1, 1]])
        num_items = link.shape[0] + 1
        while sort_ix.max() >= num_items:
            sort_ix.index = range(0, sort_ix.shape[0]*2, 2)
            df0 = sort_ix[sort_ix >= num_items]
            i = df0.index
            j = (df0.values - num_items).astype(int)
            sort_ix[i] = link[j, 0]
            df1 = pd.Series(link[j, 1], index=i+1)
            sort_ix = pd.concat([sort_ix, df1]).sort_index()
            sort_ix.index = range(sort_ix.shape[0])
        return sort_ix.astype(int).tolist()

    def get_ivp(c):
        ivp = 1. / np.diag(c)
        return ivp / ivp.sum()

    def recursive_bipart(cov, sort_ix):
        w = pd.Series(1.0, index=sort_ix)
        clusters = [sort_ix]
        while clusters:
            cluster = clusters.pop(0)
            if len(cluster) <= 1: continue
            split = len(cluster) // 2
            c1, c2 = cluster[:split], cluster[split:]
            clusters += [c1, c2]
            var1 = get_ivp(cov[np.ix_(c1, c1)]).T @ cov[np.ix_(c1, c1)] @ get_ivp(cov[np.ix_(c1, c1)])
            var2 = get_ivp(cov[np.ix_(c2, c2)]).T @ cov[np.ix_(c2, c2)] @ get_ivp(cov[np.ix_(c2, c2)])
            alpha = 1 - var1 / (var1 + var2)
            w[c1] *= alpha
            w[c2] *= 1 - alpha
        return w

    sort_ix = get_quasi_diag(link)
    weights = recursive_bipart(cov, sort_ix)
    return normalize_weights(weights.reindex(range(cov.shape[0])).fillna(0).to_numpy())

def main():
    df = load_data("Case2.csv")
    returns = compute_tick_returns(df)
    TRAIN_TICKS = 1040 * 30
    WINDOW = 30 * 30
    start = TRAIN_TICKS + WINDOW
    if start >= len(returns): raise ValueError("Insufficient test data.")

    strategies = {k: [] for k in [
        "Momentum", "RiskParity", "Residual", "Ridge", "HRP", "Combined",
        "BL", "ForecastMom", "RegimeMom", "Pairs", "ForecastRidge"
    ]}
    sharpe_history = {k: [] for k in strategies}

    forecast = np.ones(returns.shape[1]) * 0.01  # Dummy constant forecast for new methods

    for i in range(start, len(returns)):
        r_tick = returns.iloc[i].to_numpy()

        # Base strategies
        w_mom = strategy_momentum(i, returns)
        w_rp = strategy_risk_parity(i, returns, WINDOW)
        w_res = strategy_residual_momentum(i, returns)
        w_ridge = strategy_ridge_portfolio(i, returns, WINDOW)
        w_hrp = strategy_hrp(i, returns, WINDOW)

        # Advanced strategies
        w_bl = strategy_black_litterman_prior(returns.iloc[i - WINDOW: i], forecast)
        w_fm = strategy_forecast_adjusted_momentum(i, returns, forecast)
        w_rm = strategy_regime_weighted_momentum(i, returns, forecast)
        w_pairs = strategy_naive_pairs(i, returns)
        w_fridge = strategy_forecast_corrected_ridge(i, returns, forecast)

        if i % 500 == 0:
            print(f"[Tick {i}] Norms | mom: {np.linalg.norm(w_mom):.4f}, rp: {np.linalg.norm(w_rp):.4f}, res: {np.linalg.norm(w_res):.4f}")

        for name, w in zip(
            ["Momentum", "RiskParity", "Residual", "Ridge", "HRP"],
            [w_mom, w_rp, w_res, w_ridge, w_hrp]
        ):
            strategies[name].append(np.dot(w, r_tick))

        for name, w in zip(
            ["BL", "ForecastMom", "RegimeMom", "Pairs", "ForecastRidge"],
            [w_bl, w_fm, w_rm, w_pairs, w_fridge]
        ):
            strategies[name].append(np.dot(w, r_tick))

        trailing = 500
        sharpes = []
        for k in ["Momentum", "RiskParity", "Residual", "Ridge", "HRP"]:
            s = pd.Series(strategies[k][-trailing:])
            sr = s.mean() / (s.std() + 1e-6) if len(s) >= trailing else 1.0
            sharpes.append(sr)
            sharpe_history[k].append(sr)

        for k in ["BL", "ForecastMom", "RegimeMom", "Pairs", "ForecastRidge"]:
            s = pd.Series(strategies[k][-trailing:])
            sr = s.mean() / (s.std() + 1e-6) if len(s) >= trailing else 1.0
            sharpe_history[k].append(sr)

        strat_w = np.exp(sharpes)
        strat_w = strat_w / strat_w.sum()
        combined_w = sum(w * wgt for w, wgt in zip([w_mom, w_rp, w_res, w_ridge, w_hrp], strat_w))
        strategies["Combined"].append(np.dot(normalize_weights(combined_w), r_tick))

    annual_factor = 30 * 260
    print("\n=== Strategy Backtest Results ===")
    for k, series in strategies.items():
        s = pd.Series(series)
        sharpe = (s.mean() / (s.std() + 1e-8)) * np.sqrt(annual_factor)
        cum_return = np.cumprod(1 + s).iloc[-1] - 1
        print(f"{k:10s} | Sharpe: {sharpe:8.4f} | Cumulative Return: {cum_return * 100:8.2f}%")

    plt.figure(figsize=(12, 6))
    for k in sharpe_history:
        plt.plot(sharpe_history[k], label=k)
    plt.title("Trailing Sharpe Ratios Over Time")
    plt.xlabel("Time Index")
    plt.ylabel("Sharpe Ratio (Trailing 500)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
