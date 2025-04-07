from collections import defaultdict
from sklearn.linear_model import Ridge
import numpy as np

class FairDeltaRegressor:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.models = {}
        self.fitted = set()

    def fit(self, X, y, stock):
        model = Ridge(alpha=self.alpha)
        model.fit(X, y)
        self.models[stock] = model
        self.fitted.add(stock)

        # Cause #5 logging: see if the model is basically intercept-only
        coefs = model.coef_
        intercept = model.intercept_

        with open("diagnostics_log.txt", "a", encoding="utf-8") as diag_log:
            diag_log.write(f"=== Ridge Fit for {stock} ===\n")
            diag_log.write(f"Intercept: {intercept:.4f}\n")
            # L2 norm of coefficients
            coef_norm = np.linalg.norm(coefs)
            diag_log.write(f"Coef L2 norm: {coef_norm:.4f}\n")
            diag_log.write(f"Sample of first 5 coefs: {coefs[:5]}\n\n")

    def predict(self, X, stock):
        if stock not in self.fitted:
            return np.zeros(X.shape[0])
        return self.models[stock].predict(X)

    def predict_single(self, vector, stock):
        return self.predict(vector.reshape(1, -1), stock)[0]
