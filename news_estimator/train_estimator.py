import os
import joblib

from .train_utils import prepare_training_data_from_files, train_model_for_each_stock

def main():
    # Ensure that the models directory exists.
    os.makedirs("models", exist_ok=True)

    print("[train_estimator.py] Starting training ...")

    # We now train only on one file:
    file_paths = [
        r"C:\Users\natha\Downloads\uchicago-trading-competition\full_market_log_1.jsonl"
    ]

    # Prepare training data from this single file
    stock_training_data = prepare_training_data_from_files(file_paths)

    # Train a model for each (stock, unstr_type) pair
    models = train_model_for_each_stock(stock_training_data)

    # Save each trained model
    for (stock, unstr_type), model in models.items():
        # We'll name them like "STOCK__UNSTR_model.pkl"
        fname = f"{stock}__{unstr_type}_model.pkl"
        model_path = os.path.join("models", fname)
        joblib.dump(model, model_path)
        print(f"[train_estimator.py] Saved model for {stock}/{unstr_type} at {model_path}")

    print("[train_estimator.py] Training complete.")

if __name__ == "__main__":
    main()
