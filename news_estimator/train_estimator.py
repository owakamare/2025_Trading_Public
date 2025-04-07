from .train_utils import prepare_training_data, train_model_for_each_stock
import joblib
import os
def main():
    # Step 1: Load and parse JSON file
    os.makedirs("models", exist_ok=True)
    filepath = "C:/Users/natha/Downloads/uchicago-trading-competition/full_market_log_2.jsonl"
    stock_training_data = prepare_training_data(filepath)

    # Step 2: Train a model per stock
    models = train_model_for_each_stock(stock_training_data)

    # Step 3: Save each trained model
    for stock, model in models.items():
        joblib.dump(model, f"models/{stock}_model.pkl")
        print(f"Saved model for {stock}")

if __name__ == "__main__":
    main()
