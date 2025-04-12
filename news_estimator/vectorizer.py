# vectorizer.py
from transformers import AutoTokenizer, AutoModel
import torch
import numpy as np

class BertVectorizer:
    """
    This vectorizer uses FinBERT – a BERT model fine-tuned for financial sentiment –
    to extract embeddings from financial texts.
    """
    def __init__(self, model_name='ProsusAI/finbert', device=None):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def vectorize(self, texts):
        # Tokenize input texts with appropriate padding and truncation.
        inputs = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True)
        inputs = {key: val.to(self.device) for key, val in inputs.items()}

        # Get the model outputs without updating gradients.
        with torch.no_grad():
            outputs = self.model(**inputs)
        # Use the pooler_output as the representation (shape: (batch_size, hidden_dim)).
        vectors = outputs.pooler_output.cpu()

        # [ADDED DIAG] Because a single sample can produce a 0 std => nan in dof=1
        # We'll compute std with ddof=0 to avoid NaN
        mean_per_dim = vectors.mean(dim=0).numpy()
        std_per_dim = vectors.std(dim=0, unbiased=False).numpy()  # unbiased=False => ddof=0

        with open("diagnostics_log.txt", "a", encoding="utf-8") as diag_log:
            diag_log.write("=== FinBERT Vectorization Check ===\n")
            diag_log.write(f"Batch size: {vectors.shape[0]}\n")
            diag_log.write(f"Overall mean of means: {mean_per_dim.mean():.4f}\n")
            diag_log.write(f"Overall mean of stds: {std_per_dim.mean():.4f}\n")
            diag_log.write(f"Min std across dims: {std_per_dim.min():.4f}, Max std: {std_per_dim.max():.4f}\n\n")

        return vectors
