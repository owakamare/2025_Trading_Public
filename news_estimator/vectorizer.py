from transformers import BertTokenizer, BertModel
import torch

class BertVectorizer:
    def __init__(self, model_name='bert-base-uncased', device=None):
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = BertModel.from_pretrained(model_name)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def vectorize(self, texts):
        inputs = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True)
        inputs = {key: val.to(self.device) for key, val in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
        vectors = outputs.pooler_output.cpu()  # shape: (batch_size, 768)

        # Cause #4 logging: check if embeddings are suspiciously identical
        mean_per_dim = vectors.mean(dim=-1).numpy()
        std_per_dim = vectors.std(dim=-1).numpy()
        with open("diagnostics_log.txt", "a", encoding="utf-8") as diag_log:
            diag_log.write("=== BERT Vectorization Check ===\n")
            diag_log.write(f"Batch size: {vectors.shape[0]}\n")
            diag_log.write(f"Overall mean of means: {mean_per_dim.mean():.4f}\n")
            diag_log.write(f"Overall mean of stds: {std_per_dim.mean():.4f}\n")
            diag_log.write(f"Min std across 768 dims: {std_per_dim.min():.4f}, Max std: {std_per_dim.max():.4f}\n\n")

        return vectors
