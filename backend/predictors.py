import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .lstm_model import LSTMModel, load_tokenizer

ROBERTA_MAX_TOKENS = 256
GEMMA_MAX_TOKENS = 256
GEMMA_ID = "google/embeddinggemma-300m"
GEMMA_REVISION = "57c266a740f537b4dc058e1b0cda161fd15afa75"
# The training script's LabelEncoder fits these three string labels in sorted order.
LSTM_LABELS = ("mixed", "negative", "positive")


class ReviewTooLong(ValueError):
    def __init__(self, count: int, limit: int):
        self.count = count
        self.limit = limit
        super().__init__(f"The review has {count} tokens. The maximum is {limit}.")


def check_length(count: int, limit: int) -> None:
    if count > limit:
        raise ReviewTooLong(count, limit)


class RobertaPredictor:
    def __init__(self, model_dir: Path):
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_dir, local_files_only=True, use_safetensors=True
        ).eval()
        self.labels = tuple(
            self.model.config.id2label[index] for index in range(self.model.config.num_labels)
        )

    @torch.inference_mode()
    def predict(self, text: str) -> dict[str, float]:
        inputs = self.tokenizer(
            text, add_special_tokens=True, truncation=False, verbose=False, return_tensors="pt"
        )
        check_length(inputs["input_ids"].shape[1], ROBERTA_MAX_TOKENS)
        scores = self.model(**inputs).logits[0].softmax(dim=-1).tolist()
        return dict(zip(self.labels, scores, strict=True))


class LstmPredictor:
    def __init__(self, model_dir: Path):
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.max_length = config["max_len"]
        self.tokenizer = load_tokenizer(model_dir / "tokenizer.pkl")
        self.model = LSTMModel(
            vocab_size=len(self.tokenizer) + 1,
            embed_dim=config["embed_dim"],
            hidden_dim=config["hidden_dim"],
            dropout_rate=config["dropout_rate"],
            num_classes=config["num_classes"],
        )
        self.model.load_state_dict(
            torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True)
        )
        self.model.eval()

    @torch.inference_mode()
    def predict(self, text: str) -> dict[str, float]:
        tokens = self.tokenizer(text)
        check_length(len(tokens), self.max_length)
        padded = tokens + [0] * (self.max_length - len(tokens))
        scores = self.model(torch.tensor([padded], dtype=torch.long))[0].exp().tolist()
        return dict(zip(LSTM_LABELS, scores, strict=True))


class XgboostPredictor:
    def __init__(self, model_dir: Path, gemma_dir: Path | None, token: str | None):
        from huggingface_hub import snapshot_download
        from sentence_transformers import SentenceTransformer
        from xgboost import Booster

        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.labels = tuple(config["id2label"][str(index)] for index in range(config["num_classes"]))
        self.booster = Booster(params={"nthread": 1})
        self.booster.load_model(model_dir / "xgboost_model.json")

        # Training used the Gemma checkpoint, although the XGBoost config names an older encoder.
        if gemma_dir is None:
            gemma_dir = Path(snapshot_download(
                GEMMA_ID,
                revision=GEMMA_REVISION,
                token=token,
                allow_patterns=["*.json", "*.model", "*.safetensors"],
                max_workers=3,
            ))
        self.encoder = SentenceTransformer(
            gemma_dir, device="cpu", local_files_only=True, model_kwargs={"dtype": "float32"}
        )
        self.encoder.max_seq_length = GEMMA_MAX_TOKENS
        if self.encoder.get_sentence_embedding_dimension() != self.booster.num_features():
            raise ValueError("EmbeddingGemma and XGBoost feature dimensions differ")

    def predict(self, text: str) -> dict[str, float]:
        prompt = self.encoder.prompts.get(self.encoder.default_prompt_name, "")
        tokens = self.encoder.tokenizer(
            prompt + text, add_special_tokens=True, truncation=False, verbose=False
        )["input_ids"]
        check_length(len(tokens), GEMMA_MAX_TOKENS)
        embeddings = self.encoder.encode(
            [text], convert_to_numpy=True, normalize_embeddings=False, show_progress_bar=False
        )
        scores = self.booster.inplace_predict(embeddings)[0].tolist()
        return dict(zip(self.labels, scores, strict=True))
