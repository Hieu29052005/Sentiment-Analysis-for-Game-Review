import pickle
from pathlib import Path

import torch
from torch import nn


class LSTMModel(nn.Module):
    """
    Revised LSTM Model Architecture requested by user:

    1. Embedding Layer:
       - vocab_size (provided)
       - embedding dim = 128 (trainable)

    2. Two stacked Bidirectional LSTM layers:
       - each LSTM has hidden_dim units per direction (128)
       - dropout between layers handled by LSTM dropout param

    3. Fully connected layers:
       - Dense(64, ReLU) -> Dropout
       - Dense(64, ReLU) -> Dropout
       - Dense(16, ReLU) -> Dropout

    4. Output: Dense(num_classes, Sigmoid/Softmax) for classification
    """
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=128, dropout_rate=0.5, num_classes=2):
        super().__init__()

        self.num_classes = num_classes

        # Embedding layer (trainable)
        self.embedding = nn.Embedding(vocab_size, embed_dim)

        # Two stacked bidirectional LSTM layers. Setting num_layers=2 and
        # bidirectional=True results in 2 layers with forward/backward directions.
        # dropout parameter applies between LSTM layers when num_layers > 1.
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout_rate
        )

        # Dropout used between dense layers
        self.dropout = nn.Dropout(dropout_rate)

        # Fully connected classification head
        # The LSTM final hidden for bidirectional last layer will be hidden_dim * 2
        fc_in = hidden_dim * 2
        self.fc1 = nn.Linear(fc_in, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, 16)
        self.output = nn.Linear(16, num_classes)
        self.relu = nn.ReLU()

        # Use appropriate activation based on number of classes
        if num_classes == 2:
            # For binary classification, use no activation (raw logits for BCEWithLogitsLoss)
            self.final_activation = nn.Identity()
        else:
            self.final_activation = nn.LogSoftmax(dim=1)  # Use LogSoftmax for NLLLoss

    def forward(self, x):
        # x: [batch, seq_len]
        emb = self.embedding(x)  # [batch, seq_len, embed_dim]

        # LSTM output: lstm_out [batch, seq_len, hidden_dim * num_directions]
        # h_n: [num_layers * num_directions, batch, hidden_dim]
        lstm_out, (h_n, c_n) = self.lstm(emb)

        # Get the last layer's forward and backward hidden states and concatenate
        # For num_layers=2 and bidirectional=True:
        # h_n shape = (4, batch, hidden_dim) -> layers: [l0_f, l0_b, l1_f, l1_b]
        # We want the top layer (l1_f and l1_b) => indices -2 and -1
        forward_h = h_n[-2]
        backward_h = h_n[-1]
        hidden = torch.cat((forward_h, backward_h), dim=1)  # [batch, hidden_dim*2]

        # Fully connected head with dropout between layers
        x = self.fc1(hidden)
        x = self.relu(x)
        x = self.dropout(x)

        x = self.fc2(x)
        x = self.relu(x)
        x = self.dropout(x)

        x = self.fc3(x)
        x = self.relu(x)
        x = self.dropout(x)

        out = self.output(x)
        out = self.final_activation(out)
        return out

class SimpleTokenizer:
    def __init__(self, vocab=None):
        self.word2idx = vocab or {}
        self.idx2word = {i: w for w, i in self.word2idx.items()}

    def build_vocab(self, texts, max_size=20000):
        from collections import Counter
        counter = Counter()
        for text in texts:
            counter.update(text.lower().split())
        most_common = counter.most_common(max_size)
        self.word2idx = {w: i + 1 for i, (w, _) in enumerate(most_common)}  # 0 reserved for padding
        self.idx2word = {i: w for w, i in self.word2idx.items()}
        print(f"✓ Vocabulary built: {len(self.word2idx)} words")

    def __call__(self, text):
        return [self.word2idx.get(w, 0) for w in text.lower().split()]

    def __len__(self):
        return len(self.word2idx)


class TokenizerUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "SimpleTokenizer" and module in {
            "__main__", "model_phase.main_LSTM_baseline", SimpleTokenizer.__module__,
        }:
            return SimpleTokenizer
        raise pickle.UnpicklingError(f"Unsupported tokenizer type: {module}.{name}")


def load_tokenizer(path: Path) -> SimpleTokenizer:
    with path.open("rb") as artifact:
        return TokenizerUnpickler(artifact).load()
