"""
Baseline Model: Recurrent Neural Network (LSTM) with Word Embeddings for Sentiment Analysis

Core Idea: The sequence of words matters.

How it Works:
- Reads text word-by-word using pre-trained word embeddings (e.g., GloVe)
- LSTM "remembers" previous words to understand the context of later ones
- Processes text sequentially, capturing negations and context-dependent meaning

Key Features:
- Understands context and word order
- Captures sequential dependencies
- More complex than TF-IDF baseline
- Requires GPU for efficient training
"""

import sys
import os
from pathlib import Path
import argparse
import json
import pickle
import time
from datetime import datetime
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Add project root to Python path
current_file = Path(__file__).absolute()
project_root = current_file.parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report
from tqdm import tqdm

from backend.lstm_model import LSTMModel, SimpleTokenizer, load_tokenizer

# Import utilities
from model_phase.utilities import (
    load_dataset_from_hf,
    evaluate_classifier,
    print_feature_importance,
    setup_output_directory,
    init_wandb_if_available,
    log_to_wandb,
    finish_wandb,
    save_results_to_json,
    print_training_summary,
    upload_results_to_hf
)


# ====================================================
# Dataset Class
# ====================================================
class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, label_encoder, max_len=200):
        self.texts = texts
        self.labels = label_encoder.transform(labels)
        self.tokenizer = tokenizer
        self.max_len = max_len
        
        # Validate labels are in expected range
        self.num_classes = len(label_encoder.classes_)
        if self.labels.min() < 0 or self.labels.max() >= self.num_classes:
            raise ValueError(f"Labels must be in range [0, {self.num_classes-1}], but got range [{self.labels.min()}, {self.labels.max()}]")

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        tokens = self.tokenizer(self.texts[idx])
        tokens = tokens[:self.max_len]
        pad_len = self.max_len - len(tokens)
        tokens = tokens + [0] * pad_len  # pad with zeros
        
        # Ensure token indices are valid for vocab
        tokens = [min(max(0, t), len(self.tokenizer)) for t in tokens]
        
        return torch.tensor(tokens, dtype=torch.long), torch.tensor(self.labels[idx], dtype=torch.long)


class LSTMSentimentClassifier:
    """
    LSTM-based sentiment classifier following paper architecture.
    """
    
    def __init__(self, 
                 embed_dim=128,
                 hidden_dim=128,
                 learning_rate=1e-3,
                 batch_size=128,
                 epochs=5,
                 max_len=200,
                 vocab_size=73738,
                 dropout_rate=0.5,
                 fc_sizes=(64, 64, 16),
                 eval_steps=500,
                 save_steps=500,
                 random_state=42):
        """
        Initialize the LSTM classifier following paper specifications.
        
        Args:
            embed_dim: Embedding dimension (default: 128)
            hidden_dim: LSTM hidden dimension (128 per direction)
            learning_rate: Learning rate for Adam optimizer (default: 0.001)
            batch_size: Batch size for training (default: 128)
            epochs: Number of training epochs (default: 20)
            max_len: Maximum sequence length (200)
            vocab_size: Maximum vocabulary size (default: 73738)
            dropout_rate: Dropout rate (0.5)
            fc_sizes: Tuple of fully-connected layer sizes (64,64,16)
            random_state: Random seed for reproducibility
        """
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.max_len = max_len
        self.vocab_size = vocab_size
        self.dropout_rate = dropout_rate
        self.fc_sizes = tuple(fc_sizes)
        self.eval_steps = eval_steps
        self.save_steps = save_steps
        self.random_state = random_state
        
        # Set random seeds
        torch.manual_seed(random_state)
        np.random.seed(random_state)
        
        # Initialize components
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = SimpleTokenizer()
        self.label_encoder = LabelEncoder()
        self.model = None
        self.is_fitted = False
        
        print(f"✓ LSTM Classifier initialized (device: {self.device})")
        
    def fit(self, texts, labels, val_texts=None, val_labels=None, output_dir=None, use_wandb=False):
        """
        Train the LSTM model on text data.
        
        Args:
            texts: List of review texts
            labels: List of sentiment labels
            val_texts: Optional list of validation review texts
            output_dir: Directory to save checkpoints and model artifacts
            val_labels: Optional list of validation sentiment labels
            use_wandb: Whether to log metrics to wandb
        """
        self.output_dir = output_dir
        
        print("\n[1/4] Encoding labels...")
        y_encoded = self.label_encoder.fit_transform(labels)
        num_classes = len(self.label_encoder.classes_)
        print(f"  - Classes: {list(self.label_encoder.classes_)}")
        print(f"  - Encoded labels range: {y_encoded.min()} to {y_encoded.max()}")
        print(f"  - Number of classes: {num_classes}")
        
        print(f"\n[2/4] Building vocabulary...")
        self.tokenizer.build_vocab(texts, max_size=self.vocab_size)
        vocab_size = len(self.tokenizer) + 1  # +1 for padding token
        
        print(f"\n[3/4] Creating datasets and dataloaders...")
        dataset = TextDataset(texts, labels, self.tokenizer, self.label_encoder, self.max_len)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        print(f"  - Dataset size: {len(dataset)}")
        print(f"  - Batch size: {self.batch_size}")
        print(f"  - Number of batches: {len(dataloader)}")
        
        # Create validation dataloader if validation data provided
        val_dataloader = None
        if val_texts is not None and val_labels is not None:
            val_dataset = TextDataset(val_texts, val_labels, self.tokenizer, self.label_encoder, self.max_len)
            val_dataloader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)
            print(f"  - Validation dataset size: {len(val_dataset)}")
        
        print(f"\n[4/4] Training LSTM model...")
        print(f"  - Vocab size: {vocab_size}")
        print(f"  - Embed dim: {self.embed_dim}")
        print(f"  - Hidden dim: {self.hidden_dim}")
        print(f"  - Dropout rate: {self.dropout_rate}")
        print(f"  - FC sizes: {self.fc_sizes}")
        print(f"  - Epochs: {self.epochs}")
        print(f"  - Device: {self.device}")
        
        # Initialize model with new architecture
        self.model = LSTMModel(
            vocab_size=vocab_size,
            embed_dim=self.embed_dim, 
            hidden_dim=self.hidden_dim,
            dropout_rate=self.dropout_rate,
            num_classes=num_classes
        ).to(self.device)
        
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        
        # Use appropriate loss function based on number of classes
        if num_classes == 2:
            # Binary classification: use BCELoss (model outputs sigmoid)
            criterion = nn.BCEWithLogitsLoss()  # More numerically stable
            print(f"  - Using Binary Cross Entropy with Logits Loss for binary classification")
        else:
            # Multi-class: use NLLLoss (model outputs log_softmax)
            criterion = nn.NLLLoss() 
            print(f"  - Using Negative Log Likelihood Loss for {num_classes}-class classification")
        
        # Import wandb utilities
        from model_phase.utilities import log_to_wandb
        
        # Initialize checkpoint tracking
        best_val_f1 = -1
        best_checkpoint_path = None
        checkpoint_paths = []  # Keep track of all checkpoints
        global_step = 0
        
        # Training loop with step-based validation
        for epoch in range(1, self.epochs + 1):
            # Training phase
            total_loss = 0
            self.model.train()
            
            progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}/{self.epochs}")
            for batch_idx, (inputs, targets) in enumerate(progress_bar):
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(inputs)
                
                if num_classes == 2:
                    # For binary classification with BCEWithLogitsLoss
                    # Convert targets to float and ensure they're in [0, 1]
                    targets = targets.float().clamp(0, 1).unsqueeze(1)
                    loss = criterion(outputs, targets)
                else:
                    # For multi-class with NLLLoss, targets should be long integers
                    targets = targets.long().clamp(0, num_classes - 1)
                    loss = criterion(outputs, targets)
                
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                global_step += 1
                
                progress_bar.set_postfix({'loss': f'{loss.item():.4f}', 'step': global_step})
                
                # Log training loss every 100 steps
                if use_wandb and global_step % 100 == 0:
                    log_to_wandb({
                        'train/loss': loss.item(),
                        'train/step': global_step,
                        'train/epoch': epoch,
                    }, use_wandb=True)
                
                # Step-based validation
                if val_dataloader is not None and global_step % self.eval_steps == 0:
                    self.model.eval()
                    val_total_loss = 0
                    val_predictions = []
                    val_targets = []
                    
                    with torch.inference_mode():
                        for val_inputs, val_targets_batch in val_dataloader:
                            val_inputs = val_inputs.to(self.device)
                            val_targets_batch = val_targets_batch.to(self.device)
                            
                            val_outputs = self.model(val_inputs)
                            
                            if num_classes == 2:
                                targets_loss = val_targets_batch.float().clamp(0, 1).unsqueeze(1)
                                val_loss = criterion(val_outputs, targets_loss)
                                # Get predictions
                                probs = torch.sigmoid(val_outputs).squeeze()
                                preds = (probs > 0.5).long()
                                # Store predictions and targets
                                val_predictions.extend(preds.cpu().tolist())
                                val_targets.extend(val_targets_batch.cpu().tolist())
                            else:
                                targets_loss = val_targets_batch.long().clamp(0, num_classes - 1)
                                val_loss = criterion(val_outputs, targets_loss)
                                # Get predictions
                                preds = val_outputs.argmax(dim=1)
                                # Store predictions and targets
                                val_predictions.extend(preds.cpu().tolist())
                                val_targets.extend(val_targets_batch.cpu().tolist())
                            
                            val_total_loss += val_loss.item()
                    
                    val_loss_avg = val_total_loss / len(val_dataloader)
                    val_acc = accuracy_score(val_targets, val_predictions)
                    val_f1 = f1_score(val_targets, val_predictions, average='macro', zero_division=0)
                    
                    print(f"\n  Step {global_step}: Val Loss = {val_loss_avg:.4f}, Val Acc = {val_acc:.4f}, Val F1 = {val_f1:.4f}")
                    
                    # Log to wandb
                    if use_wandb:
                        log_to_wandb({
                            'val/loss': val_loss_avg,
                            'val/accuracy': val_acc,
                            'val/f1': val_f1,
                            'global_step': global_step,
                        }, use_wandb=True)
                    
                    # Save checkpoint if this is the best model so far
                    if val_f1 > best_val_f1:
                        best_val_f1 = val_f1
                        
                        # Save checkpoint
                        if self.output_dir is not None:
                            checkpoint_dir = Path(self.output_dir) / 'checkpoints'
                            checkpoint_dir.mkdir(parents=True, exist_ok=True)
                            
                            checkpoint_path = checkpoint_dir / f'checkpoint_step_{global_step}_f1_{val_f1:.4f}.pt'
                            torch.save({
                                'step': global_step,
                                'epoch': epoch,
                                'model_state_dict': self.model.state_dict(),
                                'optimizer_state_dict': optimizer.state_dict(),
                                'val_f1': val_f1,
                                'val_acc': val_acc,
                                'val_loss': val_loss_avg,
                            }, checkpoint_path)
                            
                            checkpoint_paths.append(checkpoint_path)
                            best_checkpoint_path = checkpoint_path
                            
                            # Keep only 2 best checkpoints
                            if len(checkpoint_paths) > 2:
                                # Remove oldest checkpoint
                                oldest_checkpoint = checkpoint_paths.pop(0)
                                if oldest_checkpoint.exists() and oldest_checkpoint != best_checkpoint_path:
                                    oldest_checkpoint.unlink()
                            
                            print(f"  ✓ Saved checkpoint: {checkpoint_path.name}")
                    
                    # Return to training mode
                    self.model.train()
            
            # End of epoch summary
            avg_train_loss = total_loss / len(dataloader)
            print(f"  Epoch {epoch} complete: Train Loss = {avg_train_loss:.4f}")
            
            # Log epoch metrics to wandb
            if use_wandb:
                log_to_wandb({
                    'train/loss_epoch_avg': avg_train_loss,
                    'global_step': global_step,
                }, use_wandb=True)
        
        # Load best checkpoint if available
        if best_checkpoint_path is not None and best_checkpoint_path.exists():
            print(f"\n✓ Loading best checkpoint: {best_checkpoint_path.name} (F1: {best_val_f1:.4f})")
            checkpoint = torch.load(best_checkpoint_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(checkpoint['model_state_dict'])
        
        self.is_fitted = True
        print("✓ Training complete!")
        
    def predict(self, texts):
        """
        Predict sentiment for new texts.
        
        Args:
            texts: List of review texts
            
        Returns:
            Predicted sentiment labels
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction!")
        
        dataset = TextDataset(texts, ['positive'] * len(texts), self.tokenizer, self.label_encoder, self.max_len)  # dummy labels
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)
        
        self.model.eval()
        predictions = []
        num_classes = len(self.label_encoder.classes_)
        
        with torch.inference_mode():
            for inputs, _ in dataloader:
                inputs = inputs.to(self.device)
                outputs = self.model(inputs)
                
                if num_classes == 2:
                    # Binary classification: apply sigmoid to logits and threshold at 0.5
                    probs = torch.sigmoid(outputs).squeeze().cpu().numpy()
                    preds = (probs > 0.5).astype(int)
                else:
                    # Multi-class: use argmax on log probabilities
                    preds = outputs.argmax(dim=1).cpu().numpy()
                    
                predictions.extend(preds)
        
        return self.label_encoder.inverse_transform(np.array(predictions))
    
    def predict_proba(self, texts):
        """
        Predict probability for each class.
        
        Args:
            texts: List of review texts
            
        Returns:
            Probability matrix (samples x classes)
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction!")
        
        dataset = TextDataset(texts, ['positive'] * len(texts), self.tokenizer, self.label_encoder, self.max_len)  # dummy labels
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)
        
        self.model.eval()
        probabilities = []
        num_classes = len(self.label_encoder.classes_)
        
        with torch.inference_mode():
            for inputs, _ in dataloader:
                inputs = inputs.to(self.device)
                outputs = self.model(inputs)
                
                if num_classes == 2:
                    # Binary classification: apply sigmoid to logits to get probabilities
                    pos_probs = torch.sigmoid(outputs).squeeze().cpu().numpy()
                    neg_probs = 1 - pos_probs
                    probs = np.column_stack([neg_probs, pos_probs])  # [negative, positive]
                else:
                    # Multi-class: convert log probabilities to probabilities
                    probs = torch.exp(outputs).cpu().numpy()  # exp of log_softmax gives probabilities
                    
                probabilities.extend(probs)
        
        return np.array(probabilities)
    
    def save(self, output_dir):
        """Save model, tokenizer, and label encoder."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model state dict
        torch.save(self.model.state_dict(), output_dir / 'model.pt')
        
        # Save tokenizer
        with open(output_dir / 'tokenizer.pkl', 'wb') as f:
            pickle.dump(self.tokenizer, f)
        
        # Save label encoder
        with open(output_dir / 'label_encoder.pkl', 'wb') as f:
            pickle.dump(self.label_encoder, f)
        
        # Save config
        config = {
            'embed_dim': self.embed_dim,
            'hidden_dim': self.hidden_dim,
            'learning_rate': self.learning_rate,
            'batch_size': self.batch_size,
            'epochs': self.epochs,
            'max_len': self.max_len,
            'vocab_size': self.vocab_size,
            'dropout_rate': self.dropout_rate,
            'fc_sizes': list(self.fc_sizes),
            'random_state': self.random_state,
            'num_classes': len(self.label_encoder.classes_)
        }
        with open(output_dir / 'config.json', 'w') as f:
            json.dump(config, f, indent=2)
        
        print(f"✓ Model saved to {output_dir}")
    
    @classmethod
    def load(cls, output_dir):
        """Load model from directory."""
        output_dir = Path(output_dir)
        
        with open(output_dir / 'config.json', 'r') as f:
            config = json.load(f)
        
        model = cls(**{k: v for k, v in config.items() if k != 'num_classes'})
        
        model.tokenizer = load_tokenizer(output_dir / 'tokenizer.pkl')
        
        with open(output_dir / 'label_encoder.pkl', 'rb') as f:
            model.label_encoder = pickle.load(f)
        
        # Reconstruct model architecture
        vocab_size = len(model.tokenizer) + 1
        # Get num_classes from saved config or infer from label_encoder
        num_classes = config.get('num_classes', len(model.label_encoder.classes_))
        model.model = LSTMModel(
            vocab_size=vocab_size,
            embed_dim=model.embed_dim,
            hidden_dim=model.hidden_dim,
            dropout_rate=model.dropout_rate,
            num_classes=num_classes
        ).to(model.device)
        
        # Load model weights
        model.model.load_state_dict(torch.load(output_dir / 'model.pt', map_location=model.device))
        model.is_fitted = True
        
        print(f"✓ Model loaded from {output_dir}")
        return model


def main(dataset_name, 
         embed_dim=128,
         hidden_dim=128,
         learning_rate=1e-3,
         batch_size=128,
         epochs=5,
         max_len=200,
         vocab_size=73738,
         dropout_rate=0.5,
         fc_sizes=(64,64,16),
         eval_steps=500,
         save_steps=500,
         subset=1.0,
         output_dir=None,
         use_wandb=False,
         n_jobs=None,
         upload_to_hf=True,
         hf_repo=None):
    """
    Main training and evaluation pipeline.
    
    Args:
        dataset_name: HuggingFace dataset name
        embed_dim: Embedding dimension (default: 128)
        hidden_dim: LSTM hidden dimension (128 per direction)
        learning_rate: Learning rate for Adam optimizer (default: 0.001)
        batch_size: Batch size for training (default: 128)
        epochs: Number of training epochs (default: 20)
        max_len: Maximum sequence length (200)
        vocab_size: Maximum vocabulary size (default: 73738)
        dropout_rate: Dropout rate (0.5)
        fc_sizes: Fully-connected layer sizes (64,64,16)
        subset: Fraction of data to use
        output_dir: Directory to save results
        use_wandb: Whether to use WandB for tracking
        n_jobs: Number of CPU cores to use (default: CPU count - 1)
        upload_to_hf: Whether to upload results to HuggingFace Hub
        hf_repo: HuggingFace repository name for results (default: auto-generated)
    """
    print("\n" + "="*60)
    print("LSTM + Word Embeddings Baseline")
    print("="*60)
    
    # Display device info
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cpu_count = torch.get_num_threads() if hasattr(torch, 'get_num_threads') else 1
    cores_to_use = max(1, cpu_count - 1) if n_jobs is None else n_jobs
    print(f"\nSystem Info:")
    print(f"  Device: {device}")
    if device == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name()}")
        print(f"  GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    if n_jobs is not None:
        print(f"  CPU cores to use: {cores_to_use}")
    
    # Setup output directory
    output_dir = setup_output_directory(output_dir, model_name="lstm_baseline")
    
    # Initialize WandB if requested
    wandb_initialized = init_wandb_if_available(
        project_name="game-review-sentiment",
        experiment_name=f"lstm_baseline_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        config={
            "model": "Bidirectional LSTM (Paper Architecture)",
            "embed_dim": embed_dim,
            "hidden_dim": hidden_dim,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "epochs": epochs,
            "max_len": max_len,
            "vocab_size": vocab_size,
            "dropout_rate": dropout_rate,
            "fc_sizes": fc_sizes,
            "subset": subset
        },
        use_wandb=use_wandb
    )
    
    # Load data
    train_data, val_data, test_data = load_dataset_from_hf(
        dataset_name, 
        subset_percentage=subset
    )
    
    # Initialize model
    print(f"\n{'='*60}")
    print("Initializing model")
    print(f"{'='*60}")
    model = LSTMSentimentClassifier(
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        learning_rate=learning_rate,
        batch_size=batch_size,
        epochs=epochs,
        max_len=max_len,
        vocab_size=vocab_size,
        dropout_rate=dropout_rate,
        fc_sizes=fc_sizes,
        eval_steps=eval_steps,
        save_steps=save_steps
    )
    
    # Train model
    print(f"\n{'='*60}")
    print("Training model")
    print(f"{'='*60}")
    train_start = time.time()
    model.fit(
        train_data['text'], 
        train_data['label'],
        val_texts=val_data['text'],
        val_labels=val_data['label'],
        output_dir=output_dir,
        use_wandb=wandb_initialized
    )
    train_time = time.time() - train_start
    
    print(f"\n✓ Training completed in {train_time:.2f}s")
    
    # Evaluate on validation set
    val_results = evaluate_classifier(
        model, val_data['text'], val_data['label'], "Validation",
        output_dir=output_dir
    )
    
    # Evaluate on test set
    test_results = evaluate_classifier(
        model, test_data['text'], test_data['label'], "Test",
        output_dir=output_dir
    )
    
    # Compile all results
    all_results = {
        'model_config': {
            'embed_dim': embed_dim,
            'hidden_dim': hidden_dim,
            'learning_rate': learning_rate,
            'batch_size': batch_size,
            'epochs': epochs,
            'max_len': max_len,
            'vocab_size': vocab_size,
            'dropout_rate': dropout_rate,
            'fc_sizes': fc_sizes,
            'subset': subset
        },
        'training_time': train_time,
        'dataset_info': {
            'train_size': len(train_data['text']),
            'val_size': len(val_data['text']),
            'test_size': len(test_data['text'])
        },
        'model_info': {
            'device': device,
            'vocab_size_actual': len(model.tokenizer),
            'total_parameters': sum(p.numel() for p in model.model.parameters()),
            'trainable_parameters': sum(p.numel() for p in model.model.parameters() if p.requires_grad)
        },
        **val_results,
        **test_results
    }
    
    # Save results and model
    save_results_to_json(all_results, output_dir / 'results.json')
    model.save(output_dir)
    
    # Log to WandB
    log_to_wandb(all_results, use_wandb=wandb_initialized)
    finish_wandb(use_wandb=wandb_initialized)
    
    # Print summary
    print_training_summary(all_results, output_dir)
    
    # Upload to HuggingFace if requested
    if upload_to_hf:
        upload_results_to_hf(
            results=all_results,
            output_dir=output_dir,
            model_name="wm-grsa-lstm-baseline",
            hf_repo_name=hf_repo
        )
    
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Train LSTM + Word Embeddings baseline for sentiment analysis'
    )
    parser.add_argument(
        '--dataset', 
        type=str, 
        default=os.getenv('HF_DATASET_NAME'),
        help='HuggingFace dataset name (default: from .env HF_DATASET_NAME)'
    )
    parser.add_argument(
        '--embed_dim',
        type=int,
        default=128,
        help='Word embedding dimension (default: 128)'
    )
    parser.add_argument(
        '--hidden_dim',
        type=int,
        default=128,
        help='LSTM hidden dimension (default: 128)'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=128,
        help='Batch size for training (default: 128)'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=5,
        help='Number of training epochs (default: 5)'
    )
    parser.add_argument(
        '--max_len',
        type=int,
        default=200,
        help='Maximum sequence length (default: 200)'
    )
    parser.add_argument(
        '--vocab_size',
        type=int,
        default=73738,
        help='Maximum vocabulary size (default: 73738)'
    )
    parser.add_argument(
        '--dropout_rate',
        type=float,
        default=0.5,
        help='Dropout rate (default: 0.5)'
    )
    parser.add_argument(
        '--eval_steps',
        type=int,
        default=500,
        help='Number of steps between evaluations (default: 500)'
    )
    parser.add_argument(
        '--save_steps',
        type=int,
        default=500,
        help='Number of steps between checkpoint saves (default: 500)'
    )
    parser.add_argument(
        '--n_jobs',
        type=int,
        default=None,
        help='Number of CPU cores to use (default: CPU count - 1, leaving 1 for orchestration)'
    )
    parser.add_argument(
        '--learning_rate',
        type=float,
        default=1e-3,
        help='Learning rate for Adam optimizer (default: 0.001)'
    )
    parser.add_argument(
        '--fc_sizes',
        type=str,
        default='64,64,16',
        help='Comma-separated fully-connected layer sizes, e.g. "64,64,16" (default)'
    )
    parser.add_argument(
        '--subset',
        type=float,
        default=1.0,
        help='Fraction of training data to use (0 to 1, default: 1.0)'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default=None,
        help='Output directory for results (default: auto-generated)'
    )
    parser.add_argument(
        '--use_wandb',
        action='store_true',
        help='Use WandB for experiment tracking'
    )
    parser.add_argument(
        '--upload_to_hf',
        action='store_true',
        default=True,
        help='Upload results to HuggingFace Hub (default: True)'
    )
    parser.add_argument(
        '--no_upload',
        action='store_true',
        help='Skip uploading results to HuggingFace Hub'
    )
    parser.add_argument(
        '--hf_repo',
        type=str,
        default=None,
        help='HuggingFace repository name for results (default: auto-generated from username)'
    )
    
    args = parser.parse_args()
    
    # Validate dataset name
    if not args.dataset:
        parser.error("--dataset is required (or set HF_DATASET_NAME in .env)")
    
    # Determine upload setting
    upload_to_hf = args.upload_to_hf and not args.no_upload
    
    # parse fc_sizes string into tuple of ints
    fc_sizes_parsed = tuple(int(x) for x in args.fc_sizes.split(',')) if hasattr(args, 'fc_sizes') and args.fc_sizes else (64,64,16)

    main(
        dataset_name=args.dataset,
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        epochs=args.epochs,
        max_len=args.max_len,
        vocab_size=args.vocab_size,
        dropout_rate=args.dropout_rate,
        fc_sizes=fc_sizes_parsed,
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        subset=args.subset,
        output_dir=args.output_dir,
        use_wandb=args.use_wandb,
        n_jobs=args.n_jobs,
        upload_to_hf=upload_to_hf,
        hf_repo=args.hf_repo
    )
