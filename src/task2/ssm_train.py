import os, random, re, math, time, yaml, pickle
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from torch.optim import AdamW
from tqdm import tqdm
import wandb

# ── 1. SETUP & CONFIG ───────────────────────────────────────────
def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)

# ── 2. DATA PROCESSING (NWP) ────────────────────────────────────
PAD_TOKEN, UNK_TOKEN, MASK_TOKEN = "<PAD>", "<UNK>", "<MASK>"
PAD_IDX, UNK_IDX, MASK_IDX = 0, 1, 2

def tokenize_words(line: str) -> list[str]:
    line = line.strip()
    line = re.sub(r"([^\w'])", r" \1 ", line)
    line = line.lower()
    return [t for t in line.split() if t]

class Vocabulary:
    def __init__(self, min_freq=2, max_vocab_size=10000):
        self.min_freq = min_freq
        self.max_vocab_size = max_vocab_size
        self.token2idx = {PAD_TOKEN: PAD_IDX, UNK_TOKEN: UNK_IDX, MASK_TOKEN: MASK_IDX}
        self.idx2token = {v: k for k, v in self.token2idx.items()}

    def build(self, sentences):
        counter = Counter()
        for tokens in sentences:
            counter.update(tokens)
        sorted_words = sorted(counter.items(), key=lambda x: (-x[1], x[0]))
        added = 0
        for word, freq in sorted_words:
            if freq < self.min_freq: break
            if word in self.token2idx: continue
            if len(self.token2idx) >= self.max_vocab_size: break
            idx = len(self.token2idx)
            self.token2idx[word] = idx
            self.idx2token[idx] = word
            added += 1
        print(f"[Vocabulary] Built — size: {len(self.token2idx):,} (Capped at {self.max_vocab_size})")

    def encode(self, tokens):
        return [self.token2idx.get(t, UNK_IDX) for t in tokens]

    def decode(self, indices):
        return [self.idx2token.get(i, UNK_TOKEN) for i in indices]

    def __len__(self):
        return len(self.token2idx)

def build_vocabulary(plain_file, min_freq, max_vocab_size):
    sentences = []
    with open(plain_file, encoding="utf-8") as f:
        for line in f:
            tokens = tokenize_words(line)
            if tokens: sentences.append(tokens)
    vocab = Vocabulary(min_freq, max_vocab_size)
    vocab.build(sentences)
    return vocab

def make_windows(encoded_lines, max_seq_len):
    window_size = max_seq_len + 1
    windows = []
    for seq in encoded_lines:
        if len(seq) < 2: continue
        if len(seq) <= window_size:
            windows.append(seq)
        else:
            stride = max(1, max_seq_len // 2)
            for start in range(0, len(seq) - window_size + 1, stride):
                windows.append(seq[start : start + window_size])
    return windows

class NWPDataset(Dataset):
    def __init__(self, windows):
        self.samples = []
        for window in windows:
            if len(window) < 2: continue
            input_ids  = torch.tensor(window[:-1], dtype=torch.long)
            target_ids = torch.tensor(window[1:],  dtype=torch.long)
            self.samples.append((input_ids, target_ids))

    def __len__(self): return len(self.samples)
    def __getitem__(self, idx): return self.samples[idx]

def collate_nwp(batch):
    inputs, targets = zip(*batch)
    input_padded  = pad_sequence(inputs,  batch_first=True, padding_value=PAD_IDX)
    target_padded = pad_sequence(targets, batch_first=True, padding_value=PAD_IDX)
    return input_padded, target_padded


# ── 3. IMPROVED STATE SPACE MODEL ───────────────────────────────

class SinusoidalPositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for sequence position awareness."""
    def __init__(self, d_model, max_len=2048, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class GatedS4Layer(nn.Module):
    """Simplified gated S4 layer with single causal convolution."""
    def __init__(self, d_model, d_state=16, dropout=0.1):
        super().__init__()
        # Single causal depthwise convolution
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=d_state,
                              groups=d_model, padding=d_state - 1)

        # Gating mechanism
        self.gate_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """u: (batch, seq_len, d_model)"""
        seq_len = u.size(1)
        x = u.transpose(1, 2)  # (batch, d_model, seq_len)

        # Causal convolution (trim future tokens)
        conv_out = self.conv(x)[:, :, :seq_len].transpose(1, 2)

        # Gating: gate controls what info passes through
        gate = torch.sigmoid(self.gate_proj(u))
        out = self.out_proj(gate * self.act(conv_out))
        return self.drop(out)


class GLU_FFN(nn.Module):
    """Gated Linear Unit FFN (SwiGLU variant) — much better than standard FFN."""
    def __init__(self, d_model, expansion=4, dropout=0.1):
        super().__init__()
        d_inner = d_model * expansion
        self.w1 = nn.Linear(d_model, d_inner)
        self.w2 = nn.Linear(d_model, d_inner)  # gate
        self.w3 = nn.Linear(d_inner, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.w3(F.silu(self.w1(x)) * self.w2(x)))


class SSMBlock(nn.Module):
    """Pre-norm SSM block with gated S4 and SwiGLU FFN."""
    def __init__(self, d_model: int, state_dim: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.ssm = GatedS4Layer(d_model, state_dim, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = GLU_FFN(d_model, expansion=4, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-norm architecture (more stable training, better convergence)
        x = x + self.ssm(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class SSMModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        vocab_size = config["model"]["vocab_size_limit"]
        emb_dim = config["model"]["emb_dim"]
        d_model = config["model"]["hidden_dim"]
        dropout = config["model"]["dropout"]

        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_IDX)
        self.input_proj = nn.Linear(emb_dim, d_model) if emb_dim != d_model else nn.Identity()
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=2048, dropout=dropout)

        self.blocks = nn.ModuleList([
            SSMBlock(d_model, config["model"]["d_state"], dropout)
            for _ in range(config["model"]["num_layers"])
        ])
        self.norm = nn.LayerNorm(d_model)
        self.fc = nn.Linear(d_model, vocab_size)

        # Tie embedding weights with output projection for better generalization
        if emb_dim == d_model:
            self.fc.weight = self.embedding.weight

        self._init_weights()

    def _init_weights(self):
        """Careful weight initialization — don't overwrite embeddings."""
        for name, p in self.named_parameters():
            if 'embedding' in name:
                continue  # Don't touch padding idx
            if p.dim() > 1 and 'conv' not in name:
                nn.init.xavier_uniform_(p)
        # Ensure padding embedding stays zero
        with torch.no_grad():
            self.embedding.weight[PAD_IDX].zero_()

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.embedding(idx)
        x = self.input_proj(x)
        x = self.pos_enc(x)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        logits = self.fc(x)
        return logits


# ── 4. COSINE ANNEALING WITH WARMUP ───────────────────────────
class CosineWarmupScheduler:
    """Linear warmup followed by cosine annealing."""
    def __init__(self, optimizer, warmup_steps, total_steps, min_lr=1e-6):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        self.base_lrs = [pg["lr"] for pg in optimizer.param_groups]
        self.step_count = 0

    def step(self):
        self.step_count += 1
        if self.step_count <= self.warmup_steps:
            scale = self.step_count / max(self.warmup_steps, 1)
        else:
            progress = (self.step_count - self.warmup_steps) / max(self.total_steps - self.warmup_steps, 1)
            scale = max(self.min_lr / self.base_lrs[0], 0.5 * (1.0 + math.cos(math.pi * progress)))
        for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            pg["lr"] = base_lr * scale

    def get_lr(self):
        return [pg["lr"] for pg in self.optimizer.param_groups]


# ── 5. EVALUATION FUNCTION ─────────────────────────────────
@torch.no_grad()
def evaluate_model(model, dataloader, vocab, device, output_file=None):
    model.eval()
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
    total_loss, total_tokens = 0.0, 0

    all_inputs, all_preds, all_targets = [], [], []

    loop = tqdm(dataloader, desc="Evaluating", leave=False)
    for input_ids, target_ids in loop:
        input_ids, target_ids = input_ids.to(device), target_ids.to(device)
        logits = model(input_ids)
        B, T, V = logits.shape

        loss = loss_fn(logits.view(B * T, V), target_ids.view(B * T))
        non_pad = (target_ids != PAD_IDX).sum().item()
        total_loss += loss.item() * non_pad
        total_tokens += non_pad

        preds = torch.argmax(logits, dim=-1)

        if output_file is not None:
            all_inputs.extend(input_ids.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(target_ids.cpu().tolist())

    avg_loss = total_loss / max(total_tokens, 1)
    ppl = math.exp(min(avg_loss, 20))

    if output_file is not None:
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(f"TEST PPL: {ppl:.2f}\n")
            f.write("=" * 60 + "\n")

            # Write a sample of predictions (up to 100 to avoid giant text files)
            for idx, (inp, pred, tgt) in enumerate(zip(all_inputs[:100], all_preds[:100], all_targets[:100])):
                inp_clean = [i for i in inp if i != PAD_IDX]
                tgt_clean = [t for t, i in zip(tgt, inp) if i != PAD_IDX]
                pred_clean = [p for p, i in zip(pred, inp) if i != PAD_IDX]

                f.write(f"CONTEXT : {' '.join(vocab.decode(inp_clean))}\n")
                f.write(f"TARGET  : {' '.join(vocab.decode(tgt_clean))}\n")
                f.write(f"PRED    : {' '.join(vocab.decode(pred_clean))}\n")
                f.write("-" * 60 + "\n")

    return avg_loss, ppl


# ── 6. MAIN EXECUTION PIPELINE ─────────────────────────────────
def main(config_path, mode):
    def _resolve_path(local_path, hf_repo_id=None, hf_filename=None):
        import os
        if os.path.isfile(local_path): return local_path
        if hf_repo_id and hf_filename:
            print(f"Local file not found. Downloading {hf_filename} from HuggingFace ({hf_repo_id})...")
            try:
                from src.utils.hf_wandb import pull_from_hub
                return pull_from_hub(hf_repo_id, hf_filename, local_dir=os.path.dirname(local_path))
            except Exception as e:
                print(f"Failed to pull from HuggingFace: {e}")
        raise FileNotFoundError(f"Missing file {local_path}.")

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
        
    hf_repo = config.get("hf_repo_id") or config.get("training", {}).get("hf_repo_id") or config.get("wandb", {}).get("hf_repo_id")

    # 1. Set seed globally for strict deterministic splitting
    set_seed(config["dataset"].get("random_seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    plain_file = config["dataset"]["plain_file"]

    # 2. Build or Load Vocabulary
    if mode == "train" or mode == "both":
        vocab = build_vocabulary(plain_file, config["dataset"]["min_freq"], config["model"]["vocab_size_limit"])
    else:
        vocab_p = _resolve_path("outputs/models/ssm_vocab.pkl", hf_repo, "ssm_vocab.pkl")
        with open(vocab_p, "rb") as f:
            vocab = pickle.load(f)

    # 3. Read and Encode Data
    encoded_lines = []
    with open(plain_file, encoding="utf-8") as f:
        for line in f:
            tokens = tokenize_words(line)
            if tokens: encoded_lines.append(vocab.encode(tokens))

    windows = make_windows(encoded_lines, config["dataset"]["max_seq_len"])

    # 4. Shuffle ONCE strictly before any splits
    random.shuffle(windows)

    # 5. Create Strict Splits (Train 80%, Val 10%, Test 10%)
    n = len(windows)
    n_train = int(n * config["dataset"]["train_ratio"])
    n_val   = int(n * config["dataset"]["val_ratio"])

    train_windows = windows[:n_train]
    val_windows   = windows[n_train : n_train + n_val]
    test_windows  = windows[n_train + n_val:]

    # =========================================================
    # TRAINING PHASE
    # =========================================================
    if mode == "train" or mode == "both":
        os.makedirs("outputs/logs", exist_ok=True)
        os.makedirs("outputs/plots", exist_ok=True)
        os.makedirs("outputs/models", exist_ok=True)

        wandb.init(
            project=config["wandb"]["wandb_project"],
            name=config["wandb"]["wandb_run_name"],
            config=config,
            dir="outputs/logs"
        )

        train_loader = DataLoader(NWPDataset(train_windows), batch_size=config["training"]["batch_size"], shuffle=True, collate_fn=collate_nwp)
        val_loader   = DataLoader(NWPDataset(val_windows), batch_size=config["training"]["batch_size"], shuffle=False, collate_fn=collate_nwp)

        model = SSMModel(config).to(device)
        label_smoothing = config["training"].get("label_smoothing", 0.0)
        loss_fn = nn.CrossEntropyLoss(ignore_index=PAD_IDX, label_smoothing=label_smoothing)
        optimizer = AdamW(model.parameters(), lr=config["training"]["learning_rate"],
                          weight_decay=config["training"]["weight_decay"], betas=(0.9, 0.98))

        # Cosine annealing with warmup
        total_steps = len(train_loader) * config["training"]["num_epochs"]
        warmup_steps = config["training"].get("warmup_steps", 500)
        scheduler = CosineWarmupScheduler(optimizer, warmup_steps, total_steps)

        best_val_loss = float("inf")
        patience_count = 0
        train_ppls, val_ppls = [], []

        num_params = sum(p.numel() for p in model.parameters())
        print(f"\nTraining Improved SSM Model. Params: {num_params:,}")

        for epoch in range(1, config["training"]["num_epochs"] + 1):
            model.train()
            train_loss, total_tokens = 0.0, 0

            loop = tqdm(train_loader, desc=f"Epoch {epoch}/{config['training']['num_epochs']} [Train]")
            for input_ids, target_ids in loop:
                input_ids, target_ids = input_ids.to(device), target_ids.to(device)
                optimizer.zero_grad()
                logits = model(input_ids)
                B, T, V = logits.shape

                loss = loss_fn(logits.view(B * T, V), target_ids.view(B * T))
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), config["training"]["grad_clip"])
                optimizer.step()
                scheduler.step()

                non_pad = (target_ids != PAD_IDX).sum().item()
                train_loss += loss.item() * non_pad
                total_tokens += non_pad
                loop.set_postfix(loss=f"{loss.item():.4f}", lr=f"{scheduler.get_lr()[0]:.6f}")

            avg_train_loss = train_loss / max(total_tokens, 1)
            train_ppl = math.exp(min(avg_train_loss, 20))

            val_loss, val_ppl = evaluate_model(model, val_loader, vocab, device)

            train_ppls.append(train_ppl)
            val_ppls.append(val_ppl)

            print(f"Epoch {epoch:>2} | Train PPL {train_ppl:6.2f} | Val PPL {val_ppl:6.2f} | LR {scheduler.get_lr()[0]:.6f}")
            wandb.log({"train_loss": avg_train_loss, "train_ppl": train_ppl,
                        "val_loss": val_loss, "val_ppl": val_ppl,
                        "lr": scheduler.get_lr()[0]})

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_count = 0
                print(f"--> New best validation loss! Saving model to outputs/models/ssm_model.pt")
                import time
                for _ in range(5):
                    try:
                        torch.save(model.state_dict(), "outputs/models/ssm_model.pt")
                        break
                    except RuntimeError as e:
                        print(f"File locked by Windows, retrying in 1s... ({e})")
                        time.sleep(1)
                with open("outputs/models/ssm_vocab.pkl", "wb") as f:
                    pickle.dump(vocab, f)
            else:
                patience_count += 1
                if patience_count >= config["training"]["patience"]:
                    print(f"Early stopping at epoch {epoch}.")
                    break

        # Plotting Setup
        plt.figure(figsize=(8, 6))
        plt.plot(range(1, len(train_ppls) + 1), train_ppls, marker='o', linestyle='-', color='b', label='Train PPL')
        plt.plot(range(1, len(val_ppls) + 1), val_ppls, marker='s', linestyle='--', color='r', label='Validation PPL')
        plt.title('Task 2: SSM Training & Validation Perplexity')
        plt.xlabel('Epoch')
        plt.ylabel('Perplexity')
        plt.legend()
        plt.grid(True)
        plt.savefig('outputs/plots/task2_ssm_ppl.png')
        plt.close()
        print("Perplexity plot saved to outputs/plots/task2_ssm_ppl.png")
        
        hf_repo_id = config.get("hf_repo_id") or config.get("training", {}).get("hf_repo_id") or config.get("wandb", {}).get("hf_repo_id")
        if hf_repo_id:
            try:
                from src.utils.hf_wandb import push_to_hub
                print(f"Pushing best model and vocab to HuggingFace Hub: {hf_repo_id}")
                push_to_hub("outputs/models/ssm_model.pt", hf_repo_id)
                push_to_hub("outputs/models/ssm_vocab.pkl", hf_repo_id)
            except Exception as e:
                print(f"Failed to push to HuggingFace: {e}")
                
        wandb.finish()

    # =========================================================
    # EVALUATION PHASE
    # =========================================================
    if mode == "evaluate" or mode == "both":
        os.makedirs("outputs/results", exist_ok=True)

        test_loader = DataLoader(NWPDataset(test_windows), batch_size=config["training"]["batch_size"], shuffle=False, collate_fn=collate_nwp)

        model = SSMModel(config).to(device)
        model_p = _resolve_path("outputs/models/ssm_model.pt", hf_repo, "ssm_model.pt")
        model.load_state_dict(torch.load(model_p, map_location=device, weights_only=True))

        print(f"\nEvaluating SSM on completely unseen test set ({len(test_windows)} sequences)...")
        evaluate_model(
            model=model,
            dataloader=test_loader,
            vocab=vocab,
            device=device,
            output_file="outputs/results/task2_ssm.txt"
        )
        print("Evaluation complete. Results saved to outputs/results/task2_ssm.txt")

if __name__ == "__main__":
    import sys
    config_file = sys.argv[1] if len(sys.argv) > 1 else "ssm.yaml"
    mode_selection = sys.argv[2] if len(sys.argv) > 2 else "both"
    main(config_file, mode_selection)