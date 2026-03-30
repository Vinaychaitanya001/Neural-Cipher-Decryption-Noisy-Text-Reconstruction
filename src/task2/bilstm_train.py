import os, random, re, math, time, yaml, pickle
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
from tqdm import tqdm
import wandb

# ── 1. SETUP & CONFIG ───────────────────────────────────────────
def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)

# ── 2. DATA PROCESSING (MLM) ────────────────────────────────────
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
            if added >= self.max_vocab_size - len(self.token2idx): break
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
    """Slide a fixed window over encoded lines to create training samples."""
    windows = []
    for seq in encoded_lines:
        if len(seq) < 2: continue
        if len(seq) <= max_seq_len:
            windows.append(seq)
        else:
            stride = max(1, max_seq_len // 2)
            for start in range(0, len(seq) - max_seq_len + 1, stride):
                windows.append(seq[start : start + max_seq_len])
    return windows

class MLMDataset(Dataset):
    """Masked Language Modeling Dataset.
    Randomly masks ~mask_prob of tokens with <MASK>.
    Target = original token at masked positions, PAD_IDX elsewhere (ignored in loss).
    """
    def __init__(self, windows, mask_prob=0.15):
        self.samples = []
        for window in windows:
            if len(window) < 2: continue
            self.samples.append(torch.tensor(window, dtype=torch.long))
        self.mask_prob = mask_prob

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        original = self.samples[idx].clone()
        input_ids = original.clone()
        target_ids = torch.full_like(original, PAD_IDX)  # only masked positions have targets

        for i in range(len(original)):
            if original[i] == PAD_IDX:
                continue
            if random.random() < self.mask_prob:
                target_ids[i] = original[i]  # target = original token
                r = random.random()
                if r < 0.8:
                    input_ids[i] = MASK_IDX       # 80%: replace with <MASK>
                elif r < 0.9:
                    input_ids[i] = random.randint(3, max(3, len(input_ids) - 1))  # 10%: random token
                # else: 10% keep original (input_ids[i] stays the same)

        return input_ids, target_ids

def collate_mlm(batch):
    inputs, targets = zip(*batch)
    input_padded  = pad_sequence(inputs,  batch_first=True, padding_value=PAD_IDX)
    target_padded = pad_sequence(targets, batch_first=True, padding_value=PAD_IDX)
    return input_padded, target_padded


# ── 3. BIDIRECTIONAL LSTM (FROM SCRATCH) ────────────────────────
class LSTMCell(nn.Module):
    """Single LSTM cell implemented from scratch (no nn.LSTM / nn.LSTMCell)."""
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        # Weight matrices for all 4 gates: input, forget, cell, output
        self.W_ih = nn.Linear(input_dim, 4 * hidden_dim)
        self.W_hh = nn.Linear(hidden_dim, 4 * hidden_dim)

    def forward(self, x_t, h_prev, c_prev):
        """
        x_t:    (batch, input_dim)
        h_prev: (batch, hidden_dim)
        c_prev: (batch, hidden_dim)
        """
        gates = self.W_ih(x_t) + self.W_hh(h_prev)  # (batch, 4*hidden_dim)
        i_t, f_t, g_t, o_t = gates.chunk(4, dim=1)

        i_t = torch.sigmoid(i_t)   # input gate
        f_t = torch.sigmoid(f_t)   # forget gate
        g_t = torch.tanh(g_t)      # cell candidate
        o_t = torch.sigmoid(o_t)   # output gate

        c_next = f_t * c_prev + i_t * g_t
        h_next = o_t * torch.tanh(c_next)
        return h_next, c_next


class BiLSTMLayer(nn.Module):
    """One layer of bidirectional LSTM using custom LSTMCell."""
    def __init__(self, input_dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.fwd_cell = LSTMCell(input_dim, hidden_dim)
        self.bwd_cell = LSTMCell(input_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        x: (batch, seq_len, input_dim)
        Returns: (batch, seq_len, 2 * hidden_dim)
        """
        batch_size, seq_len, _ = x.shape
        device = x.device

        # Forward pass
        h_fwd = torch.zeros(batch_size, self.hidden_dim, device=device)
        c_fwd = torch.zeros(batch_size, self.hidden_dim, device=device)
        fwd_outputs = []
        for t in range(seq_len):
            h_fwd, c_fwd = self.fwd_cell(x[:, t, :], h_fwd, c_fwd)
            fwd_outputs.append(h_fwd)

        # Backward pass
        h_bwd = torch.zeros(batch_size, self.hidden_dim, device=device)
        c_bwd = torch.zeros(batch_size, self.hidden_dim, device=device)
        bwd_outputs = []
        for t in range(seq_len - 1, -1, -1):
            h_bwd, c_bwd = self.bwd_cell(x[:, t, :], h_bwd, c_bwd)
            bwd_outputs.append(h_bwd)
        bwd_outputs.reverse()  # align with forward order

        # Concatenate forward + backward
        fwd_out = torch.stack(fwd_outputs, dim=1)   # (batch, seq_len, hidden_dim)
        bwd_out = torch.stack(bwd_outputs, dim=1)    # (batch, seq_len, hidden_dim)
        out = torch.cat([fwd_out, bwd_out], dim=2)   # (batch, seq_len, 2*hidden_dim)
        out = self.dropout(out)
        return out


class BiLSTMModel(nn.Module):
    """Multi-layer Bidirectional LSTM for Masked Language Modeling."""
    def __init__(self, config):
        super().__init__()
        vocab_size = config["model"]["vocab_size_limit"]
        emb_dim    = config["model"]["emb_dim"]
        hidden_dim = config["model"]["hidden_dim"]
        num_layers = config["model"]["num_layers"]
        dropout    = config["model"]["dropout"]

        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_IDX)

        self.layers = nn.ModuleList()
        for i in range(num_layers):
            input_d = emb_dim if i == 0 else 2 * hidden_dim
            self.layers.append(BiLSTMLayer(input_d, hidden_dim, dropout))

        self.norm = nn.LayerNorm(2 * hidden_dim)
        self.fc = nn.Linear(2 * hidden_dim, vocab_size)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """
        idx: (batch, seq_len) - token indices with some replaced by MASK_IDX
        Returns: (batch, seq_len, vocab_size) - logits
        """
        x = self.embedding(idx)             # (batch, seq_len, emb_dim)
        for layer in self.layers:
            x = layer(x)                    # (batch, seq_len, 2*hidden_dim)
        x = self.norm(x)
        logits = self.fc(x)                  # (batch, seq_len, vocab_size)
        return logits


# ── 4. EVALUATION FUNCTION ─────────────────────────────────
@torch.no_grad()
def evaluate_model(model, dataloader, vocab, device, output_file=None):
    """Evaluate on MLM task. Only computes loss/PPL on masked positions."""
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

            # Write a sample of predictions (up to 100)
            for idx, (inp, pred, tgt) in enumerate(zip(all_inputs[:100], all_preds[:100], all_targets[:100])):
                # Find masked positions (where target != PAD)
                masked_positions = [i for i, t in enumerate(tgt) if t != PAD_IDX]
                if not masked_positions:
                    continue

                inp_tokens = vocab.decode([t for t in inp if t != PAD_IDX])
                f.write(f"CONTEXT : {' '.join(inp_tokens)}\n")

                for pos in masked_positions:
                    orig_word = vocab.decode([tgt[pos]])[0]
                    pred_word = vocab.decode([pred[pos]])[0]
                    f.write(f"  POS {pos:>3}: TARGET={orig_word:<15} PRED={pred_word}\n")
                f.write("-" * 60 + "\n")

    return avg_loss, ppl


# ── 5. MAIN EXECUTION PIPELINE ─────────────────────────────────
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

    # 1. Set seed
    set_seed(config["dataset"].get("random_seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    plain_file = config["dataset"]["plain_file"]
    mask_prob = config["dataset"].get("mask_prob", 0.15)

    # 2. Build or Load Vocabulary
    if mode == "train" or mode == "both":
        vocab = build_vocabulary(plain_file, config["dataset"]["min_freq"], config["model"]["vocab_size_limit"])
    else:
        vocab_p = _resolve_path("outputs/models/bilstm_vocab.pkl", hf_repo, "bilstm_vocab.pkl")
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

        train_loader = DataLoader(MLMDataset(train_windows, mask_prob), batch_size=config["training"]["batch_size"], shuffle=True, collate_fn=collate_mlm)
        val_loader   = DataLoader(MLMDataset(val_windows, mask_prob), batch_size=config["training"]["batch_size"], shuffle=False, collate_fn=collate_mlm)

        model = BiLSTMModel(config).to(device)
        loss_fn = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
        optimizer = Adam(model.parameters(), lr=config["training"]["learning_rate"], weight_decay=config["training"]["weight_decay"])
        scheduler = StepLR(optimizer, step_size=config["training"]["lr_step_size"], gamma=config["training"]["lr_gamma"])

        best_val_loss = float("inf")
        patience_count = 0
        train_ppls, val_ppls = [], []

        print(f"\nTraining BiLSTM MLM Model. Params: {sum(p.numel() for p in model.parameters()):,}")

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

                non_pad = (target_ids != PAD_IDX).sum().item()
                train_loss += loss.item() * non_pad
                total_tokens += non_pad
                loop.set_postfix(loss=f"{loss.item():.4f}")

            avg_train_loss = train_loss / max(total_tokens, 1)
            train_ppl = math.exp(min(avg_train_loss, 20))

            val_loss, val_ppl = evaluate_model(model, val_loader, vocab, device)
            scheduler.step()

            train_ppls.append(train_ppl)
            val_ppls.append(val_ppl)

            print(f"Epoch {epoch:>2} | Train PPL {train_ppl:6.2f} | Val PPL {val_ppl:6.2f}")
            wandb.log({"train_loss": avg_train_loss, "train_ppl": train_ppl, "val_loss": val_loss, "val_ppl": val_ppl})

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_count = 0
                print(f"--> New best validation loss! Saving model to outputs/models/bilstm_model.pt")
                import time
                for _ in range(5):
                    try:
                        torch.save(model.state_dict(), "outputs/models/bilstm_model.pt")
                        break
                    except RuntimeError as e:
                        print(f"File locked by Windows, retrying in 1s... ({e})")
                        time.sleep(1)
                with open("outputs/models/bilstm_vocab.pkl", "wb") as f:
                    pickle.dump(vocab, f)
            else:
                patience_count += 1
                if patience_count >= config["training"]["patience"]:
                    print(f"Early stopping at epoch {epoch}.")
                    break

        # Plotting
        plt.figure(figsize=(8, 6))
        plt.plot(range(1, len(train_ppls) + 1), train_ppls, marker='o', linestyle='-', color='b', label='Train PPL')
        plt.plot(range(1, len(val_ppls) + 1), val_ppls, marker='s', linestyle='--', color='r', label='Validation PPL')
        plt.title('Task 2: BiLSTM MLM Training & Validation Perplexity')
        plt.xlabel('Epoch')
        plt.ylabel('Perplexity')
        plt.legend()
        plt.grid(True)
        plt.savefig('outputs/plots/task2_bilstm_ppl.png')
        plt.close()
        print("Perplexity plot saved to outputs/plots/task2_bilstm_ppl.png")
        
        hf_repo_id = config.get("hf_repo_id") or config.get("training", {}).get("hf_repo_id") or config.get("wandb", {}).get("hf_repo_id")
        if hf_repo_id:
            try:
                from src.utils.hf_wandb import push_to_hub
                print(f"Pushing best model and vocab to HuggingFace Hub: {hf_repo_id}")
                push_to_hub("outputs/models/bilstm_model.pt", hf_repo_id)
                push_to_hub("outputs/models/bilstm_vocab.pkl", hf_repo_id)
            except Exception as e:
                print(f"Failed to push to HuggingFace: {e}")
                
        wandb.finish()

    # =========================================================
    # EVALUATION PHASE
    # =========================================================
    if mode == "evaluate" or mode == "both":
        os.makedirs("outputs/results", exist_ok=True)

        test_loader = DataLoader(MLMDataset(test_windows, mask_prob), batch_size=config["training"]["batch_size"], shuffle=False, collate_fn=collate_mlm)

        model = BiLSTMModel(config).to(device)
        model_p = _resolve_path("outputs/models/bilstm_model.pt", hf_repo, "bilstm_model.pt")
        model.load_state_dict(torch.load(model_p, map_location=device, weights_only=True))

        print(f"\nEvaluating BiLSTM MLM on completely unseen test set ({len(test_windows)} sequences)...")
        evaluate_model(
            model=model,
            dataloader=test_loader,
            vocab=vocab,
            device=device,
            output_file="outputs/results/task2_bilstm.txt"
        )
        print("Evaluation complete. Results saved to outputs/results/task2_bilstm.txt")

if __name__ == "__main__":
    import sys
    config_file = sys.argv[1] if len(sys.argv) > 1 else "bilstm.yaml"
    mode_selection = sys.argv[2] if len(sys.argv) > 2 else "both"
    main(config_file, mode_selection)
