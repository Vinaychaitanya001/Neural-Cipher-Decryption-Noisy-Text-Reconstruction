import yaml
from src.preprocess import get_dataloader 
import torch
import torch.nn as nn
from tqdm import tqdm
import os
import pickle
import wandb
import matplotlib.pyplot as plt 

class CustomLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_layers, embedding_dim=64):
        super(CustomLSTM, self).__init__()
        self.hidden_size   = hidden_size
        self.num_layers    = num_layers

        self.embedding = nn.Embedding(input_size, embedding_dim)
        
        # W_ih and W_hh combine the weights for all 4 gates (i, f, g, o)
        self.W_ih = nn.ModuleList([nn.Linear(embedding_dim if i == 0 else hidden_size, 4 * hidden_size) for i in range(num_layers)])
        self.W_hh = nn.ModuleList([nn.Linear(hidden_size, 4 * hidden_size) for i in range(num_layers)])
        self.W_hy = nn.Linear(hidden_size, output_size)

    def init_hidden(self, batch_size, device):
        # LSTM requires both hidden state (h) and cell state (c)
        h = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(device)
        c = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(device)
        return h, c

    def forward(self, x, hidden):
        h, c = hidden
        embedded = self.embedding(x)
        seq_len  = embedded.shape[1]
        outputs  = []
        
        for t in range(seq_len):
            layer_input = embedded[:, t, :]
            new_h = []
            new_c = []
            
            for layer in range(self.num_layers):
                h_layer = h[layer]
                c_layer = c[layer]
                
                # Compute all 4 gates at once
                gates = self.W_ih[layer](layer_input) + self.W_hh[layer](h_layer)
                
                # Split into input(i), forget(f), cell(g), and output(o) gates
                i_t, f_t, g_t, o_t = gates.chunk(4, dim=1)
                
                i_t = torch.sigmoid(i_t)
                f_t = torch.sigmoid(f_t)
                g_t = torch.tanh(g_t)
                o_t = torch.sigmoid(o_t)
                
                # Update cell state and hidden state
                c_next = f_t * c_layer + i_t * g_t
                h_next = o_t * torch.tanh(c_next)
                
                new_h.append(h_next)
                new_c.append(c_next)
                layer_input = h_next 
                
            h = torch.stack(new_h)
            c = torch.stack(new_c)
            
            y_t = self.W_hy(h[-1]) 
            outputs.append(y_t)
            
        outputs = torch.stack(outputs, dim=1)
        return outputs, (h, c)

def levenshtein_distance(s1, s2):
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)
    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[-1]

def evaluate(model, dataloader, plain_idx, device, output_file):
    model.eval()
    all_preds   = []
    all_targets = []

    with torch.no_grad():
        for x, y in dataloader:
            x, y       = x.to(device), y.to(device)
            batch_size = x.shape[0]
            hidden     = model.init_hidden(batch_size, device)
            outputs, _ = model(x, hidden)

            preds = torch.argmax(outputs, dim=-1)      
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(y.cpu().tolist())

    os.makedirs("outputs/results", exist_ok=True)
    
    total_chars, correct_chars = 0, 0
    total_words, correct_words = 0, 0
    total_levenshtein = 0

    with open(output_file, "w", encoding="utf-8") as f:
        for pred_seq, tgt_seq in zip(all_preds, all_targets):
            
            pred_text = "".join([plain_idx.get(i, "?") for i in pred_seq])
            tgt_text  = "".join([plain_idx.get(i, "?") for i in tgt_seq])
            
            for p, t in zip(pred_text, tgt_text):
                if p == t: correct_chars += 1
                total_chars += 1
                
            pred_words = pred_text.split()
            tgt_words = tgt_text.split()
            
            min_words = min(len(pred_words), len(tgt_words))
            for i in range(min_words):
                if pred_words[i] == tgt_words[i]:
                    correct_words += 1
            total_words += max(len(tgt_words), 1) 
            
            total_levenshtein += levenshtein_distance(pred_text, tgt_text)

            f.write(f"TARGET : {tgt_text}\n")
            f.write(f"PRED   : {pred_text}\n")
            f.write("-" * 60 + "\n")

    char_acc = (correct_chars / total_chars) * 100 if total_chars > 0 else 0
    word_acc = (correct_words / total_words) * 100 if total_words > 0 else 0
    avg_levenshtein = total_levenshtein / len(all_preds) if len(all_preds) > 0 else 0

    with open(output_file, "a", encoding="utf-8") as f:
        f.write("\n" + "="*30 + "\n")
        f.write("TASK 1 LSTM EVALUATION METRICS (TEST SET)\n")
        f.write("="*30 + "\n")
        f.write(f"Character-level Accuracy : {char_acc:.2f}%\n")
        f.write(f"Word-level Accuracy      : {word_acc:.2f}%\n")
        f.write(f"Average Levenshtein Dist : {avg_levenshtein:.2f}\n")
        f.write("="*30 + "\n")
    
    return all_preds, all_targets

def main(config_path, mode):
    with open(config_path, "r") as f:
            config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    
    if mode == "train" or mode == "both":
        os.makedirs("outputs/logs", exist_ok=True)
        os.makedirs("outputs/plots", exist_ok=True)
        os.makedirs("outputs/models", exist_ok=True)
        wandb.init(
            project="INLP_Assignment3",
            name="task1_lstm",
            config=config,
            dir="outputs/logs"
        )
        
        train_losses = []
        val_losses   = []
        best_val_loss = float('inf') # Track best validation loss
        
        # 1. Load 80% Training Data
        train_loader, cipher_vocab, plain_vocab, cipher_idx, plain_idx = get_dataloader(
            cipher_path = config["data"]["cipher_path"],
            plain_path  = config["data"]["plain_path"],
            seq_len     = config["data"]["seq_len"],
            batch_size  = config["data"]["batch_size"],
            split       = "train",
            train_ratio = config["data"].get("train_ratio", 0.8),
            val_ratio   = config["data"].get("val_ratio", 0.1)
        )

        # 2. Load 10% Validation Data 
        val_loader, _, _, _, _ = get_dataloader(
            cipher_path  = config["data"]["cipher_path"],
            plain_path   = config["data"]["plain_path"],
            seq_len      = config["data"]["seq_len"],
            batch_size   = config["data"]["batch_size"],
            cipher_vocab = cipher_vocab, 
            plain_vocab  = plain_vocab,
            split        = "val",
            train_ratio  = config["data"].get("train_ratio", 0.8),
            val_ratio    = config["data"].get("val_ratio", 0.1)
        )

        print("cipher vocab size:", len(cipher_vocab))
        print("plain vocab size: ", len(plain_vocab))

        model = CustomLSTM(
            input_size    = len(cipher_vocab),
            hidden_size   = config["model"]["hidden_size"],
            output_size   = len(plain_vocab),
            num_layers    = config["model"]["num_layers"],
            embedding_dim = config["model"]["embedding_dim"],
        ).to(device)

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["lr"])

        for epoch in range(config["training"]["epochs"]):
            # --- TRAINING PHASE ---
            model.train()
            total_train_loss = 0

            loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config['training']['epochs']} [Train]")
            for x, y in loop:
                x, y       = x.to(device), y.to(device)
                batch_size = x.shape[0]

                optimizer.zero_grad()
                hidden         = model.init_hidden(batch_size, device)
                outputs, hidden = model(x, hidden)

                outputs = outputs.view(-1, outputs.size(-1))
                y       = y.view(-1)

                loss = criterion(outputs, y)
                loss.backward()

                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                total_train_loss += loss.item()
                loop.set_postfix(train_loss=f"{loss.item():.4f}")

            avg_train_loss = total_train_loss / len(train_loader)
            train_losses.append(avg_train_loss)

            # --- VALIDATION PHASE ---
            model.eval()
            total_val_loss = 0
            
            val_loop = tqdm(val_loader, desc=f"Epoch {epoch+1}/{config['training']['epochs']} [Val]")
            with torch.no_grad():
                for x, y in val_loop:
                    x, y       = x.to(device), y.to(device)
                    batch_size = x.shape[0]

                    hidden         = model.init_hidden(batch_size, device)
                    outputs, hidden = model(x, hidden)

                    outputs = outputs.view(-1, outputs.size(-1))
                    y       = y.view(-1)

                    loss = criterion(outputs, y)
                    total_val_loss += loss.item()
                    val_loop.set_postfix(val_loss=f"{loss.item():.4f}")

            avg_val_loss = total_val_loss / len(val_loader)
            val_losses.append(avg_val_loss)

            # --- LOGGING ---
            print(f"Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
            wandb.log({
                "epoch": epoch + 1, 
                "train_loss": avg_train_loss,
                "val_loss": avg_val_loss
            })

            # --- ONLY SAVE IF BEST MODEL ---
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                print(f"--> New best validation loss! Saving model...")
                import time
                for _ in range(5):
                    try:
                        torch.save(model.state_dict(), "outputs/models/lstm_model.pt")
                        break
                    except RuntimeError as e:
                        print(f"File locked by Windows, retrying in 1s... ({e})")
                        time.sleep(1)
                with open("outputs/models/lstm_vocab.pkl", "wb") as f:
                    pickle.dump({"cipher_vocab": cipher_vocab, "plain_vocab": plain_vocab,
                                "cipher_idx": cipher_idx, "plain_idx": plain_idx}, f)

        # --- PLOTTING ---
        plt.figure(figsize=(8, 6))
        plt.plot(range(1, len(train_losses) + 1), train_losses, marker='o', linestyle='-', color='b', label='Train Loss')
        plt.plot(range(1, len(val_losses) + 1), val_losses, marker='s', linestyle='--', color='r', label='Validation Loss')
        plt.title('Task 1: LSTM Training & Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Average Loss')
        plt.legend()
        plt.grid(True)
        plt.savefig('outputs/plots/task1_lstm_loss.png')
        plt.close()
        print("Loss plot saved to outputs/plots/task1_lstm_loss.png")
        
        hf_repo_id = config.get("hf_repo_id") or config.get("training", {}).get("hf_repo_id") or config.get("wandb", {}).get("hf_repo_id")
        if hf_repo_id:
            try:
                from src.utils.hf_wandb import push_to_hub
                print(f"Pushing best model and vocab to HuggingFace Hub: {hf_repo_id}")
                push_to_hub("outputs/models/lstm_model.pt", hf_repo_id)
                push_to_hub("outputs/models/lstm_vocab.pkl", hf_repo_id)
            except Exception as e:
                print(f"Failed to push to HuggingFace: {e}")
                
        wandb.finish()


    if mode == "evaluate" or mode == "both":
        def _resolve_path(local_path, hf_repo_id=None, hf_filename=None):
            if os.path.isfile(local_path): return local_path
            if hf_repo_id and hf_filename:
                print(f"Local file not found. Downloading {hf_filename} from HuggingFace ({hf_repo_id})...")
                from src.utils.hf_wandb import pull_from_hub
                return pull_from_hub(hf_repo_id, hf_filename, local_dir=os.path.dirname(local_path))
            raise FileNotFoundError(f"Missing file {local_path}.")
            
        hf_repo = config.get("hf_repo_id") or config.get("training", {}).get("hf_repo_id") or config.get("wandb", {}).get("hf_repo_id")
        vocab_p = _resolve_path("outputs/models/lstm_vocab.pkl", hf_repo, "lstm_vocab.pkl")
       
        with open(vocab_p, "rb") as f:
            vocab_data = pickle.load(f)
            
        cipher_vocab = vocab_data["cipher_vocab"]
        plain_vocab  = vocab_data["plain_vocab"]
        plain_idx    = vocab_data["plain_idx"]
        cipher_idx   = vocab_data["cipher_idx"]

        # 3. Load final 10% Test Data for Evaluation
        dataloader, _, _, _, _ = get_dataloader(
            cipher_path  = config["data"]["cipher_path"],
            plain_path   = config["data"]["plain_path"],
            seq_len      = config["data"]["seq_len"],
            batch_size   = config["data"]["batch_size"],
            cipher_vocab = cipher_vocab, 
            plain_vocab  = plain_vocab,
            split        = "test",
            train_ratio  = config["data"].get("train_ratio", 0.8),
            val_ratio    = config["data"].get("val_ratio", 0.1)
        )

        model = CustomLSTM(
            input_size    = len(cipher_vocab),
            hidden_size   = config["model"]["hidden_size"],
            output_size   = len(plain_vocab),
            num_layers    = config["model"]["num_layers"],
            embedding_dim = config["model"]["embedding_dim"],
        ).to(device)
        model_p = _resolve_path("outputs/models/lstm_model.pt", hf_repo, "lstm_model.pt")
        model.load_state_dict(torch.load(model_p, map_location=device, weights_only=True))

        all_preds, all_targets = evaluate(
            model, dataloader, plain_idx, device,
            output_file="outputs/results/task1_lstm.txt"
        )
        print("Evaluation complete. Results saved to outputs/results/task1_lstm.txt")