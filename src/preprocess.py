import torch
from torch.utils.data import Dataset, DataLoader

def read_lines(path):
    with open(path, "r", encoding="utf-8") as f:
        # Strip trailing newlines but preserve the line-by-line structure
        return [line.rstrip('\n\r') for line in f.readlines()]

def build_vocab(unique_tokens):
    char_to_idx = {char: idx for idx, char in enumerate(sorted(unique_tokens))}
    idx_to_char = {idx: char for char, idx in char_to_idx.items()}
    return char_to_idx, idx_to_char

def make_chunks(cipher_indices, plain_indices, seq_len=100):
    chunks = []
    for i in range(0, min(len(cipher_indices), len(plain_indices)) - seq_len + 1, seq_len):
        cipher_chunk = cipher_indices[i : i + seq_len]
        plain_chunk  = plain_indices[i : i + seq_len]
        chunks.append((cipher_chunk, plain_chunk))
    return chunks

class CipherDataset(Dataset):
    def __init__(self, chunks):
        self.chunks = chunks

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, idx):
        cipher_chunk, plain_chunk = self.chunks[idx]
        x = torch.tensor(cipher_chunk, dtype=torch.long)
        y = torch.tensor(plain_chunk,  dtype=torch.long)
        return x, y

def tokenize_cipher_line(line):
    # Variable-length tokenizer: '9' is a space, otherwise 2 digits
    tokens = []
    i = 0
    while i < len(line):
        if line[i] == '9':
            tokens.append('9')
            i += 1
        else:
            if i + 1 < len(line):
                tokens.append(line[i:i+2])
                i += 2
            else:
                # Catch edge case: trailing single digit at end of line
                break
    return tokens

# UPDATED: Added split and train_ratio arguments
def get_dataloader(cipher_path, plain_path, seq_len, batch_size, cipher_vocab=None, plain_vocab=None, split="train", train_ratio=0.8):
    plain_lines  = read_lines(plain_path)
    cipher_lines = read_lines(cipher_path)

    all_plain_tokens  = []
    all_cipher_tokens = []
    skipped_lines = 0

    if split == "train":
        print(f"\n--- ALIGNMENT CHECK ---")
    
    for p_line, c_line in zip(plain_lines, cipher_lines):
        p_tokens = list(p_line)
        c_tokens = tokenize_cipher_line(c_line)
        
        if len(p_tokens) == len(c_tokens):
            all_plain_tokens.extend(p_tokens)
            all_cipher_tokens.extend(c_tokens)
        else:
            skipped_lines += 1

    if split == "train":
        print(f"Total lines processed:   {min(len(plain_lines), len(cipher_lines))}")
        print(f"Perfectly aligned lines: {min(len(plain_lines), len(cipher_lines)) - skipped_lines}")
        print(f"Skipped misaligned:      {skipped_lines}")
        print(f"Total locked tokens:     {len(all_plain_tokens)}")
        print(f"-----------------------\n")

    # Vocab is always built on the full text (standard for character-level tasks)
    if cipher_vocab is None or plain_vocab is None:
        plain_vocab,  plain_idx  = build_vocab(set(all_plain_tokens))
        cipher_vocab, cipher_idx = build_vocab(set(all_cipher_tokens))
    else:
        plain_idx  = {v: k for k, v in plain_vocab.items()}
        cipher_idx = {v: k for k, v in cipher_vocab.items()}

    plain_indices  = [plain_vocab.get(token, 0) for token in all_plain_tokens]
    cipher_indices = [cipher_vocab.get(token, 0) for token in all_cipher_tokens]

    chunks = make_chunks(cipher_indices, plain_indices, seq_len)
    
    # UPDATED: Sequential splitting logic
    split_index = int(len(chunks) * train_ratio)
    
    if split == "train":
        chunks = chunks[:split_index]
        is_shuffle = True
        print(f"Loaded TRAIN split: {len(chunks)} sequences")
    elif split == "test":
        chunks = chunks[split_index:]
        is_shuffle = False
        print(f"Loaded TEST split:  {len(chunks)} sequences")
    else:
        is_shuffle = False
        
    dataset    = CipherDataset(chunks)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=is_shuffle)
    
    return dataloader, cipher_vocab, plain_vocab, cipher_idx, plain_idx