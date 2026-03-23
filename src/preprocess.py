import torch
from torch.utils.data import Dataset, DataLoader

def read_file(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def extract_unique_chars(text):
    return set(text)

plain_text  = read_file("data/plain.txt")
cipher_text = read_file("data/cipher_00.txt")

plain_chars  = extract_unique_chars(plain_text)
cipher_chars = extract_unique_chars(cipher_text)

# print("Unique plain chars:",  sorted(plain_chars))
# print("Unique cipher chars:", sorted(cipher_chars))
# print("Plain vocab size:",    len(plain_chars))
# print("Cipher vocab size:",   len(cipher_chars))

def build_vocab(unique_chars):
    char_to_idx = {char: idx for idx, char in enumerate(sorted(unique_chars))}
    idx_to_char = {idx: char for char, idx in char_to_idx.items()}
    return char_to_idx, idx_to_char

plain_vocab,  plain_idx  = build_vocab(plain_chars)
cipher_vocab, cipher_idx = build_vocab(cipher_chars)

# print(plain_vocab)
# print(cipher_vocab)

def text_to_indices(text, char_to_idx):
    return [char_to_idx[char] for char in text]

plain_indices  = text_to_indices(plain_text,  plain_vocab)
cipher_indices = text_to_indices(cipher_text, cipher_vocab)

# print(plain_indices[:20])
# print(cipher_indices[:20])

def make_chunks(cipher_indices, plain_indices, seq_len=200):
    chunks = []
    for i in range(0, min(len(cipher_indices), len(plain_indices)) - seq_len, seq_len):
        cipher_chunk = cipher_indices[i : i + seq_len]
        plain_chunk  = plain_indices [i : i + seq_len]
        chunks.append((cipher_chunk, plain_chunk))

    return chunks

chunks = make_chunks(cipher_indices, plain_indices, seq_len=200)

# print(f"Total chunks : {len(chunks)}")
# print(f"Sample X     : {chunks[0][0][:10]}")
# print(f"Sample y     : {chunks[0][1][:10]}")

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

dataset    = CipherDataset(chunks)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

x_batch, y_batch = next(iter(dataloader))
print("X batch shape:", x_batch.shape)   # (32, 200)
print("Y batch shape:", y_batch.shape)   # (32, 200)
