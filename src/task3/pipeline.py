"""
Task 3: Error Correction Pipeline
Pipeline: LSTM Decryption -> Language Model Correction (SSM or BiLSTM)

Strategy: Noisy Channel Model
  For each garbled word, find vocabulary words within small edit distance,
  then use the LM to score candidates and pick the best one.
  P(correct | garbled) ~ P(garbled | correct) x P(correct | context)
"""

import os, re, math, yaml, pickle
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

# --- TASK 1: LSTM DECRYPTION MODEL (loaded from checkpoint) ----
from src.task1.lstm_train import CustomLSTM
from src.preprocess import tokenize_cipher_line, read_lines, build_vocab, make_chunks
from src.utils.hf_wandb import pull_from_hub


def _resolve_path(local_path, hf_repo_id=None, hf_filename=None):
    """Resolve path: use local if exists, otherwise download from HuggingFace."""
    if os.path.isfile(local_path):
        return local_path
    if hf_repo_id and hf_filename:
        print(f"    Local file not found: {local_path}")
        print(f"    Downloading from HuggingFace: {hf_repo_id}/{hf_filename}")
        downloaded = pull_from_hub(hf_repo_id, hf_filename, local_dir=os.path.dirname(local_path))
        return downloaded
    raise FileNotFoundError(f"Model not found at {local_path} and no hf_repo_id configured.")


# --- METRICS -------------------------------------------------------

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


def compute_bleu(reference, hypothesis, max_n=4):
    """Compute BLEU score."""
    ref_words = reference.split()
    hyp_words = hypothesis.split()
    if len(hyp_words) == 0:
        return 0.0
    bp = min(1.0, math.exp(1 - len(ref_words) / max(len(hyp_words), 1)))
    precisions = []
    for n in range(1, max_n + 1):
        ref_ngrams = Counter()
        hyp_ngrams = Counter()
        for i in range(len(ref_words) - n + 1):
            ref_ngrams[tuple(ref_words[i:i+n])] += 1
        for i in range(len(hyp_words) - n + 1):
            hyp_ngrams[tuple(hyp_words[i:i+n])] += 1
        clipped = sum(min(hyp_ngrams[ng], ref_ngrams[ng]) for ng in hyp_ngrams)
        total = max(sum(hyp_ngrams.values()), 1)
        precisions.append(clipped / total)
    log_avg = 0.0
    for p in precisions:
        if p == 0:
            return 0.0
        log_avg += math.log(p)
    log_avg /= max_n
    return bp * math.exp(log_avg)


def compute_rouge_l(reference, hypothesis):
    """Compute ROUGE-L."""
    ref_words = reference.split()
    hyp_words = hypothesis.split()
    if len(ref_words) == 0 or len(hyp_words) == 0:
        return 0.0
    m, n = len(ref_words), len(hyp_words)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref_words[i-1] == hyp_words[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])
    lcs_len = dp[m][n]
    precision = lcs_len / max(n, 1)
    recall = lcs_len / max(m, 1)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def compute_metrics(pred_text, target_text):
    """Compute all metrics for a single pair."""
    total_chars = max(len(target_text), 1)
    correct_chars = sum(1 for p, t in zip(pred_text, target_text) if p == t)
    char_acc = correct_chars / total_chars * 100

    pred_words = pred_text.split()
    tgt_words = target_text.split()
    min_words = min(len(pred_words), len(tgt_words))
    correct_words = sum(1 for i in range(min_words) if pred_words[i] == tgt_words[i])
    total_words = max(len(tgt_words), 1)
    word_acc = correct_words / total_words * 100

    lev_dist = levenshtein_distance(pred_text, target_text)
    bleu = compute_bleu(target_text, pred_text)
    rouge_l = compute_rouge_l(target_text, pred_text)

    return {
        "char_acc": char_acc,
        "word_acc": word_acc,
        "lev_dist": lev_dist,
        "bleu": bleu,
        "rouge_l": rouge_l,
    }


# --- DECRYPTION FUNCTIONS -----------------------------------------

def load_lstm_decryption_model(config, device):
    """Load the pre-trained LSTM decryption model and vocab (local or HuggingFace)."""
    hf_repo_id = config["decryption"].get("hf_repo_id", None)

    vocab_path = _resolve_path(
        config["decryption"]["vocab_path"],
        hf_repo_id, os.path.basename(config["decryption"]["vocab_path"])
    )
    model_path = _resolve_path(
        config["decryption"]["model_path"],
        hf_repo_id, os.path.basename(config["decryption"]["model_path"])
    )

    with open(vocab_path, "rb") as f:
        vocab_data = pickle.load(f)

    cipher_vocab = vocab_data["cipher_vocab"]
    plain_vocab  = vocab_data["plain_vocab"]
    plain_idx    = vocab_data["plain_idx"]
    cipher_idx   = vocab_data["cipher_idx"]

    model = CustomLSTM(
        input_size    = len(cipher_vocab),
        hidden_size   = config["decryption"]["hidden_size"],
        output_size   = len(plain_vocab),
        num_layers    = config["decryption"]["num_layers"],
        embedding_dim = config["decryption"]["embedding_dim"],
    ).to(device)

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    source = "HuggingFace" if not os.path.isfile(config["decryption"]["model_path"]) else "local"
    print(f"[Decryption] Loaded LSTM model from {model_path} ({source})")
    return model, cipher_vocab, plain_vocab, plain_idx, cipher_idx


def decrypt_cipher_file(model, cipher_path, plain_path, cipher_vocab, plain_idx,
                         seq_len, device, max_lines=3000, batch_size=64, char_topk=5):
    """Decrypt a cipher file. Returns greedy decoded text AND top-K chars per position."""
    plain_lines = read_lines(plain_path)
    cipher_lines = read_lines(cipher_path)

    valid_pairs = []
    for p_line, c_line in zip(plain_lines, cipher_lines):
        p_tokens = list(p_line)
        c_tokens = tokenize_cipher_line(c_line)
        if len(p_tokens) == len(c_tokens) and len(p_tokens) > 0:
            cipher_indices = [cipher_vocab.get(t, 0) for t in c_tokens]
            valid_pairs.append((p_tokens, cipher_indices))

    if max_lines > 0 and len(valid_pairs) > max_lines:
        import random as _rng
        _rng.seed(42)
        valid_pairs = _rng.sample(valid_pairs, max_lines)

    print(f"    Processing {len(valid_pairs)} lines (batched, batch_size={batch_size})")

    line_chunks = []
    for p_tokens, cipher_indices in valid_pairs:
        chunks = []
        for start in range(0, len(cipher_indices), seq_len):
            chunk = cipher_indices[start:start + seq_len]
            if len(chunk) > 0:
                chunks.append(chunk)
        line_chunks.append((p_tokens, chunks))

    flat_chunks = []
    chunk_to_line = []
    for line_idx, (_, chunks) in enumerate(line_chunks):
        for c_order, chunk in enumerate(chunks):
            flat_chunks.append(chunk)
            chunk_to_line.append((line_idx, c_order))

    flat_preds = [None] * len(flat_chunks)
    flat_topk_chars = [None] * len(flat_chunks)
    flat_topk_probs = [None] * len(flat_chunks)

    for batch_start in tqdm(range(0, len(flat_chunks), batch_size),
                            desc="  Decrypting", leave=True,
                            total=(len(flat_chunks) + batch_size - 1) // batch_size):
        batch_end = min(batch_start + batch_size, len(flat_chunks))
        batch_chunks = flat_chunks[batch_start:batch_end]

        max_chunk_len = max(len(c) for c in batch_chunks)
        padded = [c + [0] * (max_chunk_len - len(c)) for c in batch_chunks]
        lengths = [len(c) for c in batch_chunks]

        x = torch.tensor(padded, dtype=torch.long).to(device)
        bs = x.shape[0]
        hidden = model.init_hidden(bs, device)

        with torch.no_grad():
            outputs, _ = model(x, hidden)

        # Get greedy predictions
        preds_batch = torch.argmax(outputs, dim=-1).cpu().tolist()

        # Get top-K characters and their probabilities per position
        probs = F.softmax(outputs, dim=-1)
        topk_probs_batch, topk_indices_batch = torch.topk(probs, char_topk, dim=-1)
        topk_indices_batch = topk_indices_batch.cpu().tolist()
        topk_probs_batch = topk_probs_batch.cpu().tolist()

        for i, orig_len in enumerate(lengths):
            flat_preds[batch_start + i] = preds_batch[i][:orig_len]
            flat_topk_chars[batch_start + i] = topk_indices_batch[i][:orig_len]
            flat_topk_probs[batch_start + i] = topk_probs_batch[i][:orig_len]

    # Reassemble per-line
    line_pred_chars = [[] for _ in range(len(line_chunks))]
    line_topk_chars = [[] for _ in range(len(line_chunks))]
    line_topk_probs = [[] for _ in range(len(line_chunks))]

    for flat_idx, (line_idx, _) in enumerate(chunk_to_line):
        for pos in range(len(flat_preds[flat_idx])):
            p_idx = flat_preds[flat_idx][pos]
            line_pred_chars[line_idx].append(plain_idx.get(p_idx, "?"))
            # Convert top-K indices to actual characters
            tk_chars = [plain_idx.get(idx, "?") for idx in flat_topk_chars[flat_idx][pos]]
            tk_probs = flat_topk_probs[flat_idx][pos]
            line_topk_chars[line_idx].append(tk_chars)
            line_topk_probs[line_idx].append(tk_probs)

    all_decrypted = []
    all_plain = []
    all_topk = []
    for line_idx, (p_tokens, _) in enumerate(line_chunks):
        dec_chars = line_pred_chars[line_idx]
        n = len(dec_chars)
        all_decrypted.append("".join(dec_chars))
        all_plain.append("".join(p_tokens[:n]))
        all_topk.append((line_topk_chars[line_idx][:n], line_topk_probs[line_idx][:n]))

    return all_decrypted, all_plain, all_topk


# --- LANGUAGE MODEL CORRECTION ------------------------------------

def load_language_model(config, device):
    """Load SSM or BiLSTM language model (local or HuggingFace)."""
    lm_type = config["language_model"]["model_type"]
    lm_config_path = config["language_model"]["config_path"]
    hf_repo_id = config["language_model"].get("hf_repo_id", None)

    with open(lm_config_path, "r") as f:
        lm_config = yaml.safe_load(f)

    vocab_path = _resolve_path(
        config["language_model"]["vocab_path"],
        hf_repo_id, os.path.basename(config["language_model"]["vocab_path"])
    )
    model_path = _resolve_path(
        config["language_model"]["model_path"],
        hf_repo_id, os.path.basename(config["language_model"]["model_path"])
    )

    with open(vocab_path, "rb") as f:
        lm_vocab = pickle.load(f)

    if lm_type == "ssm":
        from src.task2.ssm_train import SSMModel
        model = SSMModel(lm_config).to(device)
    elif lm_type == "bilstm":
        from src.task2.bilstm_train import BiLSTMModel
        model = BiLSTMModel(lm_config).to(device)
    else:
        raise ValueError(f"Unknown LM type: {lm_type}")

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    source = "HuggingFace" if not os.path.isfile(config["language_model"]["model_path"]) else "local"
    print(f"[Language Model] Loaded {lm_type.upper()} model from {model_path} ({source})")
    return model, lm_vocab, lm_type


def tokenize_for_lm(text):
    """Tokenize text for word-level language model."""
    text = text.strip()
    text = re.sub(r"([^\w'])", r" \1 ", text)
    text = text.lower()
    return [t for t in text.split() if t]


def _char_bigrams(word):
    """Get character bigrams for a word."""
    return set(word[i:i+2] for i in range(len(word) - 1))


def _build_vocab_index(lm_vocab):
    """Build a length-bucketed + bigram index for fast candidate lookup."""
    buckets = {}
    bigram_index = {}  # word -> set of char bigrams
    for word in lm_vocab.token2idx:
        if word in ("<PAD>", "<UNK>", "<MASK>"):
            continue
        ln = len(word)
        if ln not in buckets:
            buckets[ln] = []
        buckets[ln].append(word)
        bigram_index[word] = _char_bigrams(word)
    return buckets, bigram_index


def _find_candidates(garbled_word, vocab_buckets, bigram_index, max_edit_dist=2, max_candidates=10):
    """Find vocabulary words within max_edit_dist of the garbled word.
    Same length only to preserve char alignment.
    """
    garbled_lower = garbled_word.lower()
    gl = len(garbled_lower)
    garbled_bigrams = _char_bigrams(garbled_lower)
    n_bigrams = max(len(garbled_bigrams), 1)
    candidates = []

    # Fix 4: lower bigram filter to 15% (was 30%), no filter for short words
    min_overlap = max(1, int(n_bigrams * 0.15)) if n_bigrams > 3 else 1

    # Same length only — preserves character alignment
    bucket = vocab_buckets.get(gl, [])
    for vocab_word in bucket:
        vw_bigrams = bigram_index.get(vocab_word, set())
        overlap = len(garbled_bigrams & vw_bigrams)
        if overlap < min_overlap:
            continue

        dist = levenshtein_distance(garbled_lower, vocab_word)
        if dist <= max_edit_dist:
            candidates.append((vocab_word, dist))
            if len(candidates) >= max_candidates * 3:
                break

    candidates.sort(key=lambda x: (x[1], x[0]))
    return candidates[:max_candidates]


# --- CORRECTION FUNCTIONS (Character-Level Top-K Reranking) ---

def _generate_word_candidates_from_topk(word_chars, topk_chars, topk_probs, vocab_set):
    """Generate candidate words from LSTM top-K chars at each position.
    
    For each position in the word, try substituting with the LSTM's 2nd, 3rd, ...
    K-th most likely character. Keep only candidates that are valid vocab words.
    
    Also tries substituting 2 positions simultaneously for more coverage.
    
    Returns list of (candidate_word, score) where score is the product of
    character probabilities.
    """
    word_len = len(word_chars)
    if word_len < 2:
        return []
    
    # Compute the greedy word's total probability (product of argmax probs)
    greedy_word = "".join(word_chars).lower()
    
    candidates = {}  # word -> best_score
    
    # --- Single position substitutions ---
    for pos in range(word_len):
        for k in range(len(topk_chars[pos])):
            alt_char = topk_chars[pos][k]
            alt_prob = topk_probs[pos][k]
            
            if alt_char == word_chars[pos]:
                continue  # Skip same as greedy
            
            # Build candidate word
            new_chars = list(word_chars)
            new_chars[pos] = alt_char
            candidate = "".join(new_chars).lower()
            
            if candidate in vocab_set:
                # Log-space scoring to avoid underflow
                log_score = math.log(max(alt_prob, 1e-10))
                for other_pos in range(word_len):
                    if other_pos != pos:
                        log_score += math.log(max(topk_probs[other_pos][0], 1e-10))
                score = math.exp(log_score)
                if candidate not in candidates or score > candidates[candidate]:
                    candidates[candidate] = score
    
    # --- Double position substitutions (Fix 6: extended to triple for longer words) ---
    if word_len >= 3:
        for pos1 in range(word_len):
            for pos2 in range(pos1 + 1, word_len):
                for k1 in range(1, min(4, len(topk_chars[pos1]))):
                    for k2 in range(1, min(4, len(topk_chars[pos2]))):
                        new_chars = list(word_chars)
                        new_chars[pos1] = topk_chars[pos1][k1]
                        new_chars[pos2] = topk_chars[pos2][k2]
                        candidate = "".join(new_chars).lower()
                        if candidate in vocab_set:
                            log_score = math.log(max(topk_probs[pos1][k1], 1e-10)) + math.log(max(topk_probs[pos2][k2], 1e-10))
                            for other_pos in range(word_len):
                                if other_pos != pos1 and other_pos != pos2:
                                    log_score += math.log(max(topk_probs[other_pos][0], 1e-10))
                            score = math.exp(log_score)
                            if candidate not in candidates or score > candidates[candidate]:
                                candidates[candidate] = score
    
    # --- Triple position substitutions for longer words ---
    if word_len >= 5:
        for pos1 in range(word_len):
            for pos2 in range(pos1 + 1, word_len):
                for pos3 in range(pos2 + 1, word_len):
                    for k1 in range(1, min(3, len(topk_chars[pos1]))):
                        for k2 in range(1, min(3, len(topk_chars[pos2]))):
                            for k3 in range(1, min(3, len(topk_chars[pos3]))):
                                new_chars = list(word_chars)
                                new_chars[pos1] = topk_chars[pos1][k1]
                                new_chars[pos2] = topk_chars[pos2][k2]
                                new_chars[pos3] = topk_chars[pos3][k3]
                                candidate = "".join(new_chars).lower()
                                if candidate in vocab_set:
                                    log_score = math.log(max(topk_probs[pos1][k1], 1e-10)) + math.log(max(topk_probs[pos2][k2], 1e-10)) + math.log(max(topk_probs[pos3][k3], 1e-10))
                                    for other_pos in range(word_len):
                                        if other_pos not in (pos1, pos2, pos3):
                                            log_score += math.log(max(topk_probs[other_pos][0], 1e-10))
                                    score = math.exp(log_score)
                                    if candidate not in candidates or score > candidates[candidate]:
                                        candidates[candidate] = score

    return sorted(candidates.items(), key=lambda x: -x[1])


def _single_ssm_pass(lm_model, lm_vocab, decrypted_text, device, vocab_buckets, bigram_index,
                     topk_data=None, max_edit_dist=2, top_k=10):
    """
    Character-level Top-K Reranking correction with SSM.
    
    Strategy:
      1. If word is in LM vocab -> keep it
      2. Generate candidate words from LSTM top-K characters
      3. Also try edit-distance candidates as fallback
      4. Score all candidates with LM probability
      5. Pick the best candidate (same length to preserve char alignment)
    """
    original_words = decrypted_text.split()
    if len(original_words) < 2:
        return decrypted_text

    UNK_IDX = 1
    vocab_set = set(lm_vocab.token2idx.keys())

    # Encode for LM
    lm_words = [w.lower() for w in original_words]
    encoded = [lm_vocab.token2idx.get(w, UNK_IDX) for w in lm_words]
    input_ids = torch.tensor([encoded[:-1]], dtype=torch.long).to(device)

    with torch.no_grad():
        logits = lm_model(input_ids)
    probs = F.softmax(logits[0], dim=-1)  # (seq_len, vocab_size)

    # Map word boundaries to character positions
    word_boundaries = []
    char_pos = 0
    for w in original_words:
        word_boundaries.append((char_pos, char_pos + len(w)))
        char_pos += len(w) + 1  # +1 for space

    # Fix 1: correct ALL words including position 0
    corrected_words = []

    for i in range(len(original_words)):
        orig_word = original_words[i]
        orig_lower = orig_word.lower()
        
        if orig_lower in vocab_set:
            corrected_words.append(orig_word)
            continue
            
        all_candidates = []

        # probs indexing: SSM predicts next word, so probs[i] predicts word i+1
        # For word 0 there is no prediction, use probs[0] as fallback
        prob_idx = max(0, min(i - 1, probs.shape[0] - 1))
        word_probs = probs[prob_idx]

        # --- Method 1: Top-K character reranking ---
        if topk_data is not None:
            start_pos, end_pos = word_boundaries[i]
            if end_pos <= len(topk_data[0]):
                word_chars = list(decrypted_text[start_pos:end_pos])
                word_topk_chars = topk_data[0][start_pos:end_pos]
                word_topk_probs = topk_data[1][start_pos:end_pos]
                topk_candidates = _generate_word_candidates_from_topk(
                    word_chars, word_topk_chars, word_topk_probs, vocab_set
                )
                for cand_word, char_score in topk_candidates[:20]:
                    if len(cand_word) == len(orig_lower):
                        all_candidates.append((cand_word, char_score, "topk"))

        # --- Method 2: Edit-distance fallback ---
        edit_candidates = _find_candidates(orig_word, vocab_buckets, bigram_index, max_edit_dist)
        existing = {c[0] for c in all_candidates}
        for cand_word, edit_dist in edit_candidates:
            if cand_word not in existing:
                edit_sim = 1.0 / (1.0 + edit_dist)
                all_candidates.append((cand_word, edit_sim, "edit"))

        if not all_candidates:
            corrected_words.append(orig_word)
            continue

        # Score with LM
        best_word = orig_word
        best_score = -1.0

        for cand_word, source_score, source_type in all_candidates:
            cand_idx = lm_vocab.token2idx.get(cand_word, UNK_IDX)
            if cand_idx == UNK_IDX:
                continue

            if i == 0:
                score = source_score
            else:
                lm_prob = word_probs[cand_idx].item()
                min_prob = 0.0001
                if lm_prob < min_prob:
                    continue
                if source_type == "topk":
                    score = (lm_prob ** 0.7) * (source_score ** 0.3)
                else:
                    score = lm_prob * (source_score ** 0.5)

            if score > best_score:
                best_score = score
                best_word = cand_word

        if best_score > 0.0:
            if orig_word[0].isupper() and best_word[0].islower():
                best_word = best_word[0].upper() + best_word[1:]
            corrected_words.append(best_word)
        else:
            corrected_words.append(orig_word)

    return " ".join(corrected_words)


def correct_with_ssm(lm_model, lm_vocab, decrypted_text, device, vocab_buckets, bigram_index,
                     topk_data=None, max_edit_dist=2, top_k=10):
    pass1 = _single_ssm_pass(lm_model, lm_vocab, decrypted_text, device, vocab_buckets, bigram_index, topk_data, max_edit_dist, top_k)
    return _single_ssm_pass(lm_model, lm_vocab, pass1, device, vocab_buckets, bigram_index, None, max_edit_dist, top_k)


def _single_bilstm_pass(lm_model, lm_vocab, decrypted_text, device, vocab_buckets, bigram_index,
                        topk_data=None, max_edit_dist=2, top_k=10):
    """Character-level Top-K Reranking correction with BiLSTM (masked LM)."""
    original_words = decrypted_text.split()
    if len(original_words) < 2:
        return decrypted_text

    UNK_IDX = 1
    MASK_IDX = 2
    vocab_set = set(lm_vocab.token2idx.keys())

    lm_words = [w.lower() for w in original_words]
    encoded = [lm_vocab.token2idx.get(w, UNK_IDX) for w in lm_words]

    # Map word boundaries
    word_boundaries = []
    char_pos = 0
    for w in original_words:
        word_boundaries.append((char_pos, char_pos + len(w)))
        char_pos += len(w) + 1

    # Find OOV positions with candidates
    oov_positions = []
    oov_all_candidates = {}
    for i, w in enumerate(original_words):
        if w.lower() in vocab_set:
            continue
            
        all_candidates = []
        
        # Top-K char candidates
        if topk_data is not None:
            start_pos, end_pos = word_boundaries[i]
            if end_pos <= len(topk_data[0]):
                word_chars = list(decrypted_text[start_pos:end_pos])
                word_topk_chars = topk_data[0][start_pos:end_pos]
                word_topk_probs = topk_data[1][start_pos:end_pos]
                topk_cands = _generate_word_candidates_from_topk(
                    word_chars, word_topk_chars, word_topk_probs, vocab_set
                )
                for cand_word, char_score in topk_cands[:20]:
                    if len(cand_word) == len(w):  # same length only
                        all_candidates.append((cand_word, char_score, "topk"))
        
        # Edit-distance fallback
        edit_cands = _find_candidates(w, vocab_buckets, bigram_index, max_edit_dist)
        existing = {c[0] for c in all_candidates}
        for cand_word, edit_dist in edit_cands:
            if cand_word not in existing:
                all_candidates.append((cand_word, 1.0 / (1.0 + edit_dist), "edit"))
        
        if all_candidates:
            oov_positions.append(i)
            oov_all_candidates[i] = all_candidates

    if not oov_positions:
        return decrypted_text

    corrected_words = list(original_words)

    max_len = 64
    processed = set()
    for start in range(0, len(original_words), max_len // 2):
        end = min(start + max_len, len(original_words))
        window_encoded = encoded[start:end]

        local_oov = [i - start for i in oov_positions
                     if start <= i < end and i not in processed]

        if not local_oov:
            if end >= len(original_words):
                break
            continue

        # Batch all OOV masked inputs for this window into a single forward pass
        batch_inputs = []
        batch_local_indices = []
        for local_i in local_oov:
            masked_input = list(window_encoded)
            masked_input[local_i] = MASK_IDX
            batch_inputs.append(masked_input)
            batch_local_indices.append(local_i)

        if not batch_inputs:
            if end >= len(original_words):
                break
            continue

        input_ids = torch.tensor(batch_inputs, dtype=torch.long).to(device)
        with torch.no_grad():
            logits = lm_model(input_ids)  # (batch, seq_len, vocab_size)

        for batch_idx, local_i in enumerate(batch_local_indices):
            global_i = start + local_i
            word_probs = F.softmax(logits[batch_idx, local_i], dim=-1)

            candidates = oov_all_candidates[global_i]
            best_word = original_words[global_i]
            best_score = -1.0

            for cand_word, source_score, source_type in candidates:
                cand_idx = lm_vocab.token2idx.get(cand_word, UNK_IDX)
                if cand_idx == UNK_IDX:
                    continue
                lm_prob = word_probs[cand_idx].item()
                min_prob = 0.0001
                if lm_prob < min_prob:
                    continue
                if source_type == "topk":
                    score = (lm_prob ** 0.7) * (source_score ** 0.3)
                else:
                    score = lm_prob * (source_score ** 0.5)

                if score > best_score:
                    best_score = score
                    best_word = cand_word

            if best_score > 0.0:
                orig_word = original_words[global_i]
                if orig_word[0].isupper() and best_word[0].islower():
                    best_word = best_word[0].upper() + best_word[1:]
                corrected_words[global_i] = best_word

            processed.add(global_i)

        if end >= len(original_words):
            break

    return " ".join(corrected_words)


def correct_with_bilstm(lm_model, lm_vocab, decrypted_text, device, vocab_buckets, bigram_index,
                        topk_data=None, max_edit_dist=2, top_k=10):
    pass1 = _single_bilstm_pass(lm_model, lm_vocab, decrypted_text, device, vocab_buckets, bigram_index, topk_data, max_edit_dist, top_k)
    return _single_bilstm_pass(lm_model, lm_vocab, pass1, device, vocab_buckets, bigram_index, None, max_edit_dist, top_k)


def correct_text(lm_model, lm_vocab, lm_type, decrypted_text, device,
                 vocab_buckets, bigram_index, topk_data=None, max_edit_dist=2, top_k=10):
    """Dispatch to the appropriate correction function."""
    if lm_type == "ssm":
        return correct_with_ssm(lm_model, lm_vocab, decrypted_text, device,
                                vocab_buckets, bigram_index, topk_data, max_edit_dist, top_k)
    elif lm_type == "bilstm":
        return correct_with_bilstm(lm_model, lm_vocab, decrypted_text, device,
                                   vocab_buckets, bigram_index, topk_data, max_edit_dist, top_k)
    else:
        return decrypted_text


# --- MAIN PIPELINE ------------------------------------------------

def main(config_path, mode):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    os.makedirs("outputs/results", exist_ok=True)
    os.makedirs("outputs/plots", exist_ok=True)

    lm_type = config["language_model"]["model_type"]
    results_file = config["output"]["results_file"]
    plot_file = config["output"]["plot_file"]

    # Load Models
    lstm_model, cipher_vocab, plain_vocab, plain_idx, cipher_idx = \
        load_lstm_decryption_model(config, device)

    lm_model, lm_vocab, lm_type = load_language_model(config, device)

    # Build vocabulary index for fast candidate lookup
    print("[Pipeline] Building vocabulary index for noisy channel correction...")
    vocab_buckets, bigram_index = _build_vocab_index(lm_vocab)
    total_vocab_words = sum(len(v) for v in vocab_buckets.values())
    print(f"    Indexed {total_vocab_words} vocabulary words across {len(vocab_buckets)} length buckets")

    max_edit_dist = config["correction"].get("max_edit_dist", 2)
    top_k = config["correction"].get("top_k", 10)

    cipher_files = config["data"]["cipher_files"]
    plain_path = config["data"]["plain_path"]
    seq_len = config["decryption"]["seq_len"]

    all_results = {}

    with open(results_file, "w", encoding="utf-8") as out_f:
        out_f.write(f"TASK 3: ERROR CORRECTION PIPELINE ({lm_type.upper()})\n")
        out_f.write("=" * 70 + "\n\n")

        for cipher_file in cipher_files:
            noise_level = os.path.basename(cipher_file).replace("cipher_", "").replace(".txt", "")
            print(f"\n{'='*60}")
            print(f"Processing {cipher_file} (noise level: {noise_level})")
            print(f"{'='*60}")

            # Step 1: Decrypt (with top-K character probabilities)
            print("  [1/3] Decrypting...")
            decrypted_lines, plain_lines, all_topk = decrypt_cipher_file(
                lstm_model, cipher_file, plain_path,
                cipher_vocab, plain_idx, seq_len, device,
                max_lines=config["data"].get("max_lines", 1000),
                batch_size=config["data"]["batch_size"],
                char_topk=15
            )

            # Step 2: Correct with LM (using character-level top-K reranking)
            print(f"  [2/3] Correcting with {lm_type.upper()} (top-K reranking)...")
            corrected_lines = []
            for idx, dec_line in enumerate(tqdm(decrypted_lines, desc=f"  Correcting (noise={noise_level})", leave=True)):
                topk_data = all_topk[idx] if idx < len(all_topk) else None
                corrected = correct_text(lm_model, lm_vocab, lm_type, dec_line, device,
                                         vocab_buckets, bigram_index, topk_data, max_edit_dist, top_k)
                corrected_lines.append(corrected)

            # Step 3: Compute metrics
            print("  [3/3] Computing metrics...")

            decrypt_metrics = {"char_acc": [], "word_acc": [], "lev_dist": [], "bleu": [], "rouge_l": []}
            corrected_metrics = {"char_acc": [], "word_acc": [], "lev_dist": [], "bleu": [], "rouge_l": []}

            triples = list(zip(decrypted_lines, corrected_lines, plain_lines))
            for dec_text, corr_text, plain_text in tqdm(triples, desc="  Computing metrics", leave=True):
                # BOTH compared against the SAME plain reference
                dm = compute_metrics(dec_text, plain_text)
                for k in decrypt_metrics:
                    decrypt_metrics[k].append(dm[k])

                cm = compute_metrics(corr_text, plain_text)
                for k in corrected_metrics:
                    corrected_metrics[k].append(cm[k])

            avg_decrypt = {k: np.mean(v) for k, v in decrypt_metrics.items()}
            avg_corrected = {k: np.mean(v) for k, v in corrected_metrics.items()}

            all_results[noise_level] = {
                "decrypt_only": avg_decrypt,
                f"decrypt_{lm_type}": avg_corrected,
            }

            # Write results
            out_f.write(f"CIPHER FILE: {cipher_file} (Noise Level: {noise_level})\n")
            out_f.write("-" * 70 + "\n")

            out_f.write(f"\n  DECRYPTION ONLY:\n")
            out_f.write(f"    Char Accuracy  : {avg_decrypt['char_acc']:.2f}%\n")
            out_f.write(f"    Word Accuracy  : {avg_decrypt['word_acc']:.2f}%\n")
            out_f.write(f"    Levenshtein    : {avg_decrypt['lev_dist']:.2f}\n")
            out_f.write(f"    BLEU           : {avg_decrypt['bleu']:.4f}\n")
            out_f.write(f"    ROUGE-L        : {avg_decrypt['rouge_l']:.4f}\n")

            out_f.write(f"\n  DECRYPTION + {lm_type.upper()} CORRECTION:\n")
            out_f.write(f"    Char Accuracy  : {avg_corrected['char_acc']:.2f}%\n")
            out_f.write(f"    Word Accuracy  : {avg_corrected['word_acc']:.2f}%\n")
            out_f.write(f"    Levenshtein    : {avg_corrected['lev_dist']:.2f}\n")
            out_f.write(f"    BLEU           : {avg_corrected['bleu']:.4f}\n")
            out_f.write(f"    ROUGE-L        : {avg_corrected['rouge_l']:.4f}\n")

            # Improvement summary
            char_diff = avg_corrected['char_acc'] - avg_decrypt['char_acc']
            word_diff = avg_corrected['word_acc'] - avg_decrypt['word_acc']
            bleu_diff = avg_corrected['bleu'] - avg_decrypt['bleu']
            out_f.write(f"\n  IMPROVEMENT:\n")
            out_f.write(f"    Char Accuracy  : {'+' if char_diff >= 0 else ''}{char_diff:.2f}%\n")
            out_f.write(f"    Word Accuracy  : {'+' if word_diff >= 0 else ''}{word_diff:.2f}%\n")
            out_f.write(f"    BLEU           : {'+' if bleu_diff >= 0 else ''}{bleu_diff:.4f}\n")

            out_f.write("\n")

            # Write sample predictions (first 20)
            out_f.write(f"  SAMPLE PREDICTIONS (first 20):\n")
            out_f.write("  " + "-" * 66 + "\n")
            for i in range(min(20, len(decrypted_lines))):
                out_f.write(f"  PLAIN     : {plain_lines[i][:120]}\n")
                out_f.write(f"  DECRYPTED : {decrypted_lines[i][:120]}\n")
                out_f.write(f"  CORRECTED : {corrected_lines[i][:120]}\n")
                out_f.write("  " + "-" * 66 + "\n")

            out_f.write("\n" + "=" * 70 + "\n\n")

            print(f"  Done! Char Acc: {avg_decrypt['char_acc']:.2f}% -> {avg_corrected['char_acc']:.2f}% "
                  f"({'+' if char_diff >= 0 else ''}{char_diff:.2f}%) | "
                  f"BLEU: {avg_decrypt['bleu']:.4f} -> {avg_corrected['bleu']:.4f}")

    # Generate comparison plots
    _generate_comparison_plot(all_results, lm_type, plot_file)

    print(f"\nResults saved to {results_file}")
    print(f"Comparison plot saved to {plot_file}")


def _generate_comparison_plot(all_results, lm_type, plot_file):
    """Generate comparison bar charts across noise levels."""
    noise_levels = sorted(all_results.keys())
    metrics_to_plot = ["char_acc", "word_acc", "bleu", "rouge_l"]
    metric_labels = ["Char Accuracy (%)", "Word Accuracy (%)", "BLEU Score", "ROUGE-L Score"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"Task 3: Decryption vs Decryption + {lm_type.upper()} Across Noise Levels",
                  fontsize=14, fontweight="bold")

    x = np.arange(len(noise_levels))
    width = 0.35

    for ax, metric, label in zip(axes.flat, metrics_to_plot, metric_labels):
        decrypt_vals = [all_results[nl]["decrypt_only"][metric] for nl in noise_levels]
        corrected_vals = [all_results[nl][f"decrypt_{lm_type}"][metric] for nl in noise_levels]

        bars1 = ax.bar(x - width/2, decrypt_vals, width, label="Decrypt Only", color="#e74c3c", alpha=0.8)
        bars2 = ax.bar(x + width/2, corrected_vals, width, label=f"+ {lm_type.upper()}", color="#2ecc71", alpha=0.8)

        ax.set_xlabel("Noise Level")
        ax.set_ylabel(label)
        ax.set_title(label)
        ax.set_xticks(x)
        ax.set_xticklabels([f"Noise {nl}" for nl in noise_levels])
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

        for bar in bars1:
            val = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, val, f'{val:.2f}',
                    ha='center', va='bottom', fontsize=7)
        for bar in bars2:
            val = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, val, f'{val:.2f}',
                    ha='center', va='bottom', fontsize=7)

    plt.tight_layout()
    plt.savefig(plot_file, dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    import sys
    config_file = sys.argv[1] if len(sys.argv) > 1 else "config/task3/bilstm.yaml"
    main(config_file, "evaluate")
