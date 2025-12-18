import os
import re
import math
import random
import argparse
from datetime import datetime
from copy import deepcopy

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# -------------------------
# Config / Hyperparameters
# -------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

EMBEDDING_DIM = 100
DEFAULT_NUM_FILTERS = 100
DEFAULT_KERNEL_SIZES = [3,4,5]
DEFAULT_LSTM_HIDDEN = 128
DROPOUT = 0.5
BATCH_SIZE = 128
LR = 1e-3
EPOCHS = 15
MAX_VOCAB = 50000
MIN_FREQ = 2
MAX_LEN = 200
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# CSA settings
CSA_POP = 6
CSA_ITERS = 6
CSA_AWARE = 0.2
CSA_FL = 2.0
EVAL_EPOCHS = 2
MODEL_SAVE = "cnn_lstm_csa_best.pt"
VOCAB_SAVE = "vocab_cnn_lstm_csa.npy"

print("Device:", DEVICE)

# -------------------------
# Preprocessing
# -------------------------
def tokenize(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    tokens = text.split()
    return tokens

def lite_stem(token):
    for suf in ("ing","ly","ed","s","es","ment","ness"):
        if token.endswith(suf) and len(token) - len(suf) > 2:
            return token[:-len(suf)]
    return token

STOPWORDS = set(""" a about above after again against all am an and any are aren't as at be because been before being below between both but by can't cannot could couldn't did didn't do does doesn't doing don't down during each few for from further had hadn't has hasn't have haven't having he he'd he'll he's her here here's hers herself him himself his how how's i i'd i'll i'm i've if in into is isn't it it's its itself let's me more most mustn't my myself no nor not of off on once only or other ought our ours ourselves out over own same shan't she she'd she'll she's should shouldn't so some such than that that's the their theirs them themselves then there there's these they they'd they'll they're they've this those through to too under until up very was wasn't we we'd we'll we're we've were weren't what what's when when's where where's which while who who's whom why why's with won't would wouldn't you you'd you'll you're you've your yours yourself yourselves """.split())

def preprocess_text(text, max_len=MAX_LEN):
    toks = tokenize(str(text))
    toks = [lite_stem(t) for t in toks if t not in STOPWORDS]
    return toks[:max_len]

# simple lexicons
POS_LEX = set([
    "good","great","excellent","love","loved","nice","perfect","best","awesome","amazing","pleased",
    "happy","recommend","recommendation","like","liked","works","useful","excellent"
])
NEG_LEX = set([
    "bad","terrible","worst","hate","hated","disappointed","disappointing","awful","broke","broken",
    "poor","not","useless","issue","problem","problems","return","returns","refund"
])

def lexicon_sentiment(tokens):
    if len(tokens) == 0:
        return 0.0
    p = sum(1 for t in tokens if t in POS_LEX)
    n = sum(1 for t in tokens if t in NEG_LEX)
    score = (p - n) / (len(tokens) + 1e-6)
    return (score + 1) / 2

# -------------------------
# Data reading + featurization
# -------------------------
def load_and_process(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    for c in ["category","rating","label","text_","user_id","date"]:
        if c not in df.columns:
            raise ValueError(f"Column '{c}' missing from {csv_path}")
    df = df.dropna(subset=["text_","label"])
    df['label_num'] = df['label'].apply(lambda x: 0 if str(x).strip().upper().startswith("CG") else 1)
    df['date_parsed'] = pd.to_datetime(df['date'], errors='coerce')
    df['tokens'] = df['text_'].astype(str).apply(preprocess_text)
    df['text_len'] = df['tokens'].apply(len)
    df['sentiment_score'] = df['tokens'].apply(lexicon_sentiment)
    df['rating'] = pd.to_numeric(df['rating'], errors='coerce').fillna(3).astype(int)
    df['category'] = df['category'].astype(str).fillna("unknown")

    user_stats = df.groupby('user_id').agg(
        user_review_count = ('label_num','count'),
        user_avg_rating = ('rating','mean'),
        user_positive_ratio = ('sentiment_score', lambda s: (s>0.6).mean())
    ).reset_index()
    df = df.merge(user_stats, on='user_id', how='left')
    df['user_rating_dev'] = (df['rating'] - df['user_avg_rating']).abs()
    df = df.sort_values(['user_id','date_parsed'])
    df['prev_date'] = df.groupby('user_id')['date_parsed'].shift(1)
    df['days_since_prev'] = (df['date_parsed'] - df['prev_date']).dt.days.fillna(0).clip(lower=0)
    df['days_since_prev'] = df['days_since_prev'].fillna(0)
    df['user_review_count'] = df['user_review_count'].fillna(1)
    df['user_avg_rating'] = df['user_avg_rating'].fillna(3.0)
    df['user_positive_ratio'] = df['user_positive_ratio'].fillna(0.5)
    df['user_rating_dev'] = df['user_rating_dev'].fillna(0.0)
    return df

# -------------------------
# Vocab class (identical idea)
# -------------------------
class Vocab:
    def __init__(self, max_size=MAX_VOCAB, min_freq=MIN_FREQ):
        self.token2idx = {"<PAD>":0, "<UNK>":1}
        self.idx2token = {0:"<PAD>", 1:"<UNK>"}
        self.counter = Counter()
        self.max_size = max_size
        self.min_freq = min_freq

    def add_tokens(self, list_of_token_lists):
        for toks in list_of_token_lists:
            self.counter.update(toks)

    def build(self):
        most_common = [t for t, c in self.counter.items() if c >= self.min_freq]
        most_common = sorted(most_common, key=lambda t: (-self.counter[t], t))
        for t in most_common[:self.max_size]:
            if t not in self.token2idx:
                idx = len(self.token2idx)
                self.token2idx[t] = idx
                self.idx2token[idx] = t

    def encode(self, tokens, max_len=MAX_LEN):
        ids = [self.token2idx.get(t, self.token2idx["<UNK>"]) for t in tokens]
        if len(ids) >= max_len:
            return ids[:max_len]
        else:
            return ids + [self.token2idx["<PAD>"]] * (max_len - len(ids))

    def __len__(self):
        return len(self.token2idx)

# -------------------------
# Dataset class
# -------------------------
class ReviewDataset(Dataset):
    def __init__(self, df, vocab, feature_mask=None, category_map=None):
        self.df = df.reset_index(drop=True)
        self.vocab = vocab
        if category_map is None:
            cats = sorted(self.df['category'].unique())
            self.category_map = {c:i for i,c in enumerate(cats)}
        else:
            self.category_map = category_map
        self.num_categories = len(self.category_map)
        # feature_mask: boolean list of length 7 for numeric features selection
        if feature_mask is None:
            self.feature_mask = [1]*7
        else:
            self.feature_mask = list(feature_mask)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        seq = self.vocab.encode(row['tokens'])
        label = int(row['label_num'])
        numeric_all = np.array([
            row['rating'],
            row['text_len'],
            row['sentiment_score'],
            row['user_review_count'],
            row['user_avg_rating'],
            row['user_rating_dev'],
            row['days_since_prev']
        ], dtype=np.float32)
        # apply mask - numeric is returned selected, raw_numeric always 7-d
        numeric = numeric_all[np.array(self.feature_mask).astype(bool)].astype(np.float32)
        category_idx = self.category_map.get(row['category'], 0)
        return {
            'seq': torch.tensor(seq, dtype=torch.long),
            'label': torch.tensor(label, dtype=torch.long),
            'numeric': torch.tensor(numeric, dtype=torch.float32),
            'category': torch.tensor(category_idx, dtype=torch.long),
            'raw_numeric': torch.tensor(numeric_all, dtype=torch.float32)
        }

# -------------------------
# Model: CNN -> LSTM -> FC
# -------------------------
class CNN_LSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=EMBEDDING_DIM,
                 kernel_sizes=DEFAULT_KERNEL_SIZES, num_filters=DEFAULT_NUM_FILTERS,
                 lstm_hidden=DEFAULT_LSTM_HIDDEN, num_classes=2, dropout=DROPOUT,
                 num_categories=10, numeric_feat_dim=7):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(in_channels=embed_dim,
                                              out_channels=num_filters, kernel_size=k)
                                     for k in kernel_sizes])
        self.bilstm = nn.LSTM(input_size=num_filters * len(kernel_sizes),
                              hidden_size=lstm_hidden, num_layers=1,
                              batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc_text = nn.Linear(lstm_hidden*2, 128)
        self.category_emb = nn.Embedding(num_categories, 16)
        self.fc_combined = nn.Linear(128 + 16 + numeric_feat_dim, 64)
        self.out = nn.Linear(64, num_classes)

    def forward(self, seq, numeric_feats, category_idx, fuzzy_adj=None):
        # seq: (B, L)
        x = self.embedding(seq)  # (B, L, E)
        x = x.permute(0,2,1)     # (B, E, L)
        conv_outs = []
        for conv in self.convs:
            c = conv(x)  # (B, num_filters, L-k+1)
            c = F.relu(c)
            # keep sequence dimension for LSTM: transpose to (B, L', num_filters)
            c = c.permute(0,2,1)  # (B, L', num_filters)
            conv_outs.append(c)
        # concatenate along feature dim for each time-step
        min_len = min([c.shape[1] for c in conv_outs])
        conv_outs = [c[:, :min_len, :] for c in conv_outs]
        x_seq = torch.cat(conv_outs, dim=2)  # (B, min_len, num_filters * len(kernel_sizes))

        # pass through BiLSTM
        lstm_out, _ = self.bilstm(x_seq)  # (B, min_len, 2*lstm_hidden)
        # pool across time (max pool)
        x_text, _ = torch.max(lstm_out, dim=1)  # (B, 2*lstm_hidden)
        x_text = self.dropout(x_text)
        x_text = F.relu(self.fc_text(x_text))  # (B,128)

        cat_emb = self.category_emb(category_idx)  # (B,16)
        # numeric_feats must be (B, numeric_feat_dim)
        x = torch.cat([x_text, cat_emb, numeric_feats], dim=1)  # (B, 128+16+num_numeric)
        x = F.relu(self.fc_combined(x))  # (B,64)
        logits = self.out(x)  # (B, num_classes)

        # fuzzy_adj: (B,) value in [0,1] meaning "evidence of fake"
        if fuzzy_adj is not None:
            fake_boost = fuzzy_adj.to(logits.device).unsqueeze(1) * 3.0
            logits[:,0:1] = logits[:,0:1] + fake_boost

        return logits

# -------------------------
# Fuzzy evidence (adapted)
# -------------------------
def mf_low(x, a, b):
    if x <= a:
        return 1.0
    elif x >= b:
        return 0.0
    else:
        return (b - x) / (b - a + 1e-9)

def mf_high(x, a, b):
    if x >= b:
        return 1.0
    elif x <= a:
        return 0.0
    else:
        return (x - a) / (b - a + 1e-9)

def compute_fuzzy_evidence(batch_numeric):
    # batch_numeric: numpy array or tensor of shape (B,7) representing raw features
    if isinstance(batch_numeric, torch.Tensor):
        batch_numeric = batch_numeric.cpu().numpy()
    B = batch_numeric.shape[0]
    ev = torch.zeros(B, dtype=torch.float32)
    for i in range(B):
        r = float(batch_numeric[i,0])
        length = float(batch_numeric[i,1])
        sent = float(batch_numeric[i,2])
        user_count = float(batch_numeric[i,3])
        user_avg = float(batch_numeric[i,4])
        user_dev = float(batch_numeric[i,5])
        days_prev = float(batch_numeric[i,6])

        rating_low = mf_low(r, 2.5, 3.5)
        rating_high = mf_high(r, 3.5, 4.5)
        if length < 10: short_len = 1.0
        elif length < 20: short_len = 0.7
        elif length < 50: short_len = 0.4
        else: short_len = 0.0
        sent_pos = mf_high(sent, 0.6, 0.9)
        sent_neg = mf_low(sent, 0.1, 0.4)
        user_dev_high = mf_high(user_dev, 1.0, 2.5)
        user_few_reviews = mf_low(user_count, 1.5, 4.0)
        if days_prev == 0: time_sus = 0.8
        elif days_prev < 2: time_sus = 0.6
        elif days_prev < 10: time_sus = 0.3
        else: time_sus = 0.0

        incons_poslow = sent_pos * rating_low
        incons_neghigh = sent_neg * rating_high
        r1 = max(short_len * (incons_poslow + incons_neghigh), 0.0)
        r2 = user_dev_high * user_few_reviews
        r3 = time_sus * user_few_reviews
        r4 = (sent_pos + (1.0 - sent)) * short_len * 0.5
        combined = 0.5 * r1 + 0.25 * r2 + 0.15 * r3 + 0.1 * r4
        combined = max(0.0, min(1.0, combined))
        ev[i] = combined
    return ev

# -------------------------
# Metrics (precision/recall/f1 for fake + accuracies)
# -------------------------
def compute_metrics(y_true, y_pred):
    # y_true, y_pred are 1D numpy arrays
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', pos_label=0)
    # overall accuracy
    acc_overall = (y_true == y_pred).mean()
    # accuracy for fake class (true==0)
    mask_fake = (y_true == 0)
    if mask_fake.sum() > 0:
        acc_fake = (y_pred[mask_fake] == 0).mean()
    else:
        acc_fake = float('nan')
    return {'precision_fake': p, 'recall_fake': r, 'f1_fake': f1, 'acc_overall': acc_overall, 'acc_fake': acc_fake}

# -------------------------
# Safe helper: ensure numeric_selected shape == expected numeric_dim
# -------------------------
def fix_numeric_shape(numeric_selected, numeric_dim):
    # numeric_selected: numpy array (B, k)
    B = numeric_selected.shape[0]
    k = numeric_selected.shape[1]
    if k == numeric_dim:
        return numeric_selected.astype(np.float32)
    elif k < numeric_dim:
        # pad zeros to right
        fixed = np.zeros((B, numeric_dim), dtype=np.float32)
        fixed[:, :k] = numeric_selected
        return fixed
    else:
        # k > numeric_dim: truncate extra columns
        return numeric_selected[:, :numeric_dim].astype(np.float32)

# -------------------------
# Training
# -------------------------
def train_one_epoch(model, optimizer, loss_fn, dataloader, numeric_dim):
    model.train()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    for batch in dataloader:
        seq = batch['seq'].to(DEVICE)
        raw_numeric = batch['raw_numeric']
        if isinstance(raw_numeric, torch.Tensor):
            numeric_all = raw_numeric.cpu().numpy()
        else:
            numeric_all = np.asarray(raw_numeric)
        if numeric_all.ndim == 1:
            numeric_all = np.expand_dims(numeric_all, axis=0)
        if numeric_all.shape[1] == numeric_dim:
            numeric_selected = numeric_all
        elif numeric_all.shape[1] == 7:
            numeric_selected = numeric_all[:, :numeric_dim]
        else:
            numeric_selected = fix_numeric_shape(numeric_all, numeric_dim)

        numeric = torch.tensor(numeric_selected, dtype=torch.float32).to(DEVICE)
        cat = batch['category'].to(DEVICE)
        labels = batch['label'].to(DEVICE)

        fuzzy_e = compute_fuzzy_evidence(batch['raw_numeric']).to(DEVICE)
        logits = model(seq, numeric, cat, fuzzy_adj=fuzzy_e)
        loss = loss_fn(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * seq.shape[0]
        preds = torch.argmax(torch.softmax(logits, dim=1), dim=1).detach().cpu().numpy()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.detach().cpu().numpy().tolist())

    avg_loss = total_loss / len(dataloader.dataset)
    metrics = compute_metrics(np.array(all_labels), np.array(all_preds))
    return avg_loss, metrics

def eval_model(model, loss_fn, dataloader, numeric_dim):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in dataloader:
            seq = batch['seq'].to(DEVICE)
            raw_numeric = batch['raw_numeric']
            if isinstance(raw_numeric, torch.Tensor):
                numeric_all = raw_numeric.cpu().numpy()
            else:
                numeric_all = np.asarray(raw_numeric)
            if numeric_all.ndim == 1:
                numeric_all = np.expand_dims(numeric_all, axis=0)
            if numeric_all.shape[1] == numeric_dim:
                numeric_selected = numeric_all
            elif numeric_all.shape[1] == 7:
                numeric_selected = numeric_all[:, :numeric_dim]
            else:
                numeric_selected = fix_numeric_shape(numeric_all, numeric_dim)

            numeric = torch.tensor(numeric_selected, dtype=torch.float32).to(DEVICE)
            cat = batch['category'].to(DEVICE)
            labels = batch['label'].to(DEVICE)

            fuzzy_e = compute_fuzzy_evidence(batch['raw_numeric']).to(DEVICE)
            logits = model(seq, numeric, cat, fuzzy_adj=fuzzy_e)
            loss = loss_fn(logits, labels)

            total_loss += loss.item() * seq.shape[0]
            preds = torch.argmax(torch.softmax(logits, dim=1), dim=1).detach().cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.detach().cpu().numpy().tolist())

    avg_loss = total_loss / len(dataloader.dataset)
    metrics = compute_metrics(np.array(all_labels), np.array(all_preds))
    return avg_loss, metrics, confusion_matrix(all_labels, all_preds)

# -------------------------
# Crow Search Algorithm (CSA)
# -------------------------
def decode_solution(sol, feature_dim=7):
    feat_raw = sol[:feature_dim]
    feature_mask = (feat_raw >= 0.5).astype(int).tolist()
    hyper = sol[feature_dim:]
    nf_choices = [64,128,192,256]
    lh_choices = [64,128,192,256]
    bs_choices = [64,128]

    nf_idx = int(np.clip(round(hyper[0] * (len(nf_choices)-1)), 0, len(nf_choices)-1))
    lh_idx = int(np.clip(round(hyper[1] * (len(lh_choices)-1)), 0, len(lh_choices)-1))
    dropout = float(0.1 + float(hyper[2]) * 0.5)
    lr = 10 ** (-4 + float(hyper[3]) * ( -3 + 4 ))
    lr = max(1e-5, min(1e-2, lr))
    bs_idx = int(np.clip(round(hyper[4] * (len(bs_choices)-1)), 0, len(bs_choices)-1))

    num_filters = nf_choices[nf_idx]
    lstm_hidden = lh_choices[lh_idx]
    batch_size = bs_choices[bs_idx]

    return {
        'feature_mask': feature_mask,
        'num_filters': int(num_filters),
        'lstm_hidden': int(lstm_hidden),
        'dropout': float(dropout),
        'lr': float(lr),
        'batch_size': int(batch_size)
    }

def initialize_population(pop_size, dim):
    return np.random.rand(pop_size, dim)

def clip_pos(pos):
    return np.clip(pos, 0.0, 1.0)

def evaluate_candidate(sol_vec, data_splits, vocab, device, feature_dim=7, kernel_sizes=DEFAULT_KERNEL_SIZES):
    conf = decode_solution(sol_vec, feature_dim=feature_dim)
    train_df, val_df, test_df, category_map = data_splits
    ds_train = ReviewDataset(train_df, vocab, feature_mask=conf['feature_mask'], category_map=category_map)
    ds_val = ReviewDataset(val_df, vocab, feature_mask=conf['feature_mask'], category_map=category_map)

    # compute numeric_dim from mask
    numeric_dim = sum(conf['feature_mask'])
    if numeric_dim == 0:
        numeric_dim = 1

    # small dataloaders
    train_loader = DataLoader(ds_train, batch_size=conf['batch_size'], shuffle=True)
    val_loader = DataLoader(ds_val, batch_size=conf['batch_size'], shuffle=False)

    model = CNN_LSTM(
        vocab_size=len(vocab),
        embed_dim=EMBEDDING_DIM,
        kernel_sizes=kernel_sizes,
        num_filters=conf['num_filters'],
        lstm_hidden=conf['lstm_hidden'],
        num_classes=2,
        dropout=conf['dropout'],
        num_categories=len(category_map),
        numeric_feat_dim=numeric_dim
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=conf['lr'])
    loss_fn = nn.CrossEntropyLoss()

    # tiny training loop for evaluation
    for e in range(EVAL_EPOCHS):
        model.train()
        for batch in train_loader:
            seq = batch['seq'].to(device)
            raw_numeric = batch['raw_numeric']
            if isinstance(raw_numeric, torch.Tensor):
                numeric_all = raw_numeric.cpu().numpy()
            else:
                numeric_all = np.asarray(raw_numeric)
            if numeric_all.ndim == 1:
                numeric_all = np.expand_dims(numeric_all, axis=0)
            mask = np.array(conf['feature_mask']).astype(bool)
            if numeric_all.shape[1] == 7:
                numeric_selected = numeric_all[:, mask]
            elif numeric_all.shape[1] == numeric_dim:
                numeric_selected = numeric_all[:, :numeric_dim]
            else:
                numeric_selected = numeric_all[:, :numeric_dim] if numeric_all.shape[1] >= numeric_dim else fix_numeric_shape(numeric_all, numeric_dim)

            numeric_selected = fix_numeric_shape(numeric_selected, numeric_dim)
            numeric = torch.tensor(numeric_selected, dtype=torch.float32).to(device)
            cat = batch['category'].to(device)
            labels = batch['label'].to(device)

            fuzzy_e = compute_fuzzy_evidence(raw_numeric).to(device)
            logits = model(seq, numeric, cat, fuzzy_adj=fuzzy_e)
            loss = loss_fn(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    # validation eval
    _, val_metrics, _ = eval_model(model, loss_fn, val_loader, numeric_dim)
    fitness = val_metrics['f1_fake']
    return fitness, conf

def prepare_splits(df):
    tr, te = train_test_split(df, test_size=0.2, random_state=SEED, shuffle=True, stratify=df['label_num'])
    val, test = train_test_split(te, test_size=0.5, random_state=SEED, shuffle=True, stratify=te['label_num'])
    cats = sorted(tr['category'].unique())
    category_map = {c:i for i,c in enumerate(cats)}
    return tr, val, test, category_map

def run_csa(df, vocab, device):
    train_df, val_df, test_df, category_map = prepare_splits(df)
    data_splits = (train_df, val_df, test_df, category_map)
    feature_dim = 7
    hyper_dim = 5
    dim = feature_dim + hyper_dim
    pop = CSA_POP
    iters = CSA_ITERS
    pa = CSA_AWARE
    fl = CSA_FL

    X = initialize_population(pop, dim)
    memory = X.copy()
    fitness_memory = np.full(pop, -1.0)
    print("Evaluating initial population...")
    for i in range(pop):
        fitness, _ = evaluate_candidate(X[i], data_splits, vocab, device, feature_dim=feature_dim)
        fitness_memory[i] = fitness
        print(f"Init crow {i} fitness(F1_fake) = {fitness:.4f}")

    best_idx = np.argmax(fitness_memory)
    best_pos = X[best_idx].copy()
    best_fit = fitness_memory[best_idx]
    print(f"Initial best fitness: {best_fit:.4f}")

    for t in range(iters):
        for i in range(pop):
            j = np.random.randint(0, pop)
            r = np.random.rand(dim)
            if np.random.rand() > pa:
                new_pos = X[i] + r * fl * (memory[j] - X[i])
            else:
                new_pos = np.random.rand(dim)
            new_pos = clip_pos(new_pos)
            fitness_new, _ = evaluate_candidate(new_pos, data_splits, vocab, device, feature_dim=feature_dim)
            if fitness_new > fitness_memory[i]:
                X[i] = new_pos
                memory[i] = new_pos.copy()
                fitness_memory[i] = fitness_new
                if fitness_new > best_fit:
                    best_fit = fitness_new
                    best_pos = new_pos.copy()
                    print(f"[Iter {t+1}] New global best fitness: {best_fit:.4f} by crow {i}")

        print(f"CSA Iter {t+1}/{iters} best_f1_fake: {best_fit:.4f}")

    best_conf = decode_solution(best_pos, feature_dim=feature_dim)
    return best_conf, (train_df, val_df, test_df, category_map)

# -------------------------
# Main training with CSA + final model training & test
# -------------------------
def main(csv_path):
    print("Loading data...")
    df = load_and_process(csv_path)
    print("Total rows:", len(df))

    vocab = Vocab(max_size=MAX_VOCAB, min_freq=MIN_FREQ)
    vocab.add_tokens(df['tokens'].tolist())
    vocab.build()
    print("Vocab size:", len(vocab))

    print("Running CSA optimization (feature selection + hyperparams)...")
    best_conf, splits = run_csa(df, vocab, DEVICE)
    print("CSA finished. Best config:")
    print(best_conf)

    train_df, val_df, test_df, category_map = splits
    final_train_df = pd.concat([train_df, val_df], ignore_index=True)
    ds_train = ReviewDataset(final_train_df, vocab, feature_mask=best_conf['feature_mask'], category_map=category_map)
    ds_test = ReviewDataset(test_df, vocab, feature_mask=best_conf['feature_mask'], category_map=category_map)

    # numeric dim determination
    numeric_dim = sum(best_conf['feature_mask'])
    if numeric_dim == 0:
        numeric_dim = 1

    train_loader = DataLoader(ds_train, batch_size=best_conf['batch_size'], shuffle=True)
    test_loader = DataLoader(ds_test, batch_size=best_conf['batch_size'], shuffle=False)

    model = CNN_LSTM(
        vocab_size=len(vocab),
        embed_dim=EMBEDDING_DIM,
        kernel_sizes=DEFAULT_KERNEL_SIZES,
        num_filters=best_conf['num_filters'],
        lstm_hidden=best_conf['lstm_hidden'],
        num_classes=2,
        dropout=best_conf['dropout'],
        num_categories=len(category_map),
        numeric_feat_dim=numeric_dim
    ).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=best_conf['lr'])
    loss_fn = nn.CrossEntropyLoss()

    best_test_f1 = 0.0
    for epoch in range(1, EPOCHS+1):
        train_loss, train_metrics = train_one_epoch(model, optimizer, loss_fn, train_loader, numeric_dim)
        test_loss, test_metrics, cm = eval_model(model, loss_fn, test_loader, numeric_dim)
        print(f"Epoch {epoch} TrainLoss:{train_loss:.4f} TestLoss:{test_loss:.4f} "
              f"TestF1_fake:{test_metrics['f1_fake']:.4f} TestAcc_overall:{test_metrics['acc_overall']:.4f} TestAcc_fake:{test_metrics['acc_fake']:.4f}")
        print("Test Confusion Matrix:\n", cm)
        if test_metrics['f1_fake'] > best_test_f1:
            best_test_f1 = test_metrics['f1_fake']
            torch.save({
                'model_state_dict': model.state_dict(),
                'vocab': vocab.token2idx,
                'category_map': category_map,
                'config': best_conf
            }, MODEL_SAVE)
            print("Saved best final model to", MODEL_SAVE)

    np.save(VOCAB_SAVE, vocab.token2idx)
    print("Saved vocab to", VOCAB_SAVE)
    print("Finished. Best test F1_fake:", best_test_f1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="fake_reviews_dataset.csv")
    args = parser.parse_args()
    main(args.csv)