import os
import re
import math
import random
import argparse
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from collections import Counter, defaultdict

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
NUM_FILTERS = 100
KERNEL_SIZES = [3,4,5]
DROPOUT = 0.5
BATCH_SIZE = 128
LR = 1e-3
EPOCHS = 45
MAX_VOCAB = 50000
MIN_FREQ = 2
MAX_LEN = 200
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_SAVE_PATH = "fo_cnn_fuzzy.pt"
VOCAB_SAVE_PATH = "vocab.npy"

print("Device:", DEVICE)

# -------------------------
# Utility text functions
# -------------------------
def tokenize(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    tokens = text.split()
    return tokens

# minimal stemmer (remove common endings)
def lite_stem(token):
    for suf in ("ing","ly","ed","s","es","ment","ness"):
        if token.endswith(suf) and len(token) - len(suf) > 2:
            return token[:-len(suf)]
    return token

# small english stopword list
STOPWORDS = set("""
a about above after again against all am an and any are aren't as at be because been 
before being below between both but by can't cannot could couldn't did didn't do does 
doesn't doing don't down during each few for from further had hadn't has hasn't have 
haven't having he he'd he'll he's her here here's hers herself him himself his how how's 
i i'd i'll i'm i've if in into is isn't it it's its itself let's me more most mustn't my 
myself no nor not of off on once only or other ought our ours ourselves out over own same 
shan't she she'd she'll she's should shouldn't so some such than that that's the their 
theirs them themselves then there there's these they they'd they'll they're they've this 
those through to too under until up very was wasn't we we'd we'll we're we've were weren't 
what what's when when's where where's which while who who's whom why why's with won't would 
wouldn't you you'd you'll you're you've your yours yourself yourselves
""".split())

def preprocess_text(text):
    toks = tokenize(str(text))
    toks = [lite_stem(t) for t in toks if t not in STOPWORDS]
    return toks[:MAX_LEN]

# -------------------------
# Small sentiment lexicons
# -------------------------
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

    # basic cleanup
    df = df.dropna(subset=["text_","label"])
    df['label_num'] = df['label'].apply(lambda x: 0 if str(x).strip().upper().startswith("CG") else 1)
    df['date_parsed'] = pd.to_datetime(df['date'], errors='coerce')

    # preprocess text tokens & sentiment
    df['tokens'] = df['text_'].astype(str).apply(preprocess_text)
    df['text_len'] = df['tokens'].apply(len)
    df['sentiment_score'] = df['tokens'].apply(lexicon_sentiment)
    df['rating'] = pd.to_numeric(df['rating'], errors='coerce').fillna(3).astype(int)
    df['category'] = df['category'].astype(str).fillna("unknown")

    # user profiling: group stats per user
    user_stats = df.groupby('user_id').agg(
        user_review_count = ('label_num','count'),
        user_avg_rating = ('rating','mean'),
        user_positive_ratio = ('sentiment_score', lambda s: (s>0.6).mean())
    ).reset_index()
    df = df.merge(user_stats, on='user_id', how='left')

    # user deviation: abs(rating - user_avg_rating)
    df['user_rating_dev'] = (df['rating'] - df['user_avg_rating']).abs()

    # time-based features: days since user's previous review (sorted)
    df = df.sort_values(['user_id','date_parsed'])
    df['prev_date'] = df.groupby('user_id')['date_parsed'].shift(1)
    df['days_since_prev'] = (df['date_parsed'] - df['prev_date']).dt.days.fillna(0).clip(lower=0)

    # fill NaNs with zeros
    df['days_since_prev'] = df['days_since_prev'].fillna(0)
    df['user_review_count'] = df['user_review_count'].fillna(1)
    df['user_avg_rating'] = df['user_avg_rating'].fillna(3.0)
    df['user_positive_ratio'] = df['user_positive_ratio'].fillna(0.5)
    df['user_rating_dev'] = df['user_rating_dev'].fillna(0.0)

    return df

# -------------------------
# Vocabulary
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
    def __init__(self, df, vocab, category_map=None):
        self.df = df.reset_index(drop=True)
        self.vocab = vocab
        if category_map is None:
            cats = sorted(self.df['category'].unique())
            self.category_map = {c:i for i,c in enumerate(cats)}
        else:
            self.category_map = category_map
        self.num_categories = len(self.category_map)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        seq = self.vocab.encode(row['tokens'])
        label = int(row['label_num'])
        numeric_feats = np.array([
            row['rating'],
            row['text_len'],
            row['sentiment_score'],
            row['user_review_count'],
            row['user_avg_rating'],
            row['user_rating_dev'],
            row['days_since_prev']
        ], dtype=np.float32)
        category_idx = self.category_map.get(row['category'], 0)
        return {
            'seq': torch.tensor(seq, dtype=torch.long),
            'label': torch.tensor(label, dtype=torch.long),
            'numeric': torch.tensor(numeric_feats, dtype=torch.float32),
            'category': torch.tensor(category_idx, dtype=torch.long),
            'raw_sentiment': float(row['sentiment_score']),
            'raw_rating': float(row['rating']),
            'text_len': int(row['text_len'])
        }

# -------------------------
# CNN + FC
# -------------------------
class TextCNN(nn.Module):
    def __init__(self, vocab_size, embed_dim=EMBEDDING_DIM, kernel_sizes=KERNEL_SIZES, num_filters=NUM_FILTERS, num_classes=2, dropout=DROPOUT, num_categories=10, numeric_feat_dim=7):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(in_channels=embed_dim, out_channels=num_filters, kernel_size=k) for k in kernel_sizes])
        self.dropout = nn.Dropout(dropout)
        self.fc_text = nn.Linear(num_filters * len(kernel_sizes), 128)
        self.category_emb = nn.Embedding(num_categories, 16)
        self.fc_combined = nn.Linear(128 + 16 + numeric_feat_dim, 64)
        self.out = nn.Linear(64, num_classes)

    def forward(self, seq, numeric_feats, category_idx, fuzzy_adj=None):
        x = self.embedding(seq)
        x = x.permute(0,2,1)
        conv_outs = []
        for conv in self.convs:
            c = conv(x)
            c = F.relu(c)
            c = F.max_pool1d(c, kernel_size=c.shape[2])
            c = c.squeeze(2)
            conv_outs.append(c)
        x_text = torch.cat(conv_outs, dim=1)
        x_text = self.dropout(x_text)
        x_text = F.relu(self.fc_text(x_text)) 

        cat_emb = self.category_emb(category_idx)
        x = torch.cat([x_text, cat_emb, numeric_feats], dim=1)
        x = F.relu(self.fc_combined(x))
        logits = self.out(x)
        if fuzzy_adj is not None:
            fake_boost = fuzzy_adj.to(logits.device).unsqueeze(1) * 3.0
            logits[:,0:1] = logits[:,0:1] + fake_boost

        return logits

# -------------------------
# Fuzzy logic implementation
# -------------------------
def mf_low(x, a, b):
    # triangular: peak at a, decrease to 0 at b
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

def mf_medium(x, a, b, c):
    # triangular peak at b
    if x <= a or x >= c:
        return 0.0
    elif x == b:
        return 1.0
    elif x < b:
        return (x - a) / (b - a + 1e-9)
    else:
        return (c - x) / (c - b + 1e-9)

def compute_fuzzy_evidence(batch_numeric, batch_meta):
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

        short_len = mf_high(100.0 - length, 40.0, 150.0)
        if length < 10: short_len = 1.0
        elif length < 20: short_len = 0.7
        elif length < 50: short_len = 0.4
        else: short_len = 0.0

        sent_pos = mf_high(sent, 0.6, 0.9)
        sent_neg = mf_low(sent, 0.1, 0.4)

        user_dev_high = mf_high(user_dev, 1.0, 2.5)
        user_few_reviews = mf_low(user_count, 1.5, 4.0)

        # time-based: many reviews in short period -> suspicious
        time_sus = 0.0
        if days_prev == 0:
            time_sus = 0.8
        elif days_prev < 2:
            time_sus = 0.6
        elif days_prev < 10:
            time_sus = 0.3
        else:
            time_sus = 0.0

        r1 = 0.0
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
# Training / Evaluation utils
# -------------------------
def compute_metrics(y_true, y_pred):
    p, r, f1, s = precision_recall_fscore_support(y_true, y_pred, average='binary', pos_label=0)
    return {'precision_fake': p, 'recall_fake': r, 'f1_fake': f1}

def train_loop(model, optimizer, loss_fn, dataloader, epoch):
    model.train()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    for batch in dataloader:
        seq = batch['seq'].to(DEVICE)
        numeric = batch['numeric'].to(DEVICE)
        cat = batch['category'].to(DEVICE)
        labels = batch['label'].to(DEVICE)
        fuzzy_e = compute_fuzzy_evidence(numeric.cpu(), None).to(DEVICE)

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
    print(f"Epoch {epoch} Train loss: {avg_loss:.4f} Precision_fake: {metrics['precision_fake']:.4f} Recall_fake: {metrics['recall_fake']:.4f} F1_fake: {metrics['f1_fake']:.4f}")
    return avg_loss, metrics

def eval_loop(model, loss_fn, dataloader, prefix="Val"):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in dataloader:
            seq = batch['seq'].to(DEVICE)
            numeric = batch['numeric'].to(DEVICE)
            cat = batch['category'].to(DEVICE)
            labels = batch['label'].to(DEVICE)

            fuzzy_e = compute_fuzzy_evidence(numeric.cpu(), None).to(DEVICE)
            logits = model(seq, numeric, cat, fuzzy_adj=fuzzy_e)
            loss = loss_fn(logits, labels)

            total_loss += loss.item() * seq.shape[0]
            preds = torch.argmax(torch.softmax(logits, dim=1), dim=1).detach().cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.detach().cpu().numpy().tolist())

    avg_loss = total_loss / len(dataloader.dataset)
    metrics = compute_metrics(np.array(all_labels), np.array(all_preds))
    cm = confusion_matrix(all_labels, all_preds)
    print(f"{prefix} loss: {avg_loss:.4f} Precision_fake: {metrics['precision_fake']:.4f} Recall_fake: {metrics['recall_fake']:.4f} F1_fake: {metrics['f1_fake']:.4f}")
    print(f"{prefix} Confusion Matrix:\n{cm}")
    return avg_loss, metrics

# -------------------------
# Main pipeline
# -------------------------
def main(csv_path="fake_reviews_dataset.csv"):
    print("Loading data...")
    df = load_and_process(csv_path)
    print("Total rows:", len(df))

    # split dataset
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=SEED, shuffle=True, stratify=df['label_num'])
    val_df, test_df = train_test_split(test_df, test_size=0.5, random_state=SEED, shuffle=True, stratify=test_df['label_num'])

    print("Train/Val/Test sizes:", len(train_df), len(val_df), len(test_df))

    # build vocab
    vocab = Vocab(max_size=MAX_VOCAB, min_freq=MIN_FREQ)
    vocab.add_tokens(train_df['tokens'].tolist())
    vocab.build()
    print("Vocab size:", len(vocab))

    dataset_train = ReviewDataset(train_df, vocab)
    dataset_val = ReviewDataset(val_df, vocab, category_map=dataset_train.category_map)
    dataset_test = ReviewDataset(test_df, vocab, category_map=dataset_train.category_map)

    train_loader = DataLoader(dataset_train, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)
    val_loader = DataLoader(dataset_val, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(dataset_test, batch_size=BATCH_SIZE, shuffle=False)

    # model
    model = TextCNN(
        vocab_size=len(vocab),
        embed_dim=EMBEDDING_DIM,
        kernel_sizes=KERNEL_SIZES,
        num_filters=NUM_FILTERS,
        num_classes=2,
        dropout=DROPOUT,
        num_categories=dataset_train.num_categories,
        numeric_feat_dim=7
    ).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()

    best_val_f1 = 0.0

    for epoch in range(1, EPOCHS+1):
        train_loop(model, optimizer, loss_fn, train_loader, epoch)
        _, val_metrics = eval_loop(model, loss_fn, val_loader, prefix="Val")
        if val_metrics['f1_fake'] > best_val_f1:
            best_val_f1 = val_metrics['f1_fake']
            torch.save({
                'model_state_dict': model.state_dict(),
                'vocab': vocab.token2idx,
                'category_map': dataset_train.category_map
            }, MODEL_SAVE_PATH)
            print("Saved best model to", MODEL_SAVE_PATH)

    print("Loading best model for test evaluation...")
    ckpt = torch.load(MODEL_SAVE_PATH, map_location=DEVICE)
    model.load_state_dict(ckpt['model_state_dict'])
    eval_loop(model, loss_fn, test_loader, prefix="Test")
    np.save(VOCAB_SAVE_PATH, vocab.token2idx)
    print("Saved vocab to", VOCAB_SAVE_PATH)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="fake_reviews_dataset.csv", help="Path to dataset CSV")
    args = parser.parse_args()
    main(args.csv)
