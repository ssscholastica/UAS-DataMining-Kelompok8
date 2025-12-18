import os
import re
import random
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, accuracy_score, roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# -------------------------
# Fix random seeds
# -------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)

# -------------------------
# Basic text preprocessing
# -------------------------
def tokenize(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    toks = text.split()
    return toks

def lite_stem(token):
    for suf in ("ing","ly","ed","s","es","ment","ness"):
        if token.endswith(suf) and len(token) - len(suf) > 2:
            return token[:-len(suf)]
    return token

STOPWORDS = set("""a about above after again against all am an and any are arent as at be because been 
before being below between both but by cant cannot could couldnt did didnt do does doesnt doing dont 
down during each few for from further had hadnt has hasnt have havent having he hed hell hes her here 
heres hers herself him himself his how hows i id ill im ive if in into is isnt it its itself lets me 
more most mustnt my myself no nor not of off on once only or other ought our ours ourselves out over 
own same shant she shed shell shes should shouldnt so some such than that thats the their theirs them 
themselves then there theres these they theyd theyll theyre theyve this those through to too under until 
up very was wasnt we wed well weve were werent what whats when whens where wheres which while who whos whom 
why whys with wont would wouldnt you youd youll youre youve your yours yourself yourselves""".split())

def preprocess_text(text):
    toks = tokenize(str(text))
    toks = [lite_stem(t) for t in toks if t not in STOPWORDS]
    return " ".join(toks)

# -------------------------
# Data loading and processing
# -------------------------
def load_and_process(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    for c in ["category","rating","label","text_","user_id","date"]:
        if c not in df.columns:
            raise ValueError(f"Column '{c}' missing from CSV")
    df = df.dropna(subset=["text_","label"])
    df['label_num'] = df['label'].apply(lambda x: 0 if str(x).strip().upper().startswith("CG") else 1)
    df = df.sort_values(['user_id','date'])
    df['text_clean'] = df['text_'].astype(str).map(preprocess_text)
    return df

# -------------------------
# Dataset for bag-of-words / TF-IDF + numeric features
# -------------------------
class ReviewBOWDataset(Dataset):
    def __init__(self, X_bow, numeric_feats, y):
        self.X = X_bow
        self.numeric = numeric_feats
        self.y = y

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return {
            'bow': torch.tensor(self.X[idx].toarray(), dtype=torch.float32).squeeze(0),
            'numeric': torch.tensor(self.numeric[idx], dtype=torch.float32),
            'label': torch.tensor(int(self.y[idx]), dtype=torch.long)
        }

# -------------------------
# Elman RNN / Simple feed-forward on BOW features
# -------------------------
class ElmanNN(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, dropout=0.5, num_classes=2, numeric_dim=0):
        super().__init__()
        self.fc1 = nn.Linear(input_dim + numeric_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc_out = nn.Linear(hidden_dim, num_classes)

    def forward(self, bow_feats, numeric_feats=None):
        if numeric_feats is not None:
            x = torch.cat([bow_feats, numeric_feats], dim=1)
        else:
            x = bow_feats
        h = torch.relu(self.fc1(x))
        h = self.dropout(h)
        logits = self.fc_out(h)
        return logits

# -------------------------
# Training & evaluation helper
# -------------------------
def train_epoch(model, optimizer, loss_fn, loader):
    model.train()
    total_loss = 0.0
    for batch in loader:
        bow = batch['bow'].to(DEVICE)
        numeric = batch['numeric'].to(DEVICE)
        labels = batch['label'].to(DEVICE)
        logits = model(bow, numeric)
        loss = loss_fn(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * bow.shape[0]
    return total_loss / len(loader.dataset)

def eval_model(model, loader):
    model.eval()
    ys, ys_pred = [], []
    with torch.no_grad():
        for batch in loader:
            bow = batch['bow'].to(DEVICE)
            numeric = batch['numeric'].to(DEVICE)
            labels = batch['label'].cpu().numpy()
            logits = model(bow, numeric)
            preds = torch.argmax(torch.softmax(logits, dim=1), dim=1).cpu().numpy()
            ys.extend(labels.tolist())
            ys_pred.extend(preds.tolist())
    precision, recall, f1, _ = precision_recall_fscore_support(ys, ys_pred, average='binary', pos_label=0)
    acc = accuracy_score(ys, ys_pred)
    cm = confusion_matrix(ys, ys_pred)
    try:
        auc = roc_auc_score([1 if y==0 else 0 for y in ys],
                            [1 if p==0 else 0 for p in ys_pred])
    except:
        auc = None
    return {'precision_fake': precision, 'recall_fake': recall, 'f1_fake': f1, 'acc': acc, 'auc_fake_cls': auc, 'cm': cm}

# -------------------------
# Bat Algorithm for hyperparameter / feature-selection search
# -------------------------
def objective_config_score(config, train_df, val_df, vectorizer, base_numeric, rng_seed=SEED):
    max_feat = config['max_features']
    hidden = config['hidden']
    lr = config['lr']
    dropout = config['dropout']

    vect = TfidfVectorizer(max_features=max_feat)
    X_train = vect.fit_transform(train_df['text_clean'])
    X_val = vect.transform(val_df['text_clean'])
    X_train = X_train
    X_val = X_val

    ds_train = ReviewBOWDataset(X_train, np.zeros((X_train.shape[0], 0)), train_df['label_num'].values)
    ds_val   = ReviewBOWDataset(X_val,   np.zeros((X_val.shape[0],   0)), val_df['label_num'].values)
    loader_train = DataLoader(ds_train, batch_size=128, shuffle=True)
    loader_val   = DataLoader(ds_val,   batch_size=128, shuffle=False)

    model = ElmanNN(input_dim=X_train.shape[1], hidden_dim=hidden,
                    dropout=dropout, numeric_dim=0).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    for ep in range(config.get('epochs_per_eval', 5)):
        train_epoch(model, optimizer, loss_fn, loader_train)
    metrics = eval_model(model, loader_val)
    return metrics['f1_fake']

def bat_search(train_df, val_df, param_bounds, n_bats=10, n_iter=15):
    bats = []
    velocities = []
    fitness = []
    for i in range(n_bats):
        bat = {
            'max_features': random.randint(param_bounds['max_features'][0], param_bounds['max_features'][1]),
            'hidden': random.randint(param_bounds['hidden'][0], param_bounds['hidden'][1]),
            'lr': random.uniform(param_bounds['lr'][0], param_bounds['lr'][1]),
            'dropout': random.uniform(param_bounds['dropout'][0], param_bounds['dropout'][1]),
        }
        bats.append(bat)
        velocities.append({k:0.0 for k in bat})
        fitness.append(-np.inf)

    best_idx = 0
    best_fit = -np.inf
    best_bat = None

    for i, bat in enumerate(bats):
        f = objective_config_score(bat, train_df, val_df, None, None)
        fitness[i] = f
        if f > best_fit:
            best_fit = f
            best_bat = bat.copy()
    print("Initial best config:", best_bat, "F1:", best_fit)

    A = 0.9
    r = 0.1
    for t in range(n_iter):
        for i in range(n_bats):
            for k in bats[i]:
                v = velocities[i][k]
                beta = random.random()
                v = v + beta * (bats[i][k] - best_bat[k])
                velocities[i][k] = v
                bats[i][k] = bats[i][k] + v
            bats[i]['max_features'] = int(np.clip(round(bats[i]['max_features']),
                                                  param_bounds['max_features'][0],
                                                  param_bounds['max_features'][1]))
            bats[i]['hidden'] = int(np.clip(round(bats[i]['hidden']),
                                            param_bounds['hidden'][0],
                                            param_bounds['hidden'][1]))
            bats[i]['lr'] = float(np.clip(bats[i]['lr'],
                                          param_bounds['lr'][0],
                                          param_bounds['lr'][1]))
            bats[i]['dropout'] = float(np.clip(bats[i]['dropout'],
                                               param_bounds['dropout'][0],
                                               param_bounds['dropout'][1]))

            if random.random() > r:
                cand = best_bat.copy()
                cand['max_features'] = int(np.clip(cand['max_features'] + random.randint(-50,50),
                                                   param_bounds['max_features'][0],
                                                   param_bounds['max_features'][1]))
                cand['hidden'] = int(np.clip(cand['hidden'] + random.randint(-10,10),
                                             param_bounds['hidden'][0],
                                             param_bounds['hidden'][1]))
                cand['lr'] = float(np.clip(cand['lr'] * (1 + random.uniform(-0.2,0.2)),
                                           param_bounds['lr'][0],
                                           param_bounds['lr'][1]))
                cand['dropout'] = float(np.clip(cand['dropout'] + random.uniform(-0.1,0.1),
                                                param_bounds['dropout'][0],
                                                param_bounds['dropout'][1]))
            else:
                cand = bats[i]

            f_cand = objective_config_score(cand, train_df, val_df, None, None)
            if f_cand > fitness[i] and random.random() < A:
                bats[i] = cand
                fitness[i] = f_cand
            if f_cand > best_fit:
                best_fit = f_cand
                best_bat = cand.copy()
        A *= 0.98
        r = min(0.9, r * 1.05)
        print(f"Iter {t+1}/{n_iter} best so far: {best_bat}  F1: {best_fit:.4f}")
    return best_bat, best_fit

# -------------------------
# Full pipeline: load, split, search, train, test
# -------------------------
def main(csv_path, test_size=0.2, val_size=0.1):
    df = load_and_process(csv_path)
    train_val, test = train_test_split(df, test_size=test_size, random_state=SEED, stratify=df['label_num'])
    train, val = train_test_split(train_val, test_size=val_size/(1-test_size), 
                                  random_state=SEED, stratify=train_val['label_num'])
    print("Sizes: train", len(train), "val", len(val), "test", len(test))

    param_bounds = {
        'max_features': (500, 5000),
        'hidden': (32, 256),
        'lr': (1e-4, 1e-2),
        'dropout': (0.1, 0.7),
    }
    best_config, best_f1 = bat_search(train, val, param_bounds,
                                      n_bats=8, n_iter=10)  # adjust based on resource
    print("Best config found:", best_config, "with F1_fake:", best_f1)

    # Build final model with best config
    vect = TfidfVectorizer(max_features=best_config['max_features'])
    X_train = vect.fit_transform(train['text_clean'])
    X_val   = vect.transform(val['text_clean'])
    X_test  = vect.transform(test['text_clean'])

    ds_train = ReviewBOWDataset(X_train, np.zeros((X_train.shape[0],0)), train['label_num'].values)
    ds_val   = ReviewBOWDataset(X_val,   np.zeros((X_val.shape[0],0)),   val['label_num'].values)
    ds_test  = ReviewBOWDataset(X_test,  np.zeros((X_test.shape[0],0)),  test['label_num'].values)

    loader_train = DataLoader(ds_train, batch_size=128, shuffle=True)
    loader_val   = DataLoader(ds_val,   batch_size=128, shuffle=False)
    loader_test  = DataLoader(ds_test,  batch_size=128, shuffle=False)

    model = ElmanNN(input_dim=X_train.shape[1],
                    hidden_dim=best_config['hidden'],
                    dropout=best_config['dropout'],
                    numeric_dim=0).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=best_config['lr'])
    loss_fn = nn.CrossEntropyLoss()

    N_EPOCHS = 10
    for ep in range(1, N_EPOCHS+1):
        loss = train_epoch(model, optimizer, loss_fn, loader_train)
        print(f"[Epoch {ep}] train loss: {loss:.4f}")
        val_metrics = eval_model(model, loader_val)
        print("  Val metrics:", val_metrics)

    print("=== Final evaluation on TEST set ===")
    test_metrics = eval_model(model, loader_test)
    print("TEST metrics:", test_metrics)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="fake_reviews_dataset.csv",
                        help="Path to dataset CSV")
    args = parser.parse_args()
    main(args.csv)
