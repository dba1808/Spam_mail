"""Evaluate the saved classifier and TF-IDF on a dataset and tune probability threshold.

Usage:
  python evaluate_model.py --dataset-id Deysi/spam-detection-dataset
  or
  python evaluate_model.py --csv path/to/data.csv --text-col text --label-col label

This script will:
- load tfidf_vectorizer.pkl and classifier.pkl
- load dataset (via datasets library if dataset-id provided, else CSV)
- apply same preprocessing as training
- compute precision, recall, f1, confusion matrix
- search thresholds between 0.4 and 0.6 to maximize F1 and write config.json with best threshold
"""
import argparse
import json
import os
import re
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, accuracy_score


def clean_text(s):
    if s is None:
        return ""
    s = str(s).lower()
    s = re.sub(r'http\S+', '', s)
    s = re.sub(r'\@\w+', '', s)
    s = re.sub(r'[^a-z0-9\s]', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    STOPWORDS = {
        'i','me','my','myself','we','our','ours','ourselves','you','your','yours',
        'yourself','yourselves','he','him','his','himself','she','her','hers','herself',
        'it','its','itself','they','them','their','theirs','themselves','what','which',
        'who','whom','this','that','these','those','am','is','are','was','were','be','been',
        'being','have','has','had','having','do','does','did','doing','a','an','the','and',
        'but','if','or','because','as','until','while','of','at','by','for','with','about',
        'against','between','into','through','during','before','after','above','below','to',
        'from','up','down','in','out','on','off','over','under','again','further','then','once',
        'here','there','when','where','why','how','all','any','both','each','few','more','most',
        'other','some','such','no','nor','not','only','own','same','so','than','too','very',
        's','t','can','will','just','don','should','now'
    }
    words = [w for w in s.split() if w not in STOPWORDS]
    return " ".join(words)


def load_dataset_from_args(args):
    try:
        if args.dataset_id:
            from datasets import load_dataset
            ds = load_dataset(args.dataset_id)
            split = 'train' if 'train' in ds.keys() else list(ds.keys())[0]
            pdf = ds[split].to_pandas()
            text_col = args.text_col or 'text'
            label_col = args.label_col or 'label'
        elif args.csv:
            import pandas as pd
            pdf = pd.read_csv(args.csv)
            text_col = args.text_col
            label_col = args.label_col
        else:
            raise ValueError('Provide either --dataset-id or --csv')
    except Exception as e:
        raise
    return pdf, text_col, label_col


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset-id', help='HuggingFace dataset id, e.g. Deysi/spam-detection-dataset')
    p.add_argument('--csv', help='Path to CSV file')
    p.add_argument('--text-col', help='Text column name', default='text')
    p.add_argument('--label-col', help='Label column name', default='label')
    args = p.parse_args()

    root = Path(__file__).resolve().parent
    tfidf_path = root / 'tfidf_vectorizer.pkl'
    clf_path = root / 'classifier.pkl'
    saved_model_dir = root / 'saved_model'
    if saved_model_dir.exists():
        tfidf_path = saved_model_dir / 'tfidf_vectorizer.pkl'
        clf_path = saved_model_dir / 'classifier.pkl'

    if not tfidf_path.exists() or not clf_path.exists():
        print('Model files not found. Expected:', tfidf_path, clf_path)
        return

    tfidf = joblib.load(str(tfidf_path))
    clf = joblib.load(str(clf_path))

    pdf, text_col, label_col = load_dataset_from_args(args)
    # normalize labels to 0/1
    def standardize_label(x):
        if isinstance(x, str):
            x = x.strip().lower()
            if x in ['spam','spam.','1','true','yes']: return 1
            if x in ['ham','not_spam','not spam','0','false','no','normal']: return 0
        try:
            if int(x) == 1: return 1
            else: return 0
        except Exception:
            return 0

    texts = pdf[text_col].fillna('').astype(str).tolist()
    y = pdf[label_col].apply(standardize_label).values

    X = [clean_text(t) for t in texts]
    X_tfidf = tfidf.transform(X)

    if hasattr(clf, 'predict_proba'):
        y_prob = clf.predict_proba(X_tfidf)[:,1]
    else:
        y_prob = clf.predict(X_tfidf)

    best = {'threshold':0.5, 'f1':0}
    for th in np.arange(0.4, 0.601, 0.01):
        y_pred = (y_prob >= th).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(y, y_pred, average='binary', zero_division=0)
        if f1 > best['f1']:
            best = {'threshold': float(th), 'f1': float(f1), 'precision':float(p), 'recall':float(r)}
    print('Best threshold in [0.4,0.6]:', best)
    y_pred_best = (y_prob >= best['threshold']).astype(int)
    print('Accuracy:', accuracy_score(y, y_pred_best))
    print('Confusion matrix:\n', confusion_matrix(y, y_pred_best))
    print('Precision, Recall, F1:', precision_recall_fscore_support(y, y_pred_best, average='binary', zero_division=0))

    # Save config
    cfg = {'threshold': best['threshold']}
    saved_model_dir.mkdir(parents=True, exist_ok=True)
    with open(saved_model_dir / 'config.json', 'w') as f:
        json.dump(cfg, f)
    print('Saved config to', saved_model_dir / 'config.json')

if __name__ == '__main__':
    main()
