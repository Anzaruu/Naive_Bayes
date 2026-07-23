import numpy as np
from collections import Counter

def build_vocabulary(df, min_freq=2):
    word_counter = Counter()
    for text in df['clean']:
        words = text.split()
        word_counter.update(words)
    
    vocab = [word for word, count in word_counter.items() if count >= min_freq]
    word_to_idx = {word: i for i, word in enumerate(vocab)}
    return vocab, word_to_idx

def vectorize_texts(df, word_to_idx):
    n_samples = len(df)
    vocab_size = len(word_to_idx)
    X = np.zeros((n_samples, vocab_size), dtype=np.int32)
    
    for i, text in enumerate(df['clean']):
        words = set(text.split())
        for word in words:
            if word in word_to_idx:
                X[i, word_to_idx[word]] = 1
    
    return X