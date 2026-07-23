import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

import numpy as np
from data_loader import load_and_clean_data
from vectorizer import build_vocabulary, vectorize_texts
from naive_bayes import NaiveBayes
from metrics import classification_report
import re

def main():
    print("Загрузка и очистка данных...")
    df = load_and_clean_data('data/labeled.csv')
    print(f"   Загружено {len(df)} комментариев")
    
    print("Построение словаря...")
    vocab, word_to_idx = build_vocabulary(df, min_freq=2)
    print(f"   Размер словаря: {len(vocab)} слов")
    
    print("Векторизация текстов...")
    X = vectorize_texts(df, word_to_idx)
    y = df['toxic'].values.astype(int)
    print(f"   Размер матрицы X: {X.shape}")
    
    print("Разбивка на train/test (80/20)...")
    np.random.seed(42)
    indices = np.random.permutation(len(X))
    X_shuffled = X[indices]
    y_shuffled = y[indices]
    
    split = int(0.8 * len(X))
    X_train, X_test = X_shuffled[:split], X_shuffled[split:]
    y_train, y_test = y_shuffled[:split], y_shuffled[split:]
    
    print("Обучение модели...")
    model = NaiveBayes(alpha=1.0)
    model.fit(X_train, y_train)
    
    print("Предсказание...")
    y_pred = model.predict(X_test)
    
    print("Оценка качества...")
    classification_report(y_test, y_pred)
    
    print("ЗАВЕРШЕНО!")

if __name__ == "__main__":
    main()