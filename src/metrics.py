import numpy as np

def accuracy_score(y_true, y_pred):
    return np.mean(y_true == y_pred)

def precision_score(y_true, y_pred, positive_class=1):
    tp = np.sum((y_pred == positive_class) & (y_true == positive_class))
    fp = np.sum((y_pred == positive_class) & (y_true != positive_class))
    return tp / (tp + fp) if (tp + fp) > 0 else 0.0

def recall_score(y_true, y_pred, positive_class=1):
    tp = np.sum((y_pred == positive_class) & (y_true == positive_class))
    fn = np.sum((y_pred != positive_class) & (y_true == positive_class))
    return tp / (tp + fn) if (tp + fn) > 0 else 0.0

def f1_score(y_true, y_pred, positive_class=1):
    p = precision_score(y_true, y_pred, positive_class)
    r = recall_score(y_true, y_pred, positive_class)
    return 2 * (p * r) / (p + r) if (p + r) > 0 else 0.0

def classification_report(y_true, y_pred):
    classes = np.unique(y_true)
    print("-"*60)
    print("ОТЧЕТ О КЛАССИФИКАЦИИ")
    
    for c in classes:
        label = "Токсичный" if c == 1 else "Нетоксичный"
        p = precision_score(y_true, y_pred, c)
        r = recall_score(y_true, y_pred, c)
        f1 = f1_score(y_true, y_pred, c)
        support = np.sum(y_true == c)
        print(f"{label:12} | Precision: {p:.4f} | Recall: {r:.4f} | F1: {f1:.4f} | Support: {support}")
    
    print("*"*60)
    print(f"Accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print("-"*60 + "\n")