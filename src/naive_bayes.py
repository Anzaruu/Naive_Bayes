import numpy as np

class NaiveBayes:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.classes = None
        self.priors = None
        self.word_probs = None
        self.vocab_size = None
        
    def fit(self, X, y):
        self.classes = np.unique(y)
        n_classes = len(self.classes)
        n_samples, n_features = X.shape
        self.vocab_size = n_features
        
        self.priors = np.array([np.mean(y == c) for c in self.classes])
        self.word_probs = np.zeros((n_classes, n_features))
        
        for i, c in enumerate(self.classes):
            class_samples = X[y == c]
            word_counts = np.sum(class_samples, axis=0)
            total_words = np.sum(word_counts)
            self.word_probs[i] = (word_counts + self.alpha) / (total_words + self.alpha * n_features)
        
        return self
    
    def predict(self, X):
        log_probs = np.log(self.word_probs + 1e-10)
        log_priors = np.log(self.priors)
        
        n_samples = X.shape[0]
        n_classes = len(self.classes)
        log_posteriors = np.zeros((n_samples, n_classes))
        
        for c in range(n_classes):
            log_likelihood = np.dot(X, log_probs[c])
            log_posteriors[:, c] = log_priors[c] + log_likelihood
        
        return self.classes[np.argmax(log_posteriors, axis=1)]
    
    def predict_proba(self, X):
        log_probs = np.log(self.word_probs + 1e-10)
        log_priors = np.log(self.priors)
        
        n_samples = X.shape[0]
        n_classes = len(self.classes)
        log_posteriors = np.zeros((n_samples, n_classes))
        
        for c in range(n_classes):
            log_likelihood = np.dot(X, log_probs[c])
            log_posteriors[:, c] = log_priors[c] + log_likelihood
        
        max_log = np.max(log_posteriors, axis=1, keepdims=True)
        exp_posteriors = np.exp(log_posteriors - max_log)
        probas = exp_posteriors / np.sum(exp_posteriors, axis=1, keepdims=True)
        
        return probas