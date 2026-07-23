import pandas as pd
import re

def load_and_clean_data(filename='../data/labeled.csv'):
    df = pd.read_csv(filename, sep=',')
    
    def clean_text(text):
        text = str(text).lower()
        text = re.sub(r'https?://\S+', '', text)
        text = re.sub(r'[^а-яёa-z\s]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    df['clean'] = df['comment'].apply(clean_text)
    df = df[df['clean'] != '']
    df = df.reset_index(drop=True)
    return df