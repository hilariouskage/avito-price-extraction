import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

def build_lr(random_state=42):
    features = ColumnTransformer([
        ('word', TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), 'text'),
        ('char', TfidfVectorizer(analyzer='char', ngram_range=(2, 5), min_df=3, sublinear_tf=True), 'text'),
        ('candidate', TfidfVectorizer(analyzer='char', ngram_range=(1, 4), min_df=2), 'candidate')
    ])
    model_v2 = Pipeline([
        ('features', features),
        ('lr', LogisticRegression(max_iter=1000, random_state=random_state))
    ])
    return model_v2

def best_lr(model, candidates):
    if candidates.empty:
        return pd.DataFrame(columns=['chat_id', 'lr_candidate', 'lr_score'])
    result = candidates.copy()
    result['probability'] = model.predict_proba(result[['text', 'candidate']])[:, 1]
    best = result.loc[result.groupby('chat_id')['probability'].idxmax(), ['chat_id', 'candidate', 'probability']]
    return best.rename(columns={'candidate': 'lr_candidate', 'probability': 'lr_score'})
