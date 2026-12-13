import numpy as np
import pandas as pd

def calculate_f1(df):
    p = df['prediction'].ne('NONE').sum()
    t = df['target'].ne('NONE').sum()
    c = (df['prediction'].eq(df['target']) & df['target'].ne('NONE')).sum()
    return 2 * c / (p + t) if p + t > 0 else 0.0

def evaluate(df):
    scores = {vertical: calculate_f1(group) for vertical, group in df.groupby('vertical')}
    scores['macro_f1'] = np.mean(list(scores.values()))
    return pd.Series(scores)

def error_summary(df):
    return pd.Series({
        'correct price': (df['target'].eq(df['prediction']) & df['target'].ne('NONE')).sum(),
        'correct none': (df['target'].eq('NONE') & df['prediction'].eq('NONE')).sum(),
        'false positive': (df['target'].eq('NONE') & df['prediction'].ne('NONE')).sum(),
        'false negative': (df['target'].ne('NONE') & df['prediction'].eq('NONE')).sum(),
        'wrong price': (df['target'].ne('NONE') & df['prediction'].ne('NONE') & df['target'].ne(df['prediction'])).sum()
    })
