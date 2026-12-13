import pandas as pd

def read_dialogues(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)

def clean_train(train, val):
    train_clean = train.drop_duplicates(subset=['chat_id', 'vertical', 'payload', 'target']).copy()
    conflict_ids = train_clean.groupby('chat_id')['target'].nunique().loc[lambda x: x > 1].index
    train_clean = train_clean[~train_clean['chat_id'].isin(conflict_ids)].copy()
    overlap = train_clean['payload'].isin(val['payload'])
    return train_clean[~overlap].reset_index(drop=True)
