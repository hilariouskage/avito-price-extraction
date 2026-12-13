import numpy as np

def predict_hybrid(df, lr_threshold=0.25, qa_threshold=1, confidence=0.5):
    result = df.copy()
    result['prediction'] = np.where(result['lr_score'] >= lr_threshold, result['lr_candidate'], 'NONE')
    mask = (result['lr_score'] < confidence) & (result['qa_score'] >= qa_threshold)
    result.loc[mask, 'prediction'] = result.loc[mask, 'qa_candidate']
    return result

def combine(qa_decoded, lr_best):
    result = qa_decoded.rename(columns={'candidate': 'qa_candidate', 'score': 'qa_score'}).merge(lr_best, on='chat_id', how='left', validate='one_to_one')
    result['lr_candidate'] = result['lr_candidate'].fillna('NONE')
    result['lr_score'] = result['lr_score'].fillna(0)
    return predict_hybrid(result)
