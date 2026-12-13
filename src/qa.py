import json
import re
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModelForQuestionAnswering, Trainer, TrainingArguments, DataCollatorWithPadding, set_seed
from .metrics import evaluate

model_name = 'cointegrated/rubert-tiny2'
max_length = 384
stride = 128
max_answer_length = 32

question = 'Какую максимальную цену покупатель готов заплатить?'

def format_context(messages):
    parts = []
    buyer_spans = []
    position = 0

    for m in messages:
        prefix = 'продавец: ' if m['side'] else 'покупатель: '
        text = m['text']
        start = position + len(prefix)

        if not m['side']:
            buyer_spans.append((start, start + len(text)))

        part = prefix + text + '\n'
        parts.append(part)
        position += len(part)

    return ''.join(parts), buyer_spans

def find_answer_spans(context, buyer_spans, target):
    if target == 'NONE':
        return []

    spans = []

    for start, end in buyer_spans:
        for match in re.finditer(re.escape(target), context[start:end]):
            spans.append((start + match.start(), start + match.end()))

    return spans

def prepare_features(df, tokenizer, labeled=True):
    questions = (question + ' Категория: ' + df['vertical']).tolist()
    encoded = tokenizer(questions, df['context'].tolist(), truncation='only_second', max_length=max_length, stride=stride, return_overflowing_tokens=True, return_offsets_mapping=True)

    sample_mapping = encoded.pop('overflow_to_sample_mapping')
    offsets = encoded.pop('offset_mapping')

    features = []
    metadata = []

    for i, sample_idx in enumerate(sample_mapping):
        row = df.iloc[sample_idx]
        sequence_ids = encoded.sequence_ids(i)
        cls_idx = encoded['input_ids'][i].index(tokenizer.cls_token_id)

        context_offsets = [offset if sid == 1 else None for offset, sid in zip(offsets[i], sequence_ids)]
        item = {key: value[i] for key, value in encoded.items()}

        if labeled:
            start_pos = end_pos = cls_idx

            for start, end in row['answer_spans']:
                starts = [j for j, o in enumerate(context_offsets) if o is not None and o[0] == start]
                ends = [j for j, o in enumerate(context_offsets) if o is not None and o[1] == end]

                if starts and ends and starts[0] <= ends[-1]:
                    start_pos, end_pos = starts[0], ends[-1]
                    break

            item['start_positions'] = start_pos
            item['end_positions'] = end_pos

        features.append(item)
        metadata.append({'sample_idx': sample_idx, 'offsets': context_offsets, 'cls_idx': cls_idx})

    return features, metadata

class QADataset(Dataset):
    def __init__(self, features):
        self.features = features

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx]

def decode_predictions(predictions, metadata, dialogues):
    start_logits, end_logits = predictions
    best = {}

    for i, meta in enumerate(metadata):
        idx = meta['sample_idx']
        row = dialogues.iloc[idx]
        offsets = meta['offsets']
        cls = meta['cls_idx']
        null_score = start_logits[i, cls] + end_logits[i, cls]

        for left, right in row['buyer_spans']:
            positions = [j for j, o in enumerate(offsets) if o is not None and left <= o[0] < o[1] <= right]

            if not positions:
                continue

            positions = np.array(positions)
            scores = start_logits[i, positions][:, None] + end_logits[i, positions][None, :]
            distance = positions[None, :] - positions[:, None]
            scores = np.where((distance >= 0) & (distance < max_answer_length), scores, -np.inf)

            s, e = np.unravel_index(scores.argmax(), scores.shape)
            start, end = offsets[positions[s]][0], offsets[positions[e]][1]
            price = row['context'][start:end]
            score = float(scores[s, e] - null_score)

            if idx not in best or score > best[idx][1]:
                best[idx] = (price, score)

    result = dialogues[['chat_id', 'vertical']].copy()

    if 'target' in dialogues.columns:
        result['target'] = dialogues['target']

    result['candidate'] = [best.get(i, ('NONE', -np.inf))[0] for i in range(len(dialogues))]
    result['score'] = [best.get(i, ('NONE', -np.inf))[1] for i in range(len(dialogues))]

    return result

def apply_threshold(df, threshold=0):
    result = df.copy()
    result['prediction'] = np.where(result['score'] >= threshold, result['candidate'], 'NONE')
    return result

def prepare_dialogues(df, labeled=True):
    df = df.copy().reset_index(drop=True)
    df['messages'] = df['payload'].apply(json.loads)
    formatted = df['messages'].apply(format_context)
    df['context'] = formatted.str[0]
    df['buyer_spans'] = formatted.str[1]
    if labeled:
        df['answer_spans'] = df.apply(lambda x: find_answer_spans(x['context'], x['buyer_spans'], x['target']), axis=1)
    return df

def make_training_args(output_dir, random_state=42):
    return TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=3,
        learning_rate=3e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        gradient_accumulation_steps=2,
        weight_decay=0.01,
        warmup_ratio=0.1,
        eval_strategy='epoch',
        save_strategy='epoch',
        logging_steps=100,
        load_best_model_at_end=True,
        metric_for_best_model='macro_f1',
        greater_is_better=True,
        save_total_limit=1,
        dataloader_pin_memory=False,
        fp16=False,
        report_to='none',
        seed=random_state
    )

def train_qa_model(train, val, output_dir, checkpoint_dir, random_state=42):
    set_seed(random_state)
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(model_name, use_safetensors=True)
    train = prepare_dialogues(train)
    val = prepare_dialogues(val)
    train = train[train['target'].eq('NONE') | train['answer_spans'].str.len().gt(0)].reset_index(drop=True)
    train_features, train_meta = prepare_features(train, tokenizer)
    val_features, val_meta = prepare_features(val, tokenizer)
    aligned = {m['sample_idx'] for f, m in zip(train_features, train_meta) if f['start_positions'] != m['cls_idx']}
    unaligned = set(train.index[train['target'].ne('NONE')]) - aligned
    train_features = [f for f, m in zip(train_features, train_meta) if m['sample_idx'] not in unaligned]
    def compute_metrics(eval_pred):
        decoded = decode_predictions(eval_pred.predictions, val_meta, val)
        return {'macro_f1': float(evaluate(apply_threshold(decoded))['macro_f1'])}
    trainer = Trainer(model=model, args=make_training_args(checkpoint_dir, random_state), train_dataset=QADataset(train_features), eval_dataset=QADataset(val_features), data_collator=DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8), compute_metrics=compute_metrics)
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    return trainer, tokenizer

def predict_qa(trainer, tokenizer, dialogues):
    df = prepare_dialogues(dialogues, labeled=False)
    features, metadata = prepare_features(df, tokenizer, labeled=False)
    old_metrics = trainer.compute_metrics
    try:
        trainer.compute_metrics = None
        output = trainer.predict(QADataset(features))
    finally:
        trainer.compute_metrics = old_metrics
    return decode_predictions(output.predictions, metadata, df)
