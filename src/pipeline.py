import argparse
import json
from pathlib import Path
import joblib
from transformers import AutoTokenizer, AutoModelForQuestionAnswering, Trainer, TrainingArguments, DataCollatorWithPadding
from .preprocessing import read_dialogues, clean_train
from .candidates import make_candidates
from .lr import build_lr, best_lr
from .qa import train_qa_model, predict_qa
from .hybrid import combine
from .metrics import evaluate

def main():
    parser = argparse.ArgumentParser(description='Avito price extraction')
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--models-dir', type=Path, default=Path('models'))
    parser.add_argument('--checkpoint-dir', type=Path, default=Path('checkpoints/pipeline_qa'))
    parser.add_argument('--output', type=Path, default=Path('answer.csv'))
    parser.add_argument('--predict-only', action='store_true')
    args = parser.parse_args()
    args.models_dir.mkdir(parents=True, exist_ok=True)
    test = read_dialogues(args.data_dir / 'test.csv')
    qa_path = args.models_dir / 'extractive_qa'
    if args.predict_only:
        lr = joblib.load(args.models_dir / 'lr_v2.joblib')['model']
        tokenizer = AutoTokenizer.from_pretrained(qa_path, use_fast=True)
        model = AutoModelForQuestionAnswering.from_pretrained(qa_path)
        trainer = Trainer(model=model, args=TrainingArguments(output_dir=str(args.checkpoint_dir), per_device_eval_batch_size=32, dataloader_pin_memory=False, report_to='none'), data_collator=DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8))
    else:
        val = read_dialogues(args.data_dir / 'val.csv')
        train = clean_train(read_dialogues(args.data_dir / 'train.csv'), val)
        candidates = make_candidates(train)
        lr = build_lr()
        lr.fit(candidates[['text', 'candidate']], candidates['label'])
        joblib.dump({'model': lr, 'threshold': 0.25}, args.models_dir / 'lr_v2.joblib')
        trainer, tokenizer = train_qa_model(train, val, qa_path, args.checkpoint_dir)
        pred = combine(predict_qa(trainer, tokenizer, val), best_lr(lr, make_candidates(val)))
        print('validation scores:')
        print(evaluate(pred).round(4))
    pred = combine(predict_qa(trainer, tokenizer, test), best_lr(lr, make_candidates(test)))
    answer = pred[['chat_id', 'prediction']].rename(columns={'prediction': 'target_price'})
    assert len(answer) == len(test) and answer['chat_id'].is_unique
    assert set(answer['chat_id']) == set(test['chat_id'])
    assert answer['target_price'].notna().all() and answer['target_price'].ne('').all()
    messages = test.set_index('chat_id')['payload'].apply(json.loads).to_dict()
    assert all(row.target_price == 'NONE' or any(row.target_price in m['text'] for m in messages[row.chat_id] if not m['side']) for row in answer.itertuples(index=False))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    answer.to_csv(args.output, index=False, encoding='utf-8')
    print(f'saved {len(answer)} predictions to {args.output}')

if __name__ == '__main__':
    main()
