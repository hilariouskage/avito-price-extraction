import re
import json
import pandas as pd

price_pattern = re.compile(r'(?<!\w)\d+(?:[.,\s]\d+)*(?:[ \t]*(?:миллион(?:ов|а)?|млн|тысяч(?:а|и)?|тыс\.?|тр|т\.?\s*р\.?|[кkт])\b)?(?:[ \t]*(?:рублей|рубля|рубль|руб\.?|р\.?(?!\w)|₽))?', re.IGNORECASE)

def extract_candidates(messages):
    return [match.group() for m in messages if not m['side'] for match in price_pattern.finditer(m['text'])]

number = r'\d+(?:[., \xa0\u202f]+\d+)*'
scale = r'(?:миллион(?:ов|а)?|мильон|млн\.?|мил\.?|тысяч(?:а|и)?|тысч|тыс\.?|лям(?:а|ов)?|тр\.?|т\.?[ \t]*р\.?|[кkтм]\.?)'
currency = r'(?:рублей|рубля|рубль|руб\.?|р\.?|рэ|₽|дирхам(?:ов)?|доллар(?:ов|а)?|евро|тенге|\$|€)'
price_pattern_v2 = re.compile(rf'(?<!\w){number}(?:[ \t\xa0\u202f]*{scale}(?!\w))?(?:[ \t\xa0\u202f]*{currency}(?!\w))?', re.IGNORECASE)

word_pattern = re.compile(r'\b(?:полмиллиона|миллион|мильон|лямон|лям|сотку|сотка|полтинник|десятку|тысячу|тысяча|двестиписят)\b', re.IGNORECASE)

def extract_candidates_v2(messages):
    candidates = extract_candidates(messages)

    for m in messages:
        if m['side']:
            continue

        for pattern in [price_pattern_v2, word_pattern]:
            for match in pattern.finditer(m['text']):
                price = match.group()
                candidates.append(price)

                if price.endswith('.'):
                    candidates.append(price[:-1])

                if m['text'][match.end():match.end() + 1] == '.':
                    candidates.append(price + '.')

    return list(dict.fromkeys(candidates))

number_words = r'(?:один|одна|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|семнадцать|восемнадцать|девятнадцать|двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто|сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|полтора|пару)'

scale_v3 = r'(?:миллион(?:ов|а)?|мильон|млн|мил|мл|лям|тысяч(?:а|и|у)?|тысч|тыщ|тыс|штук|тр|т\.?[ \t]*р|[кkтм])\.?'

word_price = re.compile(rf'\b{number_words}(?:[ \t]+{number_words})*(?:[ \t]+{scale_v3})?(?:[ \t]+{currency})?(?!\w)', re.IGNORECASE)

number_v3 = r'\d+(?:[.,: \xa0\u202f]+\d+)*'

price_pattern_v3 = re.compile(rf'(?<!\w){number_v3}(?:[., \t\xa0\u202f]*{scale_v3}(?!\w))?(?:[. \t\xa0\u202f]*{currency}(?!\w))?', re.IGNORECASE)

compound_pattern = re.compile(rf'\b(?:миллион|мильон|лям|полмиллиона|тысячу|тысяча|мил)(?:[ \t]+(?:{number_v3}|{number_words}))?(?:[ \t]+{currency})?(?!\w)', re.IGNORECASE)

def extract_candidates_v3(messages):
    candidates = extract_candidates_v2(messages)

    for m in messages:
        if m['side']:
            continue

        for pattern in [price_pattern_v3, word_price, compound_pattern]:
            for match in pattern.finditer(m['text']):
                price = match.group()
                candidates.append(price)

                if price.endswith('.'):
                    candidates.append(price[:-1])

                if m['text'][match.end():match.end() + 1] == '.':
                    candidates.append(price + '.')

    return list(dict.fromkeys(candidates))

def get_context(messages, candidate):
    contexts = []

    for m in messages:
        if not m['side'] and candidate in m['text']:
            text = m['text']
            start = text.find(candidate)
            end = start + len(candidate)
            contexts.append(text[max(0, start - 100):start] + ' <price> ' + text[end:end + 100])

    return ' '.join(contexts)

def build_candidate_dataset(df):
    rows = []

    for row in df.itertuples(index=False):
        for candidate in row.candidates_v3:
            item = {'chat_id': row.chat_id, 'vertical': row.vertical, 'candidate': candidate, 'context': get_context(row.messages, candidate)}

            if hasattr(row, 'target'):
                item['label'] = int(candidate == row.target)

            rows.append(item)

    return pd.DataFrame(rows)

def make_candidates(df):
    df = df.copy()
    df['messages'] = df['payload'].apply(json.loads)
    df['candidates_v3'] = df['messages'].apply(extract_candidates_v3)
    result = build_candidate_dataset(df)
    columns = ['chat_id', 'vertical', 'candidate', 'context'] + (['label'] if 'target' in df else [])
    result = result.reindex(columns=columns)
    result['text'] = result['vertical'] + ' ' + result['context']
    return result
