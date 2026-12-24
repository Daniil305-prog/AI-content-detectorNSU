"""
Признаки потока 1 (лингвистика + статистика).

Что изменилось относительно прошлой версии:
  * признаки возвращаются словарём (имя -> значение), а не безымянным вектором,
    поэтому порядок колонок больше нигде не нужно держать «в голове»;
  * неопределённые значения (деление на ноль и т.п.) возвращаются как NaN, а не 0;
  * добавлены: mattr (TTR в скользящем окне), compress_ratio (сжимаемость),
    а также диагностические n_chars / n_words / n_sents (в модель не идут,
    нужны только для проверки «а не учим ли мы длину?»);
  * rare_ratio (доля слов, не встречавшихся в других текстах обучающей выборки)
    считается отдельно, уже внутри train.py — ему нужна статистика по корпусу;
  * spaCy прогоняется пачками через nlp.pipe (заметно быстрее, чем по одному тексту).
"""
import math
import zlib
from collections import Counter

import numpy as np

FEATURE_VERSION = "v2"  # меняйте при любой правке формул — кэш пересчитается

_MODELS = {"ru": "ru_core_news_md", "en": "en_core_web_md"}
_NLP = {}

AI_CLICHE_WORDS_RU = [
    "важно отметить", "таким образом", "в заключение", "стоит подчеркнуть",
    "с одной стороны", "с другой стороны", "исходя из этого",
    "как упоминалось ранее", "в данном контексте", "необходимо заметить",
    "в конечном итоге",
]
AI_CLICHE_WORDS_EN = [
    "it is important to note", "in conclusion", "on the one hand",
    "on the other hand", "furthermore", "moreover", "it is worth noting",
    "in this context", "as mentioned earlier", "in the final analysis",
    "it should be noted",
]

# 30 признаков исходной версии (порядок и формулы сохранены для честного сравнения)
BASE_FEATURES = [
    "ttr", "root_ttr", "corrected_ttr", "maas_index", "yules_k", "simpson_index",
    "hapax_ratio", "dispax_ratio", "honore_r",
    "noun_density", "verb_to_noun", "adp_density", "pron_to_noun",
    "passive_density", "subjunctive_density", "adj_density",
    "avg_sent_length", "avg_word_length", "word_len_cv", "coleman_liau",
    "max_dep_depth", "mdd", "coordination_index", "cliche_density", "conj_density",
    "burstiness", "word_freq_burstiness", "text_entropy", "lexical_density",
    "punct_metric_combined",
]
NEW_FEATURES = ["mattr", "compress_ratio"]
DIAG_FEATURES = ["n_chars", "n_words", "n_sents"]
ALL_FEATURES = BASE_FEATURES + NEW_FEATURES + DIAG_FEATURES


def get_nlp(lang: str):
    if lang not in _NLP:
        import spacy  # ленивый импорт: модуль можно импортировать без spaCy
        _NLP[lang] = spacy.load(_MODELS[lang], disable=["ner"])
    return _NLP[lang]


def detect_language(text: str) -> str:
    """'ru' или 'en' по доле кириллицы и латиницы."""
    cyr = sum(1 for ch in text if "\u0400" <= ch <= "\u04FF")
    lat = sum(1 for ch in text if "a" <= ch.lower() <= "z")
    if cyr + lat == 0:
        return "ru"
    return "ru" if cyr >= lat else "en"


def mattr(tokens, w: int = 50) -> float:
    """Moving-Average TTR: средний TTR по окнам из w токенов (устойчив к длине).
    Для текстов короче окна возвращает обычный TTR."""
    n = len(tokens)
    if n == 0:
        return float("nan")
    if n <= w:
        return len(set(tokens)) / n
    counts = Counter(tokens[:w])
    uniq = len(counts)
    total = uniq
    for i in range(w, n):
        out = tokens[i - w]
        counts[out] -= 1
        if counts[out] == 0:
            uniq -= 1
        inn = tokens[i]
        counts[inn] += 1
        if counts[inn] == 1:
            uniq += 1
        total += uniq
    return total / ((n - w + 1) * w)


def compress_ratio(text: str) -> float:
    raw = text.encode("utf-8")
    if not raw:
        return float("nan")
    return len(zlib.compress(raw, 9)) / len(raw)


def _tree_depth(node) -> int:
    children = list(node.children)
    if not children:
        return 1
    return 1 + max(_tree_depth(c) for c in children)


def _empty_features() -> dict:
    d = {name: float("nan") for name in ALL_FEATURES}
    d.update({"n_chars": 0.0, "n_words": 0.0, "n_sents": 0.0, "lemmas": ""})
    return d


def features_from_doc(doc, text: str, lang: str) -> dict:
    nan = float("nan")
    cliches = AI_CLICHE_WORDS_EN if lang == "en" else AI_CLICHE_WORDS_RU
    text_lower = text.lower()

    sentences = list(doc.sents)
    num_sents = max(len(sentences), 1)
    words = [t for t in doc if not t.is_punct and not t.is_space]
    if not words:
        return _empty_features()
    num_words = len(words)
    num_chars = sum(len(t.text) for t in words)

    lemmas = [t.lemma_.lower() for t in words]
    lemma_counts = Counter(lemmas)
    n_uniq = len(lemma_counts)

    # --- Лексическое разнообразие ---
    ttr = n_uniq / num_words
    root_ttr = n_uniq / math.sqrt(num_words)
    corrected_ttr = n_uniq / math.sqrt(2 * num_words)
    maas_index = ((math.log(num_words) - math.log(n_uniq)) / (math.log(num_words) ** 2)
                  if num_words > 1 else nan)
    m2 = sum(c ** 2 for c in lemma_counts.values())
    yules_k = 10000 * (m2 - num_words) / (num_words **
                                          2) if num_words > 1 else nan
    simpson_index = (sum(c * (c - 1) for c in lemma_counts.values())
                     / (num_words * (num_words - 1))) if num_words > 1 else nan
    hapax_count = sum(1 for c in lemma_counts.values() if c == 1)
    hapax_ratio = hapax_count / num_words
    dispax_ratio = sum(1 for c in lemma_counts.values() if c == 2) / num_words
    honore_r = (100 * math.log10(num_words) / (1 - hapax_count / n_uniq)
                if n_uniq > hapax_count and num_words > 1 else nan)

    # --- POS ---
    pos = Counter()
    passive = subj = 0
    for t in doc:
        pos[t.pos_] += 1
        if t.pos_ in ("VERB", "AUX") and t.morph.get("Voice") == ["Pass"]:
            passive += 1
        if t.pos_ == "PART" and t.text.lower() == "бы":
            subj += 1
    n_noun = pos["NOUN"]
    noun_density = n_noun / num_words
    verb_to_noun = pos["VERB"] / n_noun if n_noun else nan
    adp_density = pos["ADP"] / num_words
    pron_to_noun = pos["PRON"] / n_noun if n_noun else nan
    passive_density = passive / num_words
    subjunctive_density = subj / num_words
    adj_density = pos["ADJ"] / num_words

    # --- Читаемость ---
    avg_sent_length = num_words / num_sents
    avg_word_length = num_chars / num_words
    wl = np.array([len(t.text) for t in words], dtype=float)
    word_len_cv = float(wl.std() / wl.mean()) if wl.mean() > 0 else nan
    coleman_liau = 0.0588 * (num_chars / num_words * 100) - \
        0.296 * (num_sents / num_words * 100) - 15.8

    # --- Синтаксис ---
    depths, dists, coord = [], [], 0
    for sent in sentences:
        depths.append(_tree_depth(sent.root))
        for tok in sent:
            if tok.head != tok:
                dists.append(abs(tok.i - tok.head.i))
            if tok.dep_ == "conj" and tok.pos_ == tok.head.pos_:
                coord += 1
    max_dep_depth = float(max(depths)) if depths else nan
    mdd = float(np.mean(dists)) if dists else nan
    coordination_index = pos["CCONJ"] / (pos["SCONJ"] + 1)
    cliche_density = sum(text_lower.count(c)
                         for c in cliches) / num_words * 100
    conj_density = coord / num_words

    # --- Ритм и энтропия ---
    sent_lens = [sum(1 for t in s if not t.is_punct and not t.is_space)
                 for s in sentences]
    burstiness = (float(np.std(sent_lens) / np.mean(sent_lens))
                  if len(sent_lens) > 1 and np.mean(sent_lens) > 0 else nan)
    freqs = np.array(list(lemma_counts.values()), dtype=float)
    word_freq_burstiness = float(
        freqs.std() / freqs.mean()) if freqs.mean() > 0 else nan
    text_entropy = -sum((c / num_words) * math.log2(c / num_words)
                        for c in lemma_counts.values())
    lexical_density = sum(pos[p] for p in (
        "NOUN", "VERB", "ADJ", "ADV")) / num_words

    punct = Counter(t.text for t in doc if t.text in {
                    ",", ".", "!", "?", ";", ":", "—"})
    total_p = sum(punct.values())
    punct_entropy = (-sum((c / total_p) * math.log2(c / total_p) for c in punct.values())
                     if total_p else 0.0)
    punct_metric_combined = punct_entropy + \
        (punct["—"] / num_words)  # = энтропия + dash_density/100

    feats = dict(
        ttr=ttr, root_ttr=root_ttr, corrected_ttr=corrected_ttr, maas_index=maas_index,
        yules_k=yules_k, simpson_index=simpson_index, hapax_ratio=hapax_ratio,
        dispax_ratio=dispax_ratio, honore_r=honore_r,
        noun_density=noun_density, verb_to_noun=verb_to_noun, adp_density=adp_density,
        pron_to_noun=pron_to_noun, passive_density=passive_density,
        subjunctive_density=subjunctive_density, adj_density=adj_density,
        avg_sent_length=avg_sent_length, avg_word_length=avg_word_length,
        word_len_cv=word_len_cv, coleman_liau=coleman_liau,
        max_dep_depth=max_dep_depth, mdd=mdd, coordination_index=coordination_index,
        cliche_density=cliche_density, conj_density=conj_density,
        burstiness=burstiness, word_freq_burstiness=word_freq_burstiness,
        text_entropy=text_entropy, lexical_density=lexical_density,
        punct_metric_combined=punct_metric_combined,
        mattr=mattr(lemmas), compress_ratio=compress_ratio(text),
        n_chars=float(len(text)), n_words=float(num_words), n_sents=float(num_sents),
    )
    feats["lemmas"] = " ".join(lemmas)
    return feats


def extract_many(texts, langs=None, batch_size: int = 64, progress: bool = True) -> list:
    """Список словарей признаков (+ ключ 'lemmas') для списка текстов."""
    if langs is None:
        langs = [detect_language(t) for t in texts]
    results = [None] * len(texts)
    for lang in ("ru", "en"):
        idx = [i for i, l in enumerate(langs) if l == lang]
        if not idx:
            continue
        docs = get_nlp(lang).pipe((texts[i]
                                   for i in idx), batch_size=batch_size)
        it = zip(idx, docs)
        if progress:
            try:
                from tqdm import tqdm
                it = tqdm(it, total=len(idx), desc=f"spaCy[{lang}]")
            except ImportError:
                pass
        for i, doc in it:
            try:
                results[i] = features_from_doc(doc, texts[i], lang)
            except Exception as e:  # один плохой текст не должен ронять весь прогон
                print(f"\nПропуск текста {i}: {e}")
                results[i] = _empty_features()
    return results


# ---------------------------------------------------------------------
# Редкость слов относительно обучающего корпуса (аналог «global hapax»
# из статьи, но пригодный для одиночного письма на инференсе)
# ---------------------------------------------------------------------
def build_doc_freq(lemma_strings) -> dict:
    """df[лемма] = в скольких обучающих текстах она встречается."""
    df = Counter()
    for s in lemma_strings:
        df.update(set(s.split()))
    return dict(df)


def rare_ratio(lemma_strings, doc_freq: dict, in_corpus: bool) -> np.ndarray:
    """
    Доля слов текста, которых нет ни в одном ДРУГОМ обучающем тексте.
    in_corpus=True  — тексты сами входят в корпус doc_freq (train): лемма «редкая»,
                      если df <= 1 (она есть только в этом тексте);
    in_corpus=False — новые тексты (val/test/инференс): «редкая», если df == 0.
    Так признак имеет одинаковый смысл на обучении и на инференсе.
    """
    thr = 1 if in_corpus else 0
    out = np.full(len(lemma_strings), np.nan)
    for i, s in enumerate(lemma_strings):
        toks = s.split()
        if toks:
            out[i] = sum(1 for t in toks if doc_freq.get(
                t, 0) <= thr) / len(toks)
    return out
