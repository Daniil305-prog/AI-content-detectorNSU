"""
Ручная проверка модели потока 1 на своём тексте.

    python try_text.py                         # режим диалога: вставляйте тексты, пустая строка — выход
    python try_text.py "Текст для проверки."   # один текст из аргумента
    python try_text.py --file письмо.txt       # текст из файла
"""
import argparse
import re
import sys

from predict import DEFAULT_MODEL_PATH, AITextDetectorStream1


SENT_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+|\n+")


def split_sentences(text, min_words=4):
    return [s.strip() for s in SENT_SPLIT_RE.split(text) if len(s.split()) >= min_words]


def show(det, text):
    r = det.predict_detailed(text)
    if r["ai_probability"] is None:
        print("Пустой текст.\n")
        return
    print(f"\nВероятность ИИ по тексту целиком: {r['ai_probability']:.1f}%  "
          f"(слов: {r['n_words']}, язык: {r['lang']}, надёжность: {'да' if r['reliable'] else 'НЕТ — текст короткий'})")
    sents = split_sentences(text)
    if len(sents) > 1:
        print("По предложениям:")
        for s, x in zip(sents, det.predict_batch(sents)):
            print(f"  {x['ai_probability']:5.1f}%  {s[:90]}")
    print("(Модель слабая: ориентир, а не вердикт. Одно короткое предложение оценивается особенно шумно.)\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="?")
    ap.add_argument("--file")
    ap.add_argument("--model", default=DEFAULT_MODEL_PATH)
    args = ap.parse_args()
    det = AITextDetectorStream1(args.model)
    if args.file:
        show(det, open(args.file, encoding="utf-8-sig").read())
    elif args.text:
        show(det, args.text)
    else:
        print("Вставьте текст (одной строкой) и нажмите Enter. Пустая строка — выход.")
        for line in sys.stdin:
            if not line.strip():
                break
            show(det, line.strip())


if __name__ == "__main__":
    main()
