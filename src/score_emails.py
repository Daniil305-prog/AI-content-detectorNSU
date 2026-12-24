"""
Прогон писем (.eml) через модель потока 1.

    python score_emails.py "..\\data\\case1_emails"
    python score_emails.py "..\\data\\case1_emails" --model "..\\models\\stream1.joblib" --out "..\\data\\case1_scores.csv"

Что делает:
  * рекурсивно находит .eml (и .txt), достаёт тему и тело (plain, иначе HTML -> текст);
  * из HTML отдельно вынимает комментарии <!-- ... --> (в кейсе упоминаются «подозрительные комментарии»);
  * убирает цитаты, ссылки, адреса и подписи-разделители;
  * делит письмо на предложения (модель обучена на предложениях) и оценивает каждое;
  * по письму считает: среднюю и медианную вероятность ИИ, долю предложений >50%,
    а также оценку по тексту целиком;
  * сохраняет CSV (кодировка utf-8-sig — открывается в Excel без «кракозябр»).

Важно: модель слабая (AUC ~0.7 на CoAT), обучена на энциклопедических предложениях, а не на письмах.
Результат — ориентир для сравнения писем между собой, а не вердикт.
"""
import argparse
import re
from email import policy
from email.parser import BytesParser
from html.parser import HTMLParser
from pathlib import Path

BLOCK_TAGS = {"p", "br", "div", "li", "tr", "h1", "h2",
              "h3", "h4", "h5", "h6", "table", "blockquote"}
URL_RE = re.compile(r"https?://\S+|www\.\S+")
MAIL_RE = re.compile(r"\S+@\S+\.\S+")
QUOTE_START_RE = re.compile(
    r"^\s*(-{2,}\s*(original message|forwarded message|исходное сообщение)|on .{5,80} wrote:|"
    r".{5,80} (написал|писал)\(?а?\)?:|from:\s|от:\s|-----)", re.I)
SENT_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+|\n+")


class _HTMLText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.comments, self._skip = [], [], 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip += 1
        elif tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self._skip:
            self._skip -= 1
        elif tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)

    def handle_comment(self, data):
        self.comments.append(data.strip())


def html_to_text(html: str):
    p = _HTMLText()
    p.feed(html)
    p.close()
    return "".join(p.parts), p.comments


def parse_message(path: Path) -> dict:
    """Возвращает {subject, from, body, comments}. Для .txt — просто содержимое."""
    if path.suffix.lower() != ".eml":
        raw = path.read_bytes().decode("utf-8", errors="replace")
        return {"subject": "", "from": "", "body": raw, "comments": []}
    with open(path, "rb") as f:
        msg = BytesParser(policy=policy.default).parse(f)
    body, comments = "", []
    part = msg.get_body(preferencelist=("plain", "html"))
    if part is not None:
        try:
            content = part.get_content()
        except Exception:  # битая кодировка и т.п.
            content = part.get_payload(decode=True).decode(
                "utf-8", errors="replace")
        if part.get_content_type() == "text/html":
            body, comments = html_to_text(content)
        else:
            body = content
    # комментарии могут быть и в HTML-части, когда есть plain-альтернатива — достаём и оттуда
    for alt in msg.iter_parts() if msg.is_multipart() else []:
        if alt.get_content_type() == "text/html" and part is not None and alt is not part:
            try:
                comments += html_to_text(alt.get_content())[1]
            except Exception:
                pass
    return {"subject": str(msg.get("subject", "")), "from": str(msg.get("from", "")),
            "body": body, "comments": [c for c in comments if c]}


def clean_body(text: str) -> str:
    lines = []
    for line in text.replace("\r", "").split("\n"):
        if QUOTE_START_RE.match(line):
            break                      # дальше идёт цитата/пересылка
        if line.lstrip().startswith(">"):
            continue
        lines.append(line)
    text = "\n".join(lines)
    text = URL_RE.sub(" ", text)
    text = MAIL_RE.sub(" ", text)
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n", text).strip()


def split_sentences(text: str, min_words: int = 4):
    out = []
    for s in SENT_SPLIT_RE.split(text):
        s = s.strip()
        if len(s.split()) >= min_words:
            out.append(s)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "folder", help="папка с письмами (ищет рекурсивно .eml и .txt)")
    ap.add_argument("--model", default=None,
                    help="путь к .joblib (по умолчанию models\\stream1.joblib)")
    ap.add_argument("--out", default=None, help="куда сохранить CSV")
    ap.add_argument("--min-words", type=int, default=4,
                    help="минимум слов в оцениваемом предложении")
    args = ap.parse_args()

    import pandas as pd
    from predict import DEFAULT_MODEL_PATH, AITextDetectorStream1
    det = AITextDetectorStream1(args.model or DEFAULT_MODEL_PATH)

    root = Path(args.folder)
    files = sorted(p for p in root.rglob("*") if p.is_file()
                   and p.suffix.lower() in (".eml", ".txt"))
    if not files:
        raise SystemExit(f"В {root} не найдено .eml/.txt")
    print(f"Найдено писем: {len(files)}")

    rows = []
    for path in files:
        try:
            m = parse_message(path)
        except Exception as e:
            print(f"Не удалось разобрать {path.name}: {e}")
            continue
        body = clean_body(m["body"])
        sents = split_sentences(body, args.min_words)
        row = {"folder": str(path.parent.relative_to(root)), "file": path.name[:40],
               "subject": m["subject"][:60], "n_words": len(body.split()), "n_sents": len(sents),
               "html_comments": " | ".join(m["comments"])[:300]}
        if sents:
            res = det.predict_batch(sents)
            probs = [r["ai_probability"] for r in res]
            langs = [r["lang"] for r in res]
            row["lang"] = max(set(langs), key=langs.count)
            row["share_ru"] = round(langs.count("ru") / len(langs), 2)
            s = pd.Series(probs)
            row.update(mean_prob=round(s.mean(), 1), median_prob=round(s.median(), 1),
                       share_gt50=round((s > 50).mean(), 2))
        if len(body.split()) >= 4:
            row["whole_text_prob"] = det.predict_batch(
                [body])[0]["ai_probability"]
        rows.append(row)

    df = pd.DataFrame(rows)
    out = Path(args.out) if args.out else root.parent / \
        f"{root.name}_scores.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")

    with pd.option_context("display.width", 220, "display.max_columns", 20, "display.max_colwidth", 38):
        print("\n=== По папкам (средние значения) ===")
        cols = [c for c in ("mean_prob", "median_prob", "share_gt50",
                            "whole_text_prob", "n_words") if c in df]
        print(df.groupby("folder")[cols].mean().round(
            2).assign(n=df.groupby("folder").size()))
        print("\n=== Письма с наибольшей оценкой ===")
        if "mean_prob" in df:
            print(df.sort_values("mean_prob", ascending=False)
                  [["folder", "file", "n_sents", "mean_prob",
                      "share_gt50", "whole_text_prob"]].head(15)
                  .to_string(index=False))
        if "lang" in df:
            n_foreign = int((df["lang"] != "ru").sum())
            if n_foreign:
                print(f"\nВНИМАНИЕ: {n_foreign} из {len(df)} писем не на русском. Модель обучена только на "
                      f"русском, для них оценки ненадёжны (см. колонки lang / share_ru в CSV).")
        with_comments = df[df["html_comments"] != ""]
        print(f"\nПисем с HTML-комментариями: {len(with_comments)}")
    print(f"\nСохранено: {out}")


if __name__ == "__main__":
    main()
