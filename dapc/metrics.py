from __future__ import annotations

import json
import re
import string
from collections import Counter
from typing import Iterable

from .const import LONG_BENCH_METRIC_NAMES


def normalize_answer(s: str) -> str:
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        return "".join(ch for ch in text if ch not in set(string.punctuation))

    return white_space_fix(remove_articles(remove_punc(s.lower())))


def normalize_zh_answer(s: str) -> str:
    cn_punctuation = "！？｡。＂＃＄％＆＇（）＊＋，－／：；＜＝＞＠［＼］＾＿｀｛｜｝～｟｠｢｣､、〃》「」『』【】〔〕〖〗〘〙〚〛〜〝〞〟〰〾〿–—''‛\"\"„‟…‧﹏."
    all_punctuation = set(string.punctuation + cn_punctuation)
    return "".join(ch for ch in s.lower() if ch not in all_punctuation and not ch.isspace())


def f1_score(prediction_tokens, ground_truth_tokens) -> float:
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / max(len(prediction_tokens), 1)
    recall = num_same / max(len(ground_truth_tokens), 1)
    return 2 * precision * recall / (precision + recall)


def qa_f1_score(prediction: str, ground_truth: str, **kwargs) -> float:
    return f1_score(normalize_answer(prediction).split(), normalize_answer(ground_truth).split())


def qa_f1_zh_score(prediction: str, ground_truth: str, **kwargs) -> float:
    import jieba

    pred = [normalize_zh_answer(t) for t in jieba.cut(prediction, cut_all=False)]
    gt = [normalize_zh_answer(t) for t in jieba.cut(ground_truth, cut_all=False)]
    return f1_score([t for t in pred if t], [t for t in gt if t])


def rouge_score(prediction: str, ground_truth: str, **kwargs) -> float:
    from rouge import Rouge

    try:
        return Rouge().get_scores([prediction], [ground_truth], avg=True)["rouge-l"]["f"]
    except Exception:
        return 0.0


def rouge_zh_score(prediction: str, ground_truth: str, **kwargs) -> float:
    import jieba

    return rouge_score(
        " ".join(jieba.cut(prediction, cut_all=False)),
        " ".join(jieba.cut(ground_truth, cut_all=False)),
    )


def classification_score(prediction: str, ground_truth: str, **kwargs) -> float:
    all_classes = kwargs.get("all_classes") or []
    matches = [c for c in all_classes if c in prediction]
    matches = [m for m in matches if not (m in ground_truth and m != ground_truth)]
    return 1.0 / len(matches) if ground_truth in matches and matches else 0.0


def retrieval_score(prediction: str, ground_truth: str, **kwargs) -> float:
    gt = re.findall(r"Paragraph (\d+)", ground_truth)
    if not gt:
        return 0.0
    nums = re.findall(r"\d+", prediction)
    return 0.0 if not nums else sum(str(n) == gt[0] for n in nums) / len(nums)


def retrieval_zh_score(prediction: str, ground_truth: str, **kwargs) -> float:
    gt = re.findall(r"段落(\d+)", ground_truth)
    if not gt:
        return 0.0
    nums = re.findall(r"\d+", prediction)
    return 0.0 if not nums else sum(str(n) == gt[0] for n in nums) / len(nums)


def count_score(prediction: str, ground_truth: str, **kwargs) -> float:
    nums = re.findall(r"\d+", prediction)
    return 0.0 if not nums else sum(str(n) == str(ground_truth) for n in nums) / len(nums)


def code_sim_score(prediction: str, ground_truth: str, **kwargs) -> float:
    from fuzzywuzzy import fuzz

    if len(prediction.split("```")) > 1:
        prediction = prediction.split("```")[1]
    else:
        lines = prediction.lstrip("\n").split("\n")
        prediction = next((line for line in lines if "`" not in line and "#" not in line and "//" not in line), "")
    return fuzz.ratio(prediction, ground_truth) / 100


METRIC_FUNCTIONS = {
    "qa_f1": qa_f1_score,
    "qa_f1_zh": qa_f1_zh_score,
    "rouge": rouge_score,
    "rouge_zh": rouge_zh_score,
    "classification": classification_score,
    "retrieval": retrieval_score,
    "retrieval_zh": retrieval_zh_score,
    "count": count_score,
    "code_sim": code_sim_score,
}


def score_predictions(rows: Iterable[dict], dataset: str) -> dict:
    metric_name = LONG_BENCH_METRIC_NAMES[dataset]
    metric = METRIC_FUNCTIONS[metric_name]
    scores = []
    for row in rows:
        pred = row.get("pred", "")
        if dataset in {"trec", "triviaqa", "samsum"}:
            pred = pred.lstrip("\n").split("\n")[0]
        answers = row.get("answers", row.get("answer", []))
        if isinstance(answers, str):
            answers = [answers]
        best = max((metric(pred, gt, all_classes=row.get("all_classes")) for gt in answers), default=0.0)
        scores.append(best)
    mean = 100.0 * sum(scores) / max(len(scores), 1)
    return {"dataset": dataset, "score": round(mean, 2), "count": len(scores)}


def load_jsonl(path: str):
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)
