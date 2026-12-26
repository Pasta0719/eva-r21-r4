"""Local cross-encoder relevance judging for fetched public material.

Why: provider search (Crossref especially) returns material whose
topic has nothing to do with EVA's intent, and until now any fresh
row counted as filling the gap.  This module scores each fetched row
against the intent it was fetched for, with the calibrated local
model mmarco-mMiniLMv2-L12-H384-v1 (official ONNX quint8 AVX2;
calibration 2026-12-27: unrelated max sigmoid 0.019, thresholds
relevant >= 0.50 / boundary 0.02-0.50 / unrelated < 0.02).  The
model runs locally; no search money is spent and no intent text
leaves the machine for judging.

Bands and what they may do (enforced by the callers, shared here so
the lane and ingestion cannot drift apart):

* ``relevant`` -- may fill the intent, seed title association, and
  be ingested tied to the intent.
* ``boundary`` -- filling is held; the row goes to EVA's judgement
  queue (a research_followup review event) and only EVA's verdict
  decides filled vs unrelated.  Not an association seed meanwhile.
* ``unrelated`` -- never fills, never seeds association, never
  ingests tied to the intent.  Detached accumulation is allowed.
* ``unavailable`` (no model, load failure, timeout) -- never fills.
  Accumulation and intent-free association/discovery continue; the
  state is surfaced in status so the stop is visible, not silent.

Known limit, recorded wherever a verdict is stored: near misses
(same topic, different target/year/strain) often score relevant.
The reranker judges topical closeness, not target/year identity;
that check remains separate (EVA reading the material).  Content
judgement is therefore never reduced to string matching here.

Routes enumerated 2026-12-27 and where judging applies:
public-lane intent search (all providers) and title association
(public_lane.step), daily ingestion of lane batches (daily), and
Research.investigate (session public / thought research).  Dialogue
web answering keeps its own aboutness filter and EVA in the loop --
it fills no intent and seeds no association -- and selfcheck reads
direct data (FX/weather/news), so neither is gated here.
"""
from __future__ import annotations

import math
import os
import re
import threading
import time

MODEL_ENV = "EVA_RERANKER_MODEL_PATH"
TOKENIZER_ENV = "EVA_RERANKER_TOKENIZER_PATH"
HIGH_ENV = "EVA_RERANKER_THRESHOLD_HIGH"
LOW_ENV = "EVA_RERANKER_THRESHOLD_LOW"
TIMEOUT_ENV = "EVA_RERANKER_TIMEOUT_SECONDS"

DEFAULT_HIGH = 0.50
DEFAULT_LOW = 0.02
DEFAULT_TIMEOUT = 30.0
MAX_TOKENS = 512
DOC_CHARS = 900

RELEVANT = "relevant"
BOUNDARY = "boundary"
UNRELATED = "unrelated"
UNAVAILABLE = "unavailable"
BANDS = frozenset({RELEVANT, BOUNDARY, UNRELATED, UNAVAILABLE})

NEAR_MISS_NOTE = (
    "近接ミス限界: 話題が近い別対象・別年・別株の資料は関連ありを"
    "通ることがある。対象・年の一致確認は別に必要で、"
    "リランカーの判定はその代わりにならない。")

# Templated question/gap phrasing that describes the *shape* of the
# missing material, not its subject.  Search queries and the judged
# intent text are built from the subject phrase with these removed;
# the list is a floor, not the mechanism -- subject_phrase also
# strips question tails, particles and generic gap nouns below.
_TEMPLATE_PHRASES = (
    "の資料どうしは、条件や結論がどこで一致するか",
    "資料どうしは、条件や結論がどこで一致するか",
    "取得した公開資料には、どんな共通点や未確認の条件があるか",
    "比較対象となる他資料の原文が不足している",
    "比較対象の他資料の原文が不足している",
    "比較に必要な共通指標",
    "結論の原文が不足している",
    "原文が不足している",
    "原文がまだ不足している",
    "詳細原文がまだ不足している",
    "が不足している",
    "不足している",
    "未提示",
    "資料の対象",
    "各資料の",
    "他資料の",
    "に対応する資料行の特定が不足している",
    "に対応する資料行の特定が",
)
# Generic gap nouns: they say what kind of slot is empty, never what
# the material is about, so they poison both provider search and
# relevance scoring when they dominate the string.
_GENERIC_GAP_WORDS = frozenset({
    "対象", "期間", "指標", "原文", "不足", "条件", "結論", "資料",
    "比較", "共通", "詳細", "特定", "範囲", "時期", "場所", "結果",
    "定義", "被説明変数", "説明変数", "変数", "項目", "内容",
    "情報", "確認", "必要", "対応", "他資料", "各資料",
})
_QUESTION_TAIL = re.compile(
    r"(?:は|が|を|に|で|と|の)?(?:どう|なぜ|何|いつ|どこ|誰|どれ|"
    r"ですか|ますか|でしょうか|か|？|\?)+$")
_TERM = re.compile(r"[a-z][a-z0-9'-]{1,}|[一-龯ぁ-んァ-ヶー]{2,12}", re.I)
_PARTICLE_SPLIT = re.compile(r"[はがをにでとへのやも、。・/／:：;；()（）「」『』？?\s]+")
_QUESTION_CHUNKS = frozenset({
    "どう", "なぜ", "何", "いつ", "どこ", "誰", "どれ", "ですか",
    "ますか", "でしょうか", "どう変わる", "どうなる", "何で決まる",
})


def subject_phrase(text, *, limit=120):
    """The subject-bearing part of an intent/gap/question string.

    Removes templated question phrasing and generic gap nouns, then
    keeps the remaining content terms in order.  This is extraction,
    not a blocklist match: an unlisted templated wording still loses
    its question tail and generic nouns, and a subject term that
    merely contains a generic word as part of a longer compound is
    kept whole.
    """
    if not isinstance(text, str):
        return ""
    value = " ".join(text.split())
    for phrase in _TEMPLATE_PHRASES:
        value = value.replace(phrase, " ")
    value = _QUESTION_TAIL.sub("", value)
    terms = []
    for chunk in _PARTICLE_SPLIT.split(value):
        if not chunk:
            continue
        if chunk in _GENERIC_GAP_WORDS or chunk in _QUESTION_CHUNKS:
            continue
        # A chunk that is only generic nouns joined together
        # (対象期間指標) carries no subject either.
        rest = chunk
        for word in sorted(_GENERIC_GAP_WORDS, key=len, reverse=True):
            rest = rest.replace(word, "")
        if not rest:
            continue
        if chunk not in terms:
            terms.append(chunk)
    return " ".join(terms)[:limit].strip()


def intent_text(*, target="", gap="", question="", query=""):
    """Judged text from EVA's own naming and search words.

    Her target naming is kept verbatim and her search_query is the
    next part -- both are wording she chose for this subject.  The
    gap contributes only its subject terms, and only when she wrote
    no query: generic gap nouns （対象・期間・指標・原文・不足…)
    describe the empty slot and dragged scores into the boundary
    band.  The question's subject phrase is the last resort.  Terms
    already present (case-insensitively) are not repeated, so a
    target repeated inside the query does not double-weight.
    """
    parts = []
    seen = set()
    def add(value, limit):
        if not isinstance(value, str):
            return
        for term in " ".join(value.split())[:limit].split():
            if term.casefold() not in seen:
                seen.add(term.casefold())
                parts.append(term)
    add(target, 120)
    if isinstance(query, str) and query.strip():
        add(query, 160)
    elif gap:
        add(subject_phrase(gap), 120)
    if not parts:
        add(subject_phrase(question), 120)
    return " ".join(parts)[:240].strip()


def document_text(row):
    """title + body head, the calibrated document shape (900 chars)."""
    if not isinstance(row, dict):
        return ""
    title = row.get("title") if isinstance(row.get("title"), str) else ""
    body = row.get("body") if isinstance(row.get("body"), str) else ""
    text = " ".join((title + " " + body).split())
    return text[:DOC_CHARS]


def thresholds(env=None):
    env = os.environ if env is None else env
    def read(name, default):
        try:
            value = float(env.get(name, ""))
        except (TypeError, ValueError):
            return default
        return value if 0.0 < value < 1.0 else default
    high = read(HIGH_ENV, DEFAULT_HIGH)
    low = read(LOW_ENV, DEFAULT_LOW)
    if low >= high:
        return DEFAULT_HIGH, DEFAULT_LOW
    return high, low


def timeout_seconds(env=None):
    env = os.environ if env is None else env
    try:
        value = float(env.get(TIMEOUT_ENV, ""))
    except (TypeError, ValueError):
        return DEFAULT_TIMEOUT
    return value if 0.5 <= value <= 300 else DEFAULT_TIMEOUT


def classify(score, *, high=DEFAULT_HIGH, low=DEFAULT_LOW):
    if not isinstance(score, (int, float)) or isinstance(score, bool) \
            or math.isnan(score):
        return UNAVAILABLE
    if score >= high:
        return RELEVANT
    if score >= low:
        return BOUNDARY
    return UNRELATED


def verdict_of(row):
    """Validated verdict annotation on a fetched row, or None."""
    if not isinstance(row, dict):
        return None
    verdict = row.get("reranker")
    if not isinstance(verdict, dict) or verdict.get("band") not in BANDS:
        return None
    score = verdict.get("score")
    if verdict["band"] == UNAVAILABLE:
        score = None
    elif not isinstance(score, (int, float)) or isinstance(score, bool) \
            or not 0.0 <= score <= 1.0:
        return None
    return {"band": verdict["band"],
            "score": round(float(score), 6) if score is not None else None,
            "reason": str(verdict.get("reason") or "")[:80]}


def filled(rows):
    """The one filled condition, shared by lane and ingestion.

    An intent is filled iff at least one returned row judged
    relevant.  Boundary holds, unrelated and unavailable never fill,
    and a row with no (or a malformed) verdict never fills.
    """
    return any((verdict_of(row) or {}).get("band") == RELEVANT
               for row in rows or ())


def band_counts(rows):
    counts = {band: 0 for band in sorted(BANDS)}
    counts["unjudged"] = 0
    for row in rows or ():
        verdict = verdict_of(row)
        counts[verdict["band"] if verdict else "unjudged"] += 1
    return counts


class _Judge:
    """Lazy ONNX judge; load failure is a state, not an exception."""

    def __init__(self, env=None):
        env = os.environ if env is None else env
        self.model_path = str(env.get(MODEL_ENV) or "").strip()
        self.tokenizer_path = str(env.get(TOKENIZER_ENV) or "").strip()
        self.high, self.low = thresholds(env)
        self._session = None
        self._tokenizer = None
        self._state = "not_loaded"
        self._reason = ""
        self._lock = threading.Lock()

    def status(self):
        configured = bool(self.model_path and self.tokenizer_path)
        return {"state": self._state if configured else "unconfigured",
                "reason": self._reason if configured
                else "model_path_not_set",
                "threshold_high": self.high, "threshold_low": self.low,
                "near_miss_limit": NEAR_MISS_NOTE}

    def _load(self):
        if self._session is not None or self._state == "unavailable":
            return self._session is not None
        if not (self.model_path and self.tokenizer_path):
            self._state, self._reason = "unavailable", "model_path_not_set"
            return False
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
            tokenizer = Tokenizer.from_file(self.tokenizer_path)
            # Calibration condition: no fixed padding baked into the
            # tokenizer, truncation at 512 tokens.
            tokenizer.no_padding()
            tokenizer.enable_truncation(max_length=MAX_TOKENS)
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            session = ort.InferenceSession(
                self.model_path, options,
                providers=["CPUExecutionProvider"])
        except Exception as exc:  # missing file, bad model, no deps
            self._state = "unavailable"
            self._reason = f"load_failed:{type(exc).__name__}"[:80]
            return False
        self._tokenizer, self._session = tokenizer, session
        self._state, self._reason = "ready", ""
        return True

    def score_pairs(self, pairs):
        """Sigmoid scores for [(intent, document)], or None.

        None means unavailable (unconfigured / load failure / run
        failure); callers must not read it as zero relevance.
        """
        with self._lock:
            if not self._load():
                return None
            try:
                import numpy as np
                encodings = [self._tokenizer.encode(intent, document)
                             for intent, document in pairs]
                width = max(len(item.ids) for item in encodings)
                pad_id = self._tokenizer.token_to_id("<pad>") or 0
                ids = np.full((len(encodings), width), pad_id,
                              dtype=np.int64)
                mask = np.zeros((len(encodings), width), dtype=np.int64)
                types = np.zeros((len(encodings), width), dtype=np.int64)
                for index, item in enumerate(encodings):
                    ids[index, :len(item.ids)] = item.ids
                    mask[index, :len(item.attention_mask)] = \
                        item.attention_mask
                    if item.type_ids:
                        types[index, :len(item.type_ids)] = item.type_ids
                names = {item.name for item in self._session.get_inputs()}
                feed = {}
                if "input_ids" in names:
                    feed["input_ids"] = ids
                if "attention_mask" in names:
                    feed["attention_mask"] = mask
                if "token_type_ids" in names:
                    feed["token_type_ids"] = types
                logits = np.asarray(
                    self._session.run(None, feed)[0]
                ).reshape(len(pairs), -1)[:, 0]
            except Exception as exc:
                self._state = "unavailable"
                self._reason = f"run_failed:{type(exc).__name__}"[:80]
                return None
            return [1.0 / (1.0 + math.exp(-float(value)))
                    if abs(float(value)) < 60 else float(value > 0)
                    for value in logits]


_JUDGE = None
_JUDGE_LOCK = threading.Lock()


def judge(env=None):
    """Process-wide judge (the lane is a long-lived process)."""
    global _JUDGE
    if env is not None:
        return _Judge(env)
    with _JUDGE_LOCK:
        if _JUDGE is None:
            _JUDGE = _Judge()
        return _JUDGE


def status(env=None):
    return judge(env).status()


def judge_rows(text, rows, *, env=None, scorer=None, timeout=None):
    """Annotate rows in place with verdicts; return a summary.

    ``scorer`` is the test seam: a callable (intent, [documents]) ->
    [scores] or None for unavailable.  Production scoring runs the
    ONNX judge under a timeout; a timeout is unavailable, never a
    silent pass, and the late thread's result is discarded.
    """
    rows = [row for row in rows or () if isinstance(row, dict)]
    high, low = thresholds(env)
    summary = {"state": "ready", "reason": "", "threshold_high": high,
               "threshold_low": low, "intent_text": text[:240],
               "near_miss_limit": NEAR_MISS_NOTE}
    if not rows:
        summary["counts"] = band_counts(rows)
        return summary
    if not text:
        scores, reason = None, "empty_intent_text"
    elif scorer is not None:
        try:
            scores = scorer(text, [document_text(row) for row in rows])
            reason = "" if scores is not None else "scorer_unavailable"
        except Exception as exc:
            scores, reason = None, f"scorer_failed:{type(exc).__name__}"
    else:
        active = judge(env)
        pairs = [(text, document_text(row)) for row in rows]
        box = {}

        def run():
            box["scores"] = active.score_pairs(pairs)

        worker = threading.Thread(target=run, daemon=True,
                                  name="eva-reranker")
        started = time.monotonic()
        worker.start()
        worker.join(timeout_seconds(env) if timeout is None else timeout)
        if worker.is_alive():
            scores, reason = None, "timeout"
        else:
            scores = box.get("scores")
            reason = "" if scores is not None \
                else (active.status()["reason"] or "unavailable")
        summary["elapsed_ms"] = round(
            (time.monotonic() - started) * 1000)
    if scores is None or len(scores) != len(rows):
        if scores is not None:
            reason = "score_count_mismatch"
        for row in rows:
            row["reranker"] = {"band": UNAVAILABLE, "score": None,
                               "reason": reason[:80]}
        summary.update(state="unavailable", reason=reason[:80])
    else:
        for row, score in zip(rows, scores):
            band = classify(score, high=high, low=low)
            row["reranker"] = {
                "band": band,
                "score": round(float(score), 6)
                if band != UNAVAILABLE else None,
                "reason": "" if band != UNAVAILABLE else "invalid_score"}
    summary["counts"] = band_counts(rows)
    return summary
