"""Deterministic paraphrase mapping for learning-task criteria.

Free-text criteria are evaluable only when they can be mapped, without
ambiguity, onto a semantic kind whose answer the independent side can
compute with its dual-implementation oracle. This module is that mapping:
a fixed synonym/normalization table (no model judgement, no fuzzy score),
shared verbatim by the learner-side feedback and the operator-side supply
so the two cannot drift. The operator re-derives the mapping from the
original wording and never trusts a canonical string supplied by the
learner.

Rules that keep this from becoming a criteria relaxation:

- A paraphrase maps only when the whole wording is consumed by one known
  synonym plus filler (particles, polite/verb endings, input references).
  Substring hits inside a longer, different task do not map.
- If more than one canonical kind fits (after type filtering), the result
  is ``ambiguous`` and nothing is accepted.
- Negation / exclusion wording never maps.
- Composition in words ("AしてからB", "A then B") maps segment by segment
  under the same type-chain rules as the canonical arrow grammar.
- Parameterized steps accept free forms within the same numeric bounds
  as the grammar.
- Anything else is ``unmapped``: held with a reason, never forced through.
"""
from __future__ import annotations

import re
import unicodedata

MAPPER_ID = "deterministic-synonym/1"
MAX_STEPS = 4

SYNONYMS = {
    "前後の空白を除去": ("前後の空白を取り除く", "両端の空白を除く", "空白を取り除く", "トリム", "strip", "trim", "前後のスペースを除去"),
    "空白を保持して小文字化": ("小文字化", "小文字にする", "英字を小文字にする", "lowercase", "lower", "小文字変換"),
    "前後の空白を除いた文字数": ("空白を除いた文字数", "トリム後の文字数", "前後の空白を取り除いた長さ", "空白を除いた長さ"),
    "空白を含む文字数": ("文字数", "文字列の長さ", "長さ", "文字の数", "length", "文字列長", "何文字か"),
    "空白区切りの文字列リスト": ("空白で分割", "スペースで分割", "空白区切りで分割", "単語に分割", "split", "空白で分ける"),
    "小文字化後の空白区切りリスト": ("小文字化して空白で分割", "小文字にして分割", "小文字化後の分割"),
    "空白除去と小文字化": ("空白を取り除いて小文字化", "トリムして小文字化", "空白除去して小文字にする", "前後の空白を除いて小文字化"),
    "識別子の文字数": ("識別子の長さ", "idの文字数", "名前の文字数"),
    "絶対値": ("絶対値を取る", "数の絶対値", "absolute value", "abs", "符号を取り除いた値", "マイナスを除いた値"),
    "負数の判定": ("負数かどうか", "負の数かどうか", "マイナスかどうか", "負数判定", "0より小さいかどうか", "負かどうか"),
    "負数をゼロに置換": ("負数を0にする", "負の数をゼロにする", "負数を切り捨てる", "0未満を0にする", "relu", "正の部分"),
    "数列の合計": ("合計", "総和", "和", "sum", "全部足す", "足し合わせる", "数列の和", "要素の合計", "合計値"),
    "算術平均": ("平均", "平均値", "mean", "average", "相加平均"),
    "中央値": ("median", "真ん中の値", "中央の値"),
    "最小値": ("最小", "一番小さい値", "min", "minimum", "最少値"),
    "最大値": ("最大", "一番大きい値", "max", "maximum"),
    "数列の昇順整列": ("昇順に並べる", "昇順ソート", "小さい順に並べる", "昇順", "sort ascending", "並べ替え昇順"),
    "数列の逆順": ("逆順", "逆向き", "反転", "reverse", "順序を逆にする", "後ろから並べる"),
    "ベクトルの自己内積": ("自己内積", "二乗和", "各要素の二乗の合計", "要素の二乗和", "norm squared"),
    "各要素の絶対値": ("要素ごとの絶対値", "全要素の絶対値", "各値の絶対値", "要素を絶対値にする"),
    "各文字列の文字数": ("各要素の文字数", "文字列ごとの長さ", "各文字列の長さ", "要素ごとの文字数"),
    "文字列リストの要素数": ("要素数", "リストの長さ", "個数", "件数", "count", "いくつあるか", "要素の個数"),
    "rootの隣接ノードを格納順に列挙": ("隣接ノード", "rootの隣接ノード", "隣のノード", "neighbors", "隣接するノード"),
    "二乗": ("平方", "2乗", "自乗", "square", "自分自身を掛ける", "二乗する"),
    "符号反転": ("符号を反転", "マイナスを付ける", "negate", "符号を逆にする", "正負を逆にする"),
    "正数判定": ("正数かどうか", "正の数かどうか", "プラスかどうか", "0より大きいかどうか", "正かどうか"),
    "非負判定": ("非負かどうか", "0以上かどうか", "負でないかどうか"),
    "0-1制限": ("0から1に制限", "0-1にクリップ", "clip", "0以上1以下にする"),
    "絶対値平方根": ("絶対値の平方根", "平方根の絶対値", "sqrt of absolute"),
    "値域": ("最大値と最小値の差", "範囲", "range", "最大と最小の差", "幅"),
    "標準偏差": ("stdev", "standard deviation", "ばらつき"),
    "ノルム": ("norm", "ベクトルの長さ", "ユークリッドノルム", "大きさ"),
    "絶対値平均": ("絶対値の平均", "平均絶対値"),
    "絶対値最大": ("絶対値の最大", "最大の絶対値"),
    "負数個数": ("負数の個数", "負の数の個数", "マイナスの個数", "負数はいくつか"),
    "正数合計": ("正数の合計", "正の数の合計", "プラスの合計"),
    "降順整列": ("降順に並べる", "降順ソート", "大きい順に並べる", "降順"),
    "要素符号反転": ("各要素の符号反転", "全要素の符号を反転", "要素の符号を逆にする"),
    "要素二乗": ("各要素の二乗", "全要素を二乗", "要素ごとの二乗"),
    "絶対値昇順": ("絶対値の昇順", "絶対値順に並べる", "絶対値で昇順ソート"),
    "負数含有判定": ("負数を含むかどうか", "負の数があるかどうか", "マイナスを含むか", "負数があるか"),
    "全非負判定": ("全て非負かどうか", "全部0以上かどうか", "全要素が非負か"),
    "11文字以上判定": ("11文字以上かどうか", "10文字より長いかどうか", "11字以上か"),
    "文字数合計": ("文字数の合計", "長さの合計", "総文字数", "文字数の総和"),
    "最大文字数": ("一番長い文字列の長さ", "最長文字数", "最大の長さ"),
    "最小文字数": ("一番短い文字列の長さ", "最短文字数", "最小の長さ"),
    "平均文字数": ("文字数の平均", "平均の長さ", "長さの平均"),
    "要素小文字化": ("各要素を小文字化", "全要素を小文字にする", "要素ごとの小文字化"),
    "文字数昇順": ("文字数の昇順", "長さ順に並べる", "文字数順", "長さの昇順"),
    "隣接ノード数": ("隣接ノードの個数", "隣のノード数", "隣接数"),
    "隣接文字数": ("隣接ノードの文字数", "隣接ノード名の長さ"),
    "二倍": ("2倍", "倍にする", "double", "2を掛ける"),
    "先頭の要素": ("最初の要素", "先頭", "first", "一番最初の値", "頭の要素"),
    "末尾の要素": ("最後の要素", "末尾", "last", "一番最後の値", "尾の要素"),
    "各要素を二倍": ("全要素を2倍", "要素ごとの二倍", "各値を二倍にする"),
    "同じ文字列の連結": ("文字列を2回つなげる", "自分自身と連結", "2回繰り返す", "同じ文字列を二つつなげる"),
    "要素数が3より大きい判定": ("要素数が3を超えるかどうか", "4個以上かどうか", "要素数が4以上か"),
    "正数個数": ("正数の個数", "正の数の個数", "プラスの個数"),
    "負数合計": ("負数の合計", "負の数の合計", "マイナスの合計"),
    "絶対値最小": ("絶対値の最小", "最小の絶対値"),
    "最大値と最小値の和": ("最大と最小の和", "最大値+最小値", "最大最小の合計"),
    "各要素の符号": ("要素ごとの符号", "全要素の符号", "符号のリスト"),
    "文字列リストの連結": ("文字列をつなげる", "連結", "join", "全部つなげる", "文字列の結合", "結合"),
    "逆数": ("1を割る", "reciprocal", "逆数を取る"),
}

_KANJI_NUM = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6,
              "七": 7, "八": 8, "九": 9, "十": 10}
_NEGATION = ("ではない", "じゃない", "以外", "しない", "してはいけない",
             "not ", "never")
_FILLER_PREFIX = ("入力された", "入力の", "与えられた数列の", "与えられた",
                  "数列の", "リストの", "文字列の", "数の", "値の", "対象の",
                  "次の", "その", "この", "全ての", "すべての", "数列を", "リストを", "文字列を")
_FILLER_SUFFIX = ("を求める", "を求めよ", "を計算する", "を計算", "を出す",
                  "を答える", "してください", "して下さい", "すること", "にする",
                  "する", "の値", "こと", "かどうか判定", "か判定", "判定",
                  "かどうか", "か否か", "です", "である", "の計算", "を取る", "を取っ")
_CONNECTORS = ("してから", "てから", "した後で", "した後に", "した後", "のちに", "のち",
               "→", "->", "=>", " then ", "、次に", "次に", "して、", "して")
_PUNCT = re.compile(r"[\s　、。・:：;；!！?？「」『』()（）\[\]【】\"'’‘“”]+")


def _normalize(text):
    text = unicodedata.normalize("NFKC", text).strip().casefold()
    return _PUNCT.sub("", text)


def _kanji_to_int(text):
    if text in _KANJI_NUM:
        return _KANJI_NUM[text]
    if len(text) == 2 and text[0] == "十" and text[1] in _KANJI_NUM:
        return 10 + _KANJI_NUM[text[1]]
    if len(text) == 2 and text[1] == "十" and text[0] in _KANJI_NUM:
        return _KANJI_NUM[text[0]] * 10
    return None


_NUM = r"(-?[0-9]{1,6}|[零一二三四五六七八九十]{1,2})"
_PARAM_FREE = (
    (re.compile(rf"{_NUM}倍(?:にする|する)?"), "scale"),
    (re.compile(rf"{_NUM}(?:を|に)?(?:掛ける|かける|乗じる)"), "scale"),
    (re.compile(rf"{_NUM}(?:を|に)?(?:加える|足す|加算する)"), "add"),
    (re.compile(rf"{_NUM}(?:を|に)?(?:引く|減らす|減算する)"), "subtract"),
    (re.compile(rf"{_NUM}(?:より大きい|を超える|より上)(?:かどうか|か)?"),
     "threshold"),
)


def _param_canonical(segment):
    for pattern, kind in _PARAM_FREE:
        match = pattern.fullmatch(segment)
        if not match:
            continue
        raw = match.group(1)
        value = int(raw) if re.fullmatch(r"-?[0-9]+", raw) \
            else _kanji_to_int(raw)
        if value is None:
            return None
        if kind == "scale" and 2 <= value <= 12:
            return f"{value}倍"
        if kind == "add" and value and abs(value) <= 99999:
            return f"{value}を加える"
        if kind == "subtract" and value and abs(value) <= 99999:
            return f"{-value}を加える"
        if kind == "threshold" and abs(value) <= 999999:
            return f"{value}より大きい判定"
        return None
    return None


def _strip_filler(segment):
    changed = True
    while changed:
        changed = False
        for prefix in _FILLER_PREFIX:
            if segment.startswith(prefix) and len(segment) > len(prefix):
                segment = segment[len(prefix):]
                changed = True
        for suffix in _FILLER_SUFFIX:
            if segment.endswith(suffix) and len(segment) > len(suffix):
                segment = segment[:-len(suffix)]
                changed = True
    return segment


def _segment_candidates(segment, triples):
    segment = _strip_filler(_normalize(segment))
    if not segment:
        return []
    found = []
    for criterion, _source, _target in triples:
        forms = (criterion, *SYNONYMS.get(criterion, ()))
        if any(_strip_filler(_normalize(form)) == segment for form in forms):
            found.append(criterion)
    param = _param_canonical(segment)
    # 2倍 is the base kind 二倍; do not manufacture ambiguity from the
    # parameterized spelling of the same step.
    if param and param not in ("2倍", "0より大きい判定") and param not in found:
        found.append(param)
    return found


def _split_segments(text):
    parts = [text]
    for connector in _CONNECTORS:
        split = []
        for part in parts:
            split.extend(part.split(connector))
        parts = split
    return [part for part in (p.strip() for p in parts) if part]


def canonicalize_criterion(text, source, target, triples):
    """Map free wording to a canonical criterion string.

    Returns ``(canonical_or_None, status)`` where status is ``exact``,
    ``mapped``, ``ambiguous`` or ``unmapped``. The caller still applies
    its own acceptance (policy authorization, degeneracy probe); this
    function only resolves wording to meaning.
    """
    if not isinstance(text, str) or not text.strip() or len(text) > 500:
        return None, "unmapped"
    lowered = unicodedata.normalize("NFKC", text).casefold()
    if any(marker in lowered for marker in _NEGATION):
        return None, "unmapped"
    type_of = {criterion: (src, dst) for criterion, src, dst in triples}

    def step_type(step):
        if step in type_of:
            return type_of[step]
        if step.endswith("より大きい判定"):
            return ("num", "bool")
        return ("num", "num")

    # Whole-wording first: some synonyms contain a connector substring
    # (e.g. 空白を取り除いて小文字化) and must not be split apart.
    segment_options = [[text]]
    split = _split_segments(text)
    if len(split) > 1:
        segment_options.append(split)

    solutions = []
    ambiguous = False
    for segments in segment_options:
        if not 1 <= len(segments) <= MAX_STEPS:
            continue
        options = []
        for segment in segments:
            candidates = _segment_candidates(segment, triples)
            if not candidates:
                options = None
                break
            options.append(candidates)
        if options is None:
            continue
        found = []

        def walk(index, expected_source, chosen):
            if len(found) > 1:
                return
            if index == len(options):
                if step_type(chosen[-1])[1] == target:
                    found.append(tuple(chosen))
                return
            for candidate in options[index]:
                src, dst = step_type(candidate)
                if src != expected_source:
                    continue
                if chosen and chosen[-1] == candidate:
                    continue
                walk(index + 1, dst, [*chosen, candidate])

        walk(0, source, [])
        if len(found) > 1:
            ambiguous = True
        solutions.extend(found)
        if solutions:
            break
    unique = list(dict.fromkeys(solutions))
    if len(unique) > 1 or (ambiguous and not unique):
        return None, "ambiguous"
    if not unique:
        return None, "unmapped"
    canonical = "→".join(unique[0])
    return canonical, ("exact" if canonical == text.strip() else "mapped")


def criteria_equivalent(left, right, source, target, triples):
    """True when two criterion wordings denote the same canonical kind."""
    if left == right:
        return True
    for wording, canonical in ((left, right), (right, left)):
        mapped, _status = canonicalize_criterion(
            wording, source, target, triples)
        if mapped is not None and mapped == canonical:
            return True
    return False
