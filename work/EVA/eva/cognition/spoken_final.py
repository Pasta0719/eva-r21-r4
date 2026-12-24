"""Publication boundary for generated Daily dialogue (not research or TTS)."""
import re

from .continuity import foreign_prose

GROUNDING = (
    "相手や第三者の名前・関係は、相手の発言や根拠で確認できない限り付け足しません。"
    "以前の自分の発言は事実の根拠ではありません。以前自分が根拠なく出した言葉を尋ねられたら、"
    "自分が出した言葉だと認めて訂正し、相手に説明を求め返しません。"
)

INSTRUCTION = (
    "相手にそのまま聞かせる最終回答を一つだけ、日本語の会話文で返してください。"
    "考え方のメモ、回答案、書き直しの指示、応答方針の説明は返さないでください。"
    "雑談では、相手の質問にそのまま答えます。挨拶は挨拶で返し、内部状態の報告や相手への定型の逆質問は付けません。"
    "おすすめを聞かれたら、会話で使う短い言い方で具体案を先に。体験の有無を聞かれていないときは定型の断り書きを足しません。"
    "英語などを原文として出す必要があるときは引用として区切ります。"
    "言い直しがあれば、訂正後の意味で直前の話を続けます。了解の一言だけで終わらせず、本題に戻ります。"
    "公開情報は、専用プロファイルのEdgeでBing検索して候補ページを読む方法、"
    "ニュース配信、為替の公開基準レート、日本語Wikipediaなどで調べられます。"
    "検索が人間確認で止まった場合は、予備の経路で調べます。"
    "手元に資料がないことを理由に、調べられないとは言いません。"
    "自分で確認できる公開情報は、相手に確認を投げ返さず、自分で確認して答えます。"
    "前に調べた値を出すときは、いつ調べた値かを明記します。"
    + GROUNDING
)
MICROPHONE = (
    "\nこの発言はマイクの自動文字起こしです。文脈に合わない語は聞き違いの可能性があります。"
    "文脈から解釈が絞れる、または調べれば確かめられる質問は、聞き直して終わらせず、"
    "解釈を短く示して本題に答えるか調べ直してください。手元にある情報だけを理由に調べることを放棄しません。"
    "確認が必要なのは、解釈によって行動が大きく変わり、確かめる手段もない場合だけです。"
)
MICROPHONE_TRUNCATED = (
    "\nこの発言は録音が途中で切れており、続きは聞こえていません。"
    "聞き取れた部分を完全な指示として断定せず、不足している部分が"
    "答えを左右する場合は、切れたことを伝えて続きを聞いてください。"
)
# Check model-authored meta discussion outside quotations and code. Never trim
# individual draft paragraphs or guess which of several answers is the final one.
_QUOTED = re.compile(r"```[\s\S]*?```|`[^`\n]+`|「[^」\n]+」|『[^』\n]+』")
_DRAFT = re.compile(
    r"</?(?:think|analysis|reasoning|final)\b|"
    r"(?:^|\n)\s*(?:下書き|回答案|思考過程|推論|最終回答|analysis|draft|final(?: answer)?)\s*[:：]|"
    r"(?:逆質問|接客調|前置き).{0,12}(?:避け|不要)|"
    r"(?:もう少し|もっと)(?:単純|簡潔|自然)に(?:[。！!]|しよう|直そ)|"
    r"(?:[ぁ-ヿ][啦嘛喔](?:[。！!？?]|$)|简短即可|不要接客調|感觉が)",
    re.IGNORECASE,
)

def draft_free(text):
    return isinstance(text, str) and not _DRAFT.search(_QUOTED.sub("", text))

_UNLOCALIZED = re.compile(r"是否|如其親|感觉|[一-龯々]吗[、。！？?\s]|[组饭样说听]|[ぁ-ヿ][啦嘛喔](?:[。！!？?]|$)")
_LATIN = re.compile(r"(?<![A-Za-z0-9_])[a-z]{3,}(?![A-Za-z0-9_])")

def final_text_reason(text, reference=""):
    """Why a candidate is not publishable, or None when it is.

    The reason travels back into the repair generation and, if that
    also fails, to the user -- a silent whole-answer rejection is what
    turned one new English word into a canned apology.
    """
    if not isinstance(text, str) or not text.strip():
        return "empty"
    text = text.strip()
    if len(text) > 4000:
        return "too_long"
    if not draft_free(text):
        return "draft_meta"
    prose = _QUOTED.sub("", text).strip()
    if prose and (foreign_prose(prose) or _UNLOCALIZED.search(prose)):
        return "foreign_prose"
    # Leave user-provided terms, quoted foreign text and technical names intact.
    # Only flag isolated lower-case prose words in otherwise Japanese speech.
    # A word the answer itself introduces as a term (〜という言葉 / 〜とは)
    # is vocabulary being taught, not leaked foreign prose.
    if re.search(r"[ぁ-ゖァ-ヺ]", prose):
        terms = set(_LATIN.findall(reference.casefold()))
        introduced = set(re.findall(
            r"(?<![A-Za-z0-9_])([a-z]{3,})(?![A-Za-z0-9_])\s*"
            r"(?:という|とは|って(?:いう|意味)|（|\()", prose))
        words = set(_LATIN.findall(re.sub(r"https?://\S+", "", prose)))
        if words - terms - introduced:
            return "unknown_latin_word"
    if re.match(r"^\s*(?:\{\s*\x22|\[\s*\x22)", text):
        return "structured_text"
    return None


def final_text(text, reference=""):
    if final_text_reason(text, reference) is not None:
        return None
    return text.strip()


_FAILURE_REASONS = {
    "empty": "答えの文章が空でした",
    "too_long": "答えが長すぎてまとめ切れませんでした",
    "draft_meta": "考え方のメモが答えに混ざってしまいました",
    "foreign_prose": "日本語でない文章が答えに混ざってしまいました",
    "unknown_latin_word": "確認できない英単語が答えに混ざってしまいました",
    "structured_text": "答えが会話文の形になっていませんでした",
    "unintroduced_address": "確認できない名前の呼びかけが混ざってしまいました",
    "unpublished": "答えの検証を通りませんでした",
}


def failure_message(code):
    """User-facing final apology that carries why publication failed.

    Unknown codes still produce a reason instead of a bare canned
    apology, so the failure is never silent.
    """
    reason = _FAILURE_REASONS.get(code, "答えの検証を通りませんでした")
    return f"ごめん、うまく答えをまとめられませんでした（{reason}）。"


_SENTENCE = re.compile(r"[^。！？!?\n]+[。！？!?]?")

def salvage_sentences(text, reference="", user_words=""):
    """Keep the publishable sentences of a mostly-good answer.

    Only sentence-level language/address failures are salvaged, and
    only when at least half the answer survives; draft/meta leakage
    still rejects the whole candidate.
    """
    if not isinstance(text, str) or not draft_free(text):
        return None
    sentences = [part.strip() for part in _SENTENCE.findall(text.strip())
                 if part.strip()]
    if len(sentences) < 2:
        return None
    kept = [sentence for sentence in sentences
            if final_text(sentence, reference)
            and not has_unintroduced_address(sentence, user_words)]
    if not kept or sum(len(x) for x in kept) * 2 < len(text.strip()):
        return None
    return "".join(kept)


# Narrow check of direct address in Japanese prose. Not a named-entity or
# factuality detector: quoted examples and ordinary third-person references
# are not direct address. Earlier assistant replies do not authorize a name.
_DIRECT_ADDRESS = re.compile(
    r"(?<![一-龯々ァ-ヺー])([一-龯々]{2,5}|[ァ-ヺー]{2,12})さん"
    r"(?=の[ほ方]う?|[、，,])"
)

def has_unintroduced_address(text, user_words):
    return any(
        "さん" not in name and not re.search(r"(?:お母|お父|皆|患者|店員|担当|看護師|大家|隣|お客|美容師|配達員)$", name)
        and not re.search(r"(?<![一-龯々ァ-ヺー])" + re.escape(name) + r"(?![一-龯々ァ-ヺー])", user_words)
        for name in _DIRECT_ADDRESS.findall(_QUOTED.sub("", text))
    )
