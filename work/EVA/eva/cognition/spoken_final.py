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
    + GROUNDING
)
MICROPHONE = (
    "\nこの発言はマイクの自動文字起こしです。文脈に合わない語は聞き違いの可能性があります。"
    "文脈から解釈が絞れる、または調べれば確かめられる質問は、聞き直して終わらせず、"
    "解釈を短く示して本題に答えるか調べ直してください。手元にある情報だけを理由に調べることを放棄しません。"
    "確認が必要なのは、解釈によって行動が大きく変わり、確かめる手段もない場合だけです。"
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

def final_text(text, reference=""):
    if not isinstance(text, str):
        return None
    text = text.strip()
    if not text or len(text) > 4000 or not draft_free(text):
        return None
    prose = _QUOTED.sub("", text).strip()
    if prose and (foreign_prose(prose) or _UNLOCALIZED.search(prose)):
        return None
    # Leave user-provided terms, quoted foreign text and technical names intact.
    # Only flag isolated lower-case prose words in otherwise Japanese speech.
    if re.search(r"[ぁ-ゖァ-ヺ]", prose):
        terms = set(_LATIN.findall(reference.casefold()))
        words = set(_LATIN.findall(re.sub(r"https?://\S+", "", prose)))
        if words - terms:
            return None
    if re.match(r"^\s*(?:\{\s*\x22|\[\s*\x22)", text):
        return None
    return text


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
