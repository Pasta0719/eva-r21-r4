"""Checks shared by dialogue and deliberation; no retrieval or policy effects."""
from __future__ import annotations

import re

from ..perception.documents import _japanese_terms

_STOP={"function","return","async","self","import","from","unknown","query",
       "json","role","data","idea","true","false","none","private","model"}


def source_terms(text):
    value=str(text)
    return _japanese_terms(value) | ({m.casefold() for m in re.findall(
        r"(?<![A-Za-z0-9_])[A-Za-z_][A-Za-z_0-9]{3,}(?![A-Za-z0-9_])",value)} - _STOP)


def linked_text(prose, evidence, before=""):
    """Reject an exact/near prompt echo without new source-bound wording.

    Overlap is only a necessary support signal, not proof of entailment.
    """
    sought=source_terms(prose)-source_terms(before)
    return bool(sought & source_terms(" ".join(evidence)))


def strip_exact_question_prefix(query,prose):
    clean=prose.strip()
    if not clean.startswith(query) or not re.search(r"[？?。]\s*$",query):
        return clean
    remainder=clean[len(query):].lstrip()
    return remainder if remainder else clean


# Narrow, symmetric surface-form check. Preserve the cited decision and the
# object/action string, rather than trying to infer polarity from keywords.
_NEGATED_STEP = re.compile(r"([一-龯ァ-ヺA-Za-z0-9]{1,16}を)([一-龯ぁ-ん]{1,12}?)([かがさたなばまらわ])ず[、\s]*([^。！？\n]{4,45})(?=[。！？\n]|$)")
_POSITIVE_FORMS = {
    "か": ("き", "いて"), "が": ("ぎ", "いで"), "さ": ("し", "して"),
    "た": ("ち", "って"), "な": ("に", "んで"), "ば": ("び", "んで"),
    "ま": ("み", "んで"), "ら": ("り", "って"), "わ": ("い", "って"),
}


def reverses_explicit_prohibition(prose, evidence):
    """Recognize a narrow source/outcome match with a reversed explicit action.

    Requiring the same object, verb stem and verbatim result limits false
    positives. No inference for opaque paraphrases or conflicts in evidence.
    """
    for source in evidence:
        for m in _NEGATED_STEP.finditer(source):
            name, stem, negative, outcome = m.groups()
            if re.search("とき|場合|ただし|ではな|わけでは|とは限", outcome):
                continue
            forms="|".join(map(re.escape,_POSITIVE_FORMS[negative]))
            reversed_step=re.compile(re.escape(name+stem)+r"(?:"+forms+r")[、\s]*"+
                                     re.escape(outcome)+r"(?=[。！？\n]|$)")
            if not reversed_step.search(prose):
                continue
            if any(reversed_step.search(other) for other in evidence):
                continue
            return True
    return False



def role_instruction_echo(idea_key, role_key):
    """Identify one superficial character edit in a long, source-less role echo."""
    if min(len(idea_key),len(role_key))<22 or abs(len(idea_key)-len(role_key))>1:
        return False
    if len(idea_key)==len(role_key):
        return sum(a!=b for a,b in zip(idea_key,role_key))<=1
    short,long=sorted((idea_key,role_key),key=len)
    at=next((i for i,pair in enumerate(zip(short,long)) if pair[0]!=pair[1]),len(short))
    return short[at:]==long[at+1:]


# Scope is the position on the relation, not presence of an "only" token.
# For simple affirmative source sentences, separate a restriction on the
# object from a claimed restriction on an otherwise identical destination.
_OBJECT_ONLY_ROUTE = re.compile(
    r"(?:だけ|のみ)を(?P<dest>[一-龯々ァ-ヺーA-Za-z0-9の]{2,24})"
    r"(?P<link>に|へ)(?P<verb>戻す|置く|移す|入れる|分ける|掲示する|保管する|並べる)(?=[。！？\n]|$)"
)


def moves_exclusivity_to_destination(prose, evidence):
    """Detect unsupported destination exclusivity in a narrow explicit route.

    Keep quoted language, questions, uncertain scope and additional source
    license outside this assertion check. Not a general entailment test.
    """
    if not prose:
        return False
    spans = [s.strip() for s in re.split(r"[。\n]", prose)]
    for source in evidence:
        for m in _OBJECT_ONLY_ROUTE.finditer(source):
            anchor=re.escape(m["dest"])
            marker=rf"{anchor}(?:(?:に|へ)(?:だけ|のみ)|(?:だけ|のみ)(?:に|へ))"
            # Another cited passage using explicit destination scope may
            # establish that narrower route; don't override it here.
            if any(re.search(marker, body) for body in evidence):
                continue
            for span in spans:
                if not re.search(r'[「」『』"「？?]', span) and re.fullmatch(
                        r"[^。！？]{1,56}を"+marker+re.escape(m["verb"]),span):
                    return True
    return False
