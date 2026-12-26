"""Executable local search contract and conservative progress classification."""
import re
import unicodedata

from ..kernel import digest
from .proposal_checks import source_terms
from .semantic import object_schema, array_schema
from .resolution_phases import STR

SEARCH = object_schema(terms=array_schema(STR(48), 5), scope={"enum":["documents","memory","both"]},
                       files=array_schema(STR(96), 3),
                       catalogue_id=STR(8),
                       mode={"enum":["terms","compare","lines"]},
                       lines={**array_schema({"type":"integer","minimum":1,"maximum":9_000_000},2),"minItems":2})
SEARCH["required"]=["terms","scope","files"]

# The alternatives are model-facing choices, never auto-executed repairs.
WIRE_GUIDE=("recallのtermsは全語が同じ約400字の抜粋に揃う場合だけ取得できる。通常1〜2語。"
            "資料にありそうな短い語幹・識別子を使い、活用形・助詞付きの句を避ける。"
            "離れた条件はcompare（documents・異なる2語以上・lines省略）、文脈はlines（documents・目録IDか資料名1件・terms=[]・12行以内）。"
            "terms最大5件・合計160字、files最大3件。filesは目録の資料名（basename）のみでパスは書かない。1資料はcatalogue_idが確実。filesはdocuments部分の絞り込みで、scope=bothでは記憶も検索する。catalogue_id指定時はscope=documents。"
            "missingに不足を書く。同じ条件は繰り返せない。")
REPAIRS={
    "file_selector_requires_documents_scope":("scope_documents_keep_files","drop_files_keep_scope"),
    "filename_must_be_basename":("use_catalogue_id_for_one_document","use_basename_from_catalogue"),
    "terms_exceed_total_length":("shorten_terms_total_at_most_160","drop_a_term"),
    "term_requires_letter_or_digit":("use_term_with_letter_or_digit","drop_symbol_only_term"),
    "catalogue_alias_not_available":("use_sent_catalogue_id","search_by_terms_without_catalogue_id"),
    "catalogue_alias_filename_conflict":("keep_catalogue_id_drop_files","keep_filename_drop_catalogue_id"),
    "lines_requires_empty_terms":("lines_drop_terms_keep_range","terms_drop_range_keep_terms"),
    "range_requires_lines_mode":("lines_drop_terms_keep_range","terms_drop_range_keep_terms"),
    "terms_and_range_require_single_mode":("lines_drop_terms_keep_range","terms_drop_range_keep_terms"),
    "lines_requires_one_document":("lines_select_one_document","terms_without_range"),
    "lines_requires_ordered_range_of_at_most_12":("lines_select_ordered_range_at_most_12",),
    "compare_requires_documents_and_two_terms":("compare_select_two_terms_and_documents","terms_without_range"),
    "terms_requires_nonempty_search_terms":("terms_select_search_words","lines_select_one_document"),
}



def normalized(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


_SMALL_KANA=str.maketrans("ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮヵヶ",
                          "あいうえおつやゆよわアイウエオツヤユヨワカケ")
_VERB_TAILS=("される","させる","している","していた","する","した","して","される",
             "られる","ない","ます","である","たい","かった","れる","せる","いる","いた","る","た","て")

def match_key(value):
    """Retrieval-only matching key; display and citation text never change.

    Absorbs kana kind, small kana, long-vowel marks, Japanese spacing and
    punctuation, ASCII separators, and common verb tails so a term the
    model wrote in one form can still retrieve a window written in
    another.  Citation binding still requires the exact original text,
    so a looser retrieval match can never become evidence by itself.
    """
    text=unicodedata.normalize("NFKC",value).casefold()
    text="".join(chr(ord(c)+0x60) if "ぁ"<=c<="ゖ" else c for c in text)
    text=text.translate(_SMALL_KANA).replace("ー","")
    text=re.sub(r"[\s、。・,.!?！？「」『』()（）\[\]{}:;：；/\\|]+","",text)
    text=re.sub(r"[-_]+","",text)
    return text


def _term_key(term):
    key=match_key(term)
    for tail in _VERB_TAILS:
        tail_key=match_key(tail)
        if key.endswith(tail_key) and len(key)-len(tail_key)>=2:
            return key[:-len(tail_key)]
    return key


def has_term(term, text):
    # An ASCII identifier/value does not match merely as a substring of
    # another identifier/value; Japanese phrases still use literal matching.
    def wordlike(c):
        return c.isascii() and (c.isalnum() or c=="_")
    if term and wordlike(term[0]) and wordlike(term[-1]):
        if re.search(r"(?<![A-Za-z0-9_])"+re.escape(term)+r"(?![A-Za-z0-9_])",text):
            return True
        # A digit/letter boundary inside an identifier is a form-only
        # miss (5060 in 5060Ti, RTX in RTX5060); letter-letter substrings
        # (cat in catalog) stay refused.
        key=match_key(term)
        if key and (key[0].isdigit() or key[-1].isdigit() or "-" in term or "_" in term):
            return key in match_key(text)
        # A letter term directly followed by digits (RTX in RTX5060) is
        # the same identifier family; letter-letter stays refused.
        return bool(key) and re.search(re.escape(key)+r"(?=[0-9])",match_key(text)) is not None
    return _term_key(term) in match_key(text)


class TermFeedback:
    """Bounded near-miss accounting for a terms-mode search.

    Navigation diagnostics only: observing a term in a window never makes
    that window retrieved, and the summary carries term indexes (positions
    in the model's own conditions.terms), never source text. It exists so a
    zero-result search can say *which* form of miss happened -- a term seen
    nowhere, terms seen but never in one window, or a full window that was
    already read / cut off -- instead of an undifferentiated no_local_match
    the model cannot act on within its action budget.
    """

    def __init__(self, terms):
        self.terms = list(terms)
        self.seen = set()
        self.best = 0
        self.windows = 0

    def observe(self, hits):
        if not self.terms:
            return
        self.windows += 1
        self.seen.update(hits)
        # First window reaching the maximum wins, so the summary is
        # deterministic for a given scan order.
        if len(hits) > self.best:
            self.best = len(hits)
            self.best_missing = [i for i, t in enumerate(self.terms)
                                 if t not in hits]

    def summary(self):
        if not self.terms:
            return None
        seen_idx = [i for i, t in enumerate(self.terms) if t in self.seen]
        return {"term_count": len(self.terms),
                "best_window_term_count": self.best,
                "missing_in_best_window": getattr(
                    self, "best_missing", list(range(len(self.terms)))),
                "terms_seen_somewhere": seen_idx,
                "terms_seen_nowhere": [i for i in range(len(self.terms))
                                       if i not in seen_idx],
                "windows_observed": self.windows}


class SearchPlanError(ValueError):
    """A refused plan with bounded diagnostics and no raw model arguments."""

    def __init__(self, status, cause, *, scope, mode, terms, files, lines, alias, locator):
        super().__init__(status)
        self.details = {
            "cause": cause,
            "scope": scope,
            "mode": mode,
            "term_count": len(terms),
            "file_count": len(files),
            "line_range_supplied": lines is not None,
            "catalogue_binding": alias,
            **({"repair_options": list(REPAIRS[cause])} if cause in REPAIRS else {}),
            **({"catalogue_id": locator} if locator else {}),
            **({"lines": list(lines)} if isinstance(lines, (list, tuple)) and len(lines) == 2
               and all(type(n) is int and 1 <= n <= 9_000_000 for n in lines) else {}),
        }


def diagnostic(error):
    """Only expose diagnostics produced by this validator, not raw error text."""
    return {"search_error": error.details} if isinstance(error, SearchPlanError) else {}


def _basename_selector(value):
    """Basename of a path-form selector, or None if it must refuse.

    Path form and basename form are the same selector: the retrieval
    layer only equality-matches observed filenames/titles and never
    opens a filesystem path. Traversal segments and title-like colons
    (``study: results``) refuse; a trailing line reference
    (``file.py:123``, ``dir/file.py:10-20``) is stripped.
    """
    text=value.strip(" \"'`")
    text=re.sub(r":\d+(?:-\d+)?$","",text)
    if ".." in re.split(r"[/\\]",text):
        return None
    if "/" in text or "\\" in text:
        base=re.split(r"[/\\]",text)[-1]
        base=re.sub(r"^[^:]{1,3}:","",base) if re.match(r"^[A-Za-z]:",base) else base
    elif ":" in text:
        head,_,tail=text.partition(":")
        if len(head)==1 and head.isalpha() and tail:
            base=tail
        else:
            return None
    else:
        base=text
    return base if base and base not in {".",".."} else None


def plan_for(plan, catalogue=None):
    """Normalize only executable fields, never interpret prose as executable instructions."""
    raw = plan.get("search_plan")
    if not raw:
        return None
    terms = sorted({normalized(t) for t in raw["terms"] if normalized(t)})
    files = sorted({normalized(t) for t in raw["files"] if normalized(t)})
    scope = raw["scope"]
    declared_mode = raw.get("mode")
    mode = declared_mode or "terms"
    lines = raw.get("lines")
    alias = "none"
    locator = None
    bound = None
    repairs = []

    def reject(status, cause):
        raise SearchPlanError(status, cause,
                              scope=scope if scope in {"documents", "memory", "both"} else "invalid",
                              mode=mode if mode in {"terms", "compare", "lines"} else "invalid",
                              terms=terms, files=files, lines=lines, alias=alias, locator=locator)

    if "catalogue_id" in raw:
        selector = raw["catalogue_id"].strip().upper()
        # A numeric locator is safe diagnostic metadata; do not echo arbitrary
        # model-generated strings presented as an alias.
        locator = selector if re.fullmatch(r"N[1-9][0-9]?", selector) else None
        bound = (catalogue or {}).get(selector)
        alias = "sent" if bound else "not_bound_to_wire_catalogue"
        if not bound:
            reject("catalogue_target_not_sent_or_conflicting", "catalogue_alias_not_available")
        target = normalized(bound["file"])
        if files and [_basename_selector(f) for f in files] != [target]:
            reject("catalogue_target_not_sent_or_conflicting", "catalogue_alias_filename_conflict")
        # Redundant, consistent selectors describe exactly the same snapshot.
        files = [target]
        if scope != "documents":
            # A catalogue locator can only name a document; narrowing the
            # scope is the unique reading, not a guess.
            scope = "documents"
            repairs.append("catalogue_scope_narrowed_to_documents")
    elif len(files) == 1 and scope == "documents":
        matching = [entry for entry in (catalogue or {}).values()
                    if normalized(entry["file"]) == files[0]]
        bound = matching[0] if len(matching) == 1 else None
    if files and scope != "documents":
        if mode in {"lines", "compare"} or (len(files) == 1 and not terms):
            # lines/compare are documents-only by definition; narrowing
            # is the unique reading.
            scope = "documents"
            repairs.append("file_scope_narrowed_to_documents")
        elif scope == "memory" and terms:
            # files can only narrow documents; keeping both intents
            # means searching memory plus the named documents.
            scope = "both"
            repairs.append("file_scope_widened_to_both")
        # scope=both with files+terms is executable as-is: the
        # retrieval layer narrows documents by files and searches
        # memory by terms. Refusing it was a form-only drop of the
        # most natural recall shape.
    if any("/" in f or "\\" in f or ":" in f or f in {".", ".."} for f in files):
        # Reduce path form to the basename selector the model could
        # have written directly; identical conditions and fingerprint,
        # so no repair is recorded. Uncatalogued basenames execute and
        # return explicit_not_observed feedback instead of a form
        # failure loop; ambiguous same-name snapshots are excluded by
        # the retrieval layer. A unique catalogue match still binds
        # the snapshot for lines/switch.
        resolved=[]
        for f in files:
            base=_basename_selector(f)
            if base is None:
                reject("invalid_local_search_conditions", "filename_must_be_basename")
            matching=[entry for entry in (catalogue or {}).values()
                      if normalized(entry["file"])==base]
            if len(matching)==1 and bound is None and len(files)==1:
                bound=matching[0]
            resolved.append(base)
        files=sorted(set(resolved))
    if declared_mode is None and lines is not None and terms:
        reject("invalid_comparison_conditions", "terms_and_range_require_single_mode")
    if (len(files) == 1 and scope == "documents" and not terms
            and declared_mode in {None, "lines"}):
        # Compatible filename-only navigation. An explicit range with no
        # terms is also unambiguous when mode was omitted. A declared terms
        # or compare mode is not silently converted into another action.
        mode = "lines"
        if lines is None:
            lines = [1, 12]
    if mode == "lines":
        if scope != "documents" or len(files) != 1:
            reject("invalid_line_range", "lines_requires_one_document")
        if terms:
            reject("invalid_line_range", "lines_requires_empty_terms")
        if (not isinstance(lines,(list,tuple)) or len(lines)!=2
                or not all(type(n) is int and 1<=n<=9_000_000 for n in lines)):
            reject("invalid_line_range", "lines_requires_ordered_range_of_at_most_12")
        lines=list(lines)
        if lines[1] < lines[0]:
            lines.reverse()
            repairs.append("lines_range_reordered")
        if lines[1] - lines[0] > 11:
            lines[1] = lines[0] + 11
            repairs.append("lines_range_clamped_to_12")
    elif lines is not None:
        reject("invalid_comparison_conditions", "range_requires_lines_mode")
    elif mode == "compare":
        if scope != "documents":
            # Compare is defined over documents only; narrowing is unique.
            scope = "documents"
            repairs.append("compare_scope_narrowed_to_documents")
        if len(terms) == 1:
            # One distinct term after normalization: terms mode is the
            # same executable search.
            mode = "terms"
            repairs.append("compare_single_term_as_terms")
        elif len(terms) < 2:
            reject("invalid_comparison_conditions", "compare_requires_documents_and_two_terms")
    if not terms and mode != "lines":
        reject("invalid_local_search_conditions", "terms_requires_nonempty_search_terms")
    usable=[t for t in terms if any(ch.isalnum() for ch in t)]
    if usable and len(usable) < len(terms):
        terms=usable
        repairs.append("symbol_only_terms_dropped")
    if sum(map(len, terms)) > 160:
        reject("invalid_local_search_conditions", "terms_exceed_total_length")
    if any(not any(ch.isalnum() for ch in t) for t in terms):
        reject("invalid_local_search_conditions", "term_requires_letter_or_digit")
    return {"terms":terms,"scope":scope,"files":files,
            **({"repairs":repairs} if repairs else {}),
            **({"mode":mode} if mode!="terms" else {}), **({"lines":lines} if mode=="lines" else {}),
            **({"document":{k:bound[k] for k in ("id","sha256")}} if bound else {})}


def fingerprint(action, row, plan, *, search=None, authority=None):
    if action=="recall":
        # Dynamic source count and model prose are not the attempted method.
        query=search if search else {"legacy_terms":sorted(source_terms(plan["missing"])) or normalized(plan["missing"])}
        revision=row.get("search_input_revision")
        # When an exact snapshot is bound, use its identity rather than the
        # transient catalogue alias. Otherwise keep legacy attempt identity.
        if search and search.get("document"):
            query={k:v for k,v in search.items() if k!="files"}
            return digest(["local_search_snapshot_v1",query,revision])
        return digest(["local_search_v2",query,revision])
    if action=="public":
        return digest(["public_v2", (authority or {}).get("event_id")])
    # Two genuinely different calculation objectives can compile to the same
    # executable plan; the executor separately checks normalized operations.
    return digest([action,normalized(plan.get("calculation_goal") or plan["missing"]),
                   sorted({(r["sha256"],r["line"],r["end_line"]) for r in row["refs"]})])


def learning_fingerprint(base, row, choices):
    """Scope a ``learn`` intent to the material it could actually use.

    The base fingerprint is only action + normalized gap + refs, so the
    same wording chosen before independent material arrived (or before a
    different dataset group became eligible) collided with the choice
    made after arrival and was rejected as a repeated intent, even
    though the executable learning scope had changed.  Folding in the
    request that supplied the material, the arrival episodes recorded
    for this session, and the currently eligible dataset groups makes
    each materially distinct scope a distinct intent, while an
    unchanged scope keeps one identity and stays subject to the
    repeated-intent guard.  Only opaque identities and document hashes
    enter the digest: no examples, labels, or split contents.  True
    duplicate execution of one dataset remains the executor's
    execution-key check, not this intent guard.  With no eligible
    material there is nothing new to scope to, so the base identity
    (and every other action's identity) is unchanged.
    """
    if not choices:
        return base
    datasets=[]
    for key,group in choices.values():
        spec=group.get("spec") or {}
        datasets.append([
            key,
            group.get("_independent_ticket"),
            [spec.get(field) for field in
             ("dataset","criterion","input_type","output_type")],
            [sorted(entry[1] if isinstance(entry,(list,tuple)) and len(entry)>1
                    else entry for entry in group.get(split,[]))
             for split in ("training","holdout","replay")],
        ])
    preparation=row.get("learning_preparation") or {}
    arrivals=[entry.get("datasets") for entry in row.get("journal",[])
              if entry.get("kind")=="learning_preparation"
              and entry.get("status")=="eligible_evaluation_sources_arrived"]
    return digest(["learning_material_scope_v1",base,
                   row.get("independent_request"),
                   [preparation.get(field) for field in
                    ("dataset","criterion","input_type","output_type")],
                   row.get("learning_admission_scope"),
                   row.get("registered_scope_resumptions") or [],
                   arrivals,
                   sorted(datasets,key=repr)])


def content_key(text):
    return digest(normalized(text))


def assessment(recalled, support, plan, previous=()):
    # Novelty and progress are different facts.  An empty search, or a
    # citation of a previously held source, does not make a grounded
    # interpretation worthless; it only means the search added nothing
    # new.  Citation exactness is checked by the caller either way.
    grounded=bool(support and plan.get("understanding","").strip())
    if not recalled.get("retrieved") and not recalled.get("memory_ids"):
        if grounded:
            return "interpretation_on_prior_source_after_empty_search", support
        return "no_new_information", None
    if not grounded:
        return "no_source_bound_assessment", None
    ref=support["ref"]
    if ref.get("origin")=="saved_memory":
        if ref["record_id"] not in recalled.get("memory_ids",[]):
            return "interpretation_tied_to_prior_source", support
    else:
        keys=("document_id","sha256","line","end_line","chunk_id","offset","end_offset")
        retrieved={tuple(item.get(k) for k in keys) for item in recalled["retrieved"]}
        tied=tuple(ref.get(k) for k in keys) in retrieved or any(
            item.get("document_id")==ref.get("document_id")
            and item.get("sha256")==ref.get("sha256")
            and (item.get("chunk_id")==ref.get("chunk_id")
                 or (item.get("text") and normalized(support["quote"]) in normalized(item["text"])))
            for item in recalled["retrieved"])
        if not tied:
            # Synthesis across old and new sources citing the old side is
            # grounded progress, just not new-source progress.
            return "interpretation_tied_to_prior_source", support
        quote=normalized(support["quote"])
        if any(tuple(item.get(k) for k in keys) not in retrieved and quote in normalized(item["text"])
               for item in previous):
            # The quote is in the newly retrieved window too (checked
            # above by exact tuple); re-confirmation is not duplication.
            pass
    conditions=recalled.get("conditions") or {}
    terms=conditions.get("terms",[])
    if not terms and conditions.get("mode")!="lines":
        return "unscoped_interpretation", None
    quote=normalized(support["quote"])
    if terms and all(has_term(term,quote) for term in terms):
        return "criterion_witnessed_provisional", support
    # The exact quote and wire provenance are checked by the caller.
    # Literal retrieval terms are routing hints, not an entailment test.
    return "quote_bound_interpretation_provisional", support
