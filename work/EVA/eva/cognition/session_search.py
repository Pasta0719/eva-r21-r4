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
WIRE_GUIDE=("recallのsearch_planは一方式。termsは検索語を指定しlinesを省略。"
            "linesはdocuments・提示済み目録IDまたは資料名1件・terms=[]・最大12行。"
            "compareはdocuments・検索語2件以上・linesを省略。memory/bothにファイルを指定しない。")
REPAIRS={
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


def has_term(term, text):
    # An ASCII identifier/value does not match merely as a substring of
    # another identifier/value; Japanese phrases still use literal matching.
    def wordlike(c):
        return c.isascii() and (c.isalnum() or c=="_")
    if wordlike(term[0]) and wordlike(term[-1]):
        return re.search(r"(?<![A-Za-z0-9_])"+re.escape(term)+r"(?![A-Za-z0-9_])",text) is not None
    return term in text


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
        if files and files != [target]:
            reject("catalogue_target_not_sent_or_conflicting", "catalogue_alias_filename_conflict")
        # Redundant, consistent selectors describe exactly the same snapshot.
        files = [target]
    elif len(files) == 1 and scope == "documents":
        matching = [entry for entry in (catalogue or {}).values()
                    if normalized(entry["file"]) == files[0]]
        bound = matching[0] if len(matching) == 1 else None
    if files and scope != "documents":
        reject("invalid_local_search_conditions", "file_selector_requires_documents_scope")
    if any("/" in f or "\\" in f or ":" in f or f in {".", ".."} for f in files):
        # A path naming exactly one catalogued document is the same
        # selector as its basename; refusing it is a form-only drop.
        # Ambiguous or uncatalogued paths still refuse: the basename
        # alone would not identify which snapshot was meant.
        resolved=[]
        for f in files:
            base=re.split(r"[/\\:]",f)[-1]
            matching=[entry for entry in (catalogue or {}).values()
                      if normalized(entry["file"])==base]
            if len(matching)!=1:
                reject("invalid_local_search_conditions", "filename_must_be_basename")
            resolved.append(base)
            if bound is None and len(files)==1:
                bound=matching[0]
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
                or not all(type(n) is int and 1<=n<=9_000_000 for n in lines)
                or not 0 <= lines[1] - lines[0] <= 11):
            reject("invalid_line_range", "lines_requires_ordered_range_of_at_most_12")
        lines=list(lines)
    elif lines is not None:
        reject("invalid_comparison_conditions", "range_requires_lines_mode")
    elif mode == "compare" and (len(terms) < 2 or scope != "documents"):
        reject("invalid_comparison_conditions", "compare_requires_documents_and_two_terms")
    if not terms and mode != "lines":
        reject("invalid_local_search_conditions", "terms_requires_nonempty_search_terms")
    if sum(map(len, terms)) > 160:
        reject("invalid_local_search_conditions", "terms_exceed_total_length")
    if any(not any(ch.isalnum() for ch in t) for t in terms):
        reject("invalid_local_search_conditions", "term_requires_letter_or_digit")
    return {"terms":terms,"scope":raw["scope"],"files":files,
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


def content_key(text):
    return digest(normalized(text))


def assessment(recalled, support, plan, previous=()):
    if not recalled.get("retrieved") and not recalled.get("memory_ids"):
        return "no_new_information", None
    if not support or not plan.get("understanding","").strip():
        return "no_source_bound_assessment", None
    ref=support["ref"]
    # A previously cited source cannot count as progress on a new search.
    if ref.get("origin")=="saved_memory":
        if ref["record_id"] not in recalled.get("memory_ids",[]):
            return "not_tied_to_retrieved_source", None
    else:
        keys=("document_id","sha256","line","end_line","chunk_id","offset","end_offset")
        retrieved={tuple(item.get(k) for k in keys) for item in recalled["retrieved"]}
        if tuple(ref.get(k) for k in keys) not in retrieved:
            return "not_tied_to_retrieved_source", None
        quote=normalized(support["quote"])
        if any(tuple(item.get(k) for k in keys) not in retrieved and quote in normalized(item["text"])
               for item in previous):
            return "duplicate_information", None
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
