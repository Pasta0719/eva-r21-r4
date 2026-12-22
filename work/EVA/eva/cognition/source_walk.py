"""Bounded retrieval over saved Python observations, never imported or executed."""
from __future__ import annotations

import ast
import io
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from .source_facts import logic
from ..perception.documents import (LINE, OBS_REF, SOURCE_INTENT, bare_scope_text,
                                    chunks, reference, targets)

MAX_CATALOGUE = 256
MAX_FILES = 32
MAX_CHARS = 600_000
MAX_TOTAL_CHARS = 1_500_000
MAX_EDGES = 12
FLOW = re.compile(r"呼び出|呼出|処理経路|流れ|まで.*(?:処理|内部)|横断|相互|各ファイル|つなが|どう届|経由|\b(call graph|pipeline|across|trace|through)\b", re.I)
RELATION = re.compile(r"関連|関係|連携|経路|流れ|追[うっ]|\b(call|connect|reach|flow)\b", re.I)
LEXICON = (
    (r"質問|対話|応答|回答|返答|チャット|会話|chat|reply|question|response",
     "chat reply respond question conversation dialogue answer response message prompt"),
    (r"入力|送信|受[け信]|投入|出発|ingress|submit",
     "input submit receive send accept entry request ingress enqueue start"),
    (r"表示|画面|描画|届|出力|display|render|show",
     "display render show paint sethtml settext result output emit deliver present"),
    (r"認知|思考|自律|考え|cognit|thought|deliberat",
     "cognition think thought deliberate deliberation activity workspace process advance"),
    (r"検索|取得|探[すし]|根拠|照合|retriev|lookup",
     "search retrieve retrieval lookup evidence resolve match read fetch index"),
    (r"並べ|整列|順序|順番|前後|先に|後から|時系列|sort|order",
     "order ordered sort rank arrange chronology sequence"),
    (r"保存|記録|永続|書き込|persist|record|sav",
     "save persist record store write commit episode put journal"),
    (r"観測|取り込|読[みむ]|import|ingest|observ",
     "observe observation ingest import read snapshot capture load"),
    (r"計算|集計|変換|算出|正規化|transform|comput",
     "calculate compute aggregate summarize transform convert normalize normalise"),
    (r"待機|待って|返事を作|並行|途中|割り込|止ま|並走|保留|pending|pause|schedule",
     "pending worker schedule cancel defer lock loop resume process"),
    (r"通知|知らせ|配信|notify|publish",
     "notify notice publish deliver announce callback"),
)
SYMBOL = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
CAMEL = re.compile(r"([a-z0-9])([A-Z])")
JP = re.compile(r"[ぁ-んァ-ヶ一-龯]{2,}")


def _words(s):
    return set(SYMBOL.findall(CAMEL.sub(r"\1_\2", s).lower().replace("_", " "))) | set(SYMBOL.findall(s.casefold()))


def _bigrams(s):
    return {part[i:i+2] for part in JP.findall(s) for i in range(len(part)-1)}


def wants_walk(query, *, anchor=None, explicit=()):
    """Exact lines/version requests retain their existing source boundary."""
    query = bare_scope_text(query)
    if LINE.search(query) or re.search(r"更新前|改版前|前の版|以前の版|ひとつ前|先週|先月|昨年|older revision|previous version", query):
        return False
    if anchor and anchor.get("ext") not in (".py",".pyi") and anchor.get("analysis",{}).get("language")!="python":
        return False
    return bool((anchor or len(explicit)>1 or (OBS_REF.search(query) and SOURCE_INTENT.search(query)))
                and (FLOW.search(query) or (RELATION.search(query) and len(explicit) < 2)))


def _logical(row):
    p = PurePosixPath(row.get("installed_relative") or row["filename"])
    return ".".join(p.parts[:-1] if p.name == "__init__.py" else (*p.parts[:-1], p.stem))


def _qualified(base, module, package):
    if not module.startswith("."):
        return module
    n = len(module)-len(module.lstrip("."))
    ancestors = base.split(".") if package else base.split(".")[:-1]
    if n > len(ancestors):
        # A user-observed flat file exposes no parent path. Matching basename
        # is only a possible linkage, never a package identity assertion.
        return module
    return ".".join([*ancestors[:len(ancestors)-n+1], *filter(None, (module[n:],))])


def _catalogue(store, anchor, explicit):
    raw = store.db.execute("""
        SELECT id, json_extract(body,'$.origin') AS origin,
          json_extract(body,'$.filename') AS filename, json_extract(body,'$.installed_relative') AS installed_relative,
          json_extract(body,'$.sha256') AS sha256, json_extract(body,'$.status') AS status,
          json_extract(body,'$.characters') AS characters, json_extract(body,'$.analysis.language') AS language
        FROM observed_documents WHERE json_extract(body,'$.ext') IN ('.py','.pyi')
          OR json_extract(body,'$.analysis.language') = 'python'
        ORDER BY json_extract(body,'$.stages.waiting') DESC, id DESC LIMIT ?
    """, (MAX_CATALOGUE+1,)).fetchall()
    unique = {}
    for row in map(dict, raw[:MAX_CATALOGUE]):
        unique.setdefault(row["origin"] or row["id"], row)
    if anchor and (anchor.get("ext") in {".py",".pyi"} or anchor.get("analysis",{}).get("language")=="python"):
        unique[anchor.get("origin") or anchor["id"]] = anchor
    return list(unique.values()), len(raw)>MAX_CATALOGUE


def _dotted(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        if base:
            return base + "." + node.attr
    return ""


@dataclass
class Unit:
    key: tuple
    name: str
    line: int
    end: int
    calls: list = field(default_factory=list)
    hints: str = ""
    local: set = field(default_factory=set)


class Index(ast.NodeVisitor):
    def __init__(self, doc, tree, text):
        self.doc = doc
        self.name = _logical(doc)
        self.package = bool(doc.get("installed_relative") and doc["filename"]=="__init__.py")
        self.units, self.imports, self.classes = {}, {}, set()
        self.fields = defaultdict(set)
        self.shadowed = set()
        self.connects = []
        self.scope, self.unit, self.lambda_depth = [], None, 0
        self.lines = io.StringIO(text, newline=None).read().split("\n")
        self.logic = logic(tree,self.lines)
        self.visit(tree)

    def visit_ClassDef(self, node):
        self.scope.append(node.name)
        self.classes.add(".".join(self.scope))
        before = self.unit
        self.unit = None
        for child in node.body:
            self.visit(child)
        self.unit = before
        self.scope.pop()

    def visit_FunctionDef(self, node):
        self.scope.append(node.name)
        name = ".".join(self.scope)
        unit = Unit((self.doc["id"],name), name, node.lineno, node.end_lineno or node.lineno,
                    hints=ast.get_docstring(node, clean=False) or "",
                    local={n.arg for n in [*node.args.posonlyargs,*node.args.args,*node.args.kwonlyargs,
                                    *filter(None,(node.args.vararg,node.args.kwarg))]})
        before, self.unit = self.unit, unit
        self.units[name] = unit
        for child in node.body:
            self.visit(child)
        self.unit = before
        self.scope.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ImportFrom(self, node):
        if not self.scope:
            for alias in node.names:
                if alias.name != "*":
                    self.imports[alias.asname or alias.name] = (("."*node.level)+(node.module or ""),alias.name,node.lineno)
        elif self.unit:
            self.unit.local.update(alias.asname or alias.name for alias in node.names)

    def visit_Import(self, node):
        if not self.scope:
            for alias in node.names:
                name = alias.asname or alias.name.split(".")[0]
                self.imports[name] = (alias.name if alias.asname else name,"",node.lineno)
        elif self.unit:
            self.unit.local.update(alias.asname or alias.name.split(".")[0] for alias in node.names)

    def visit_Name(self, node):
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            if self.unit:
                self.unit.local.add(node.id)
            elif not self.scope:
                self.shadowed.add(node.id)

    def visit_Assign(self, node):
        if len(self.scope)==2 and self.scope[0] in self.classes and self.scope[-1]=="__init__":
            for target in node.targets:
                name = _dotted(target)
                if name.startswith("self.") and name.count(".")==1:
                    branches=(node.value.body,node.value.orelse) if isinstance(node.value,ast.IfExp) else (node.value,)
                    ctors={_dotted(branch.func) if isinstance(branch,ast.Call) else "" for branch in branches}
                    value=next(iter(ctors)) if len(ctors)==1 else ""
                    # Never treat an arbitrary factory or an unresolved dynamic value
                    # as a constructor. The resolver later requires a known class.
                    self.fields[(self.scope[0], name[5:])].add(value)
        self.generic_visit(node)

    def visit_Lambda(self, node):
        self.lambda_depth += 1
        self.generic_visit(node)
        self.lambda_depth -= 1

    def visit_Call(self, node):
        if self.unit and (name := _dotted(node.func)) and len(self.unit.calls)<256:
            self.unit.calls.append((name,node.lineno,self.lambda_depth>0))
            if name.endswith(".connect") and node.args and (ref:=_dotted(node.args[0])).startswith("self."):
                self.connects.append((self.unit.key,name.rsplit(".",1)[0],ref,node.lineno))
        self.generic_visit(node)


def _load(store, doc):
    if doc["status"] not in {"read", "processing", "complete"} or "chunk_count" not in doc:
        return None, "observed_not_ready"
    if not isinstance(doc.get("characters"), int) or doc["characters"]>MAX_CHARS:
        return None, "search_budget"
    try:
        data, cursor = [], 0
        for row in chunks(store,doc):
            if row is None or row["start"] != cursor or row["end"]-cursor != len(row["text"]):
                return None,"stored_content_unavailable"
            data.append(row["text"])
            cursor = row["end"]
        if cursor!=doc.get("characters") or not data:
            return None,"stored_content_unavailable"
        text = "".join(data)
    except (ValueError, TypeError, KeyError, IndexError):
        return None,"stored_content_unavailable"
    try:
        return Index(doc, ast.parse(text), text),None
    except (SyntaxError,ValueError,RecursionError,OverflowError):
        return None,"observed_structure_unavailable"


GAP = {
    "not_observed": "対応する資料は観測一覧にありません",
    "catalogue_budget": "観測一覧の検索上限に達したため、未観測とは判定できません",
    "observed_not_ready": "観測記録はありますが、読み取りが未完了か失敗しています",
    "stored_content_unavailable": "観測記録はありますが、保存断片を取り出せません",
    "search_budget": "観測済みですが、今回の探索上限で本文を取得していません",
    "observed_structure_unavailable": "観測済みですが、構文を解析できません",
    "definition_not_found": "対応資料は観測・検索済みですが、対応する直接定義を確認できません",
    "ambiguous_snapshot": "観測済みの候補が複数あり、定義先を確定できません",
}


class Search:
    def __init__(self, store, anchor, explicit):
        self.store, self.anchor = store, anchor
        self.rows,self.truncated = _catalogue(store,anchor,explicit)
        self.by_name,self.by_stem = defaultdict(list),defaultdict(list)
        for row in self.rows:
            if isinstance(row.get("filename"),str):
                self.by_name[_logical(row)].append(row)
                self.by_stem[PurePosixPath(row["filename"]).stem].append(row)
        self.index, self.status, self.chars = {}, {}, 0
        self.unit_count = 0

    def load(self, row):
        key = row["id"]
        if key in self.status:
            return self.index.get(key),self.status[key]
        weight = row.get("characters")
        if not isinstance(weight,int):
            self.status[key]="observed_not_ready"
        elif (len(self.index)>=MAX_FILES or self.chars+weight>MAX_TOTAL_CHARS):
            self.status[key]="search_budget"
        else:
            full = self.store.get("observed_documents", key)
            idx,status = _load(self.store,full) if full else (None,"stored_content_unavailable")
            self.status[key]=status
            if idx is not None:
                self.index[key]=idx
                self.chars += weight
                self.unit_count += len(idx.units)
        return self.index.get(key), self.status[key]

    def match(self, source, module):
        name = _qualified(source.name,module,source.package)
        options = self.by_name.get(name,[])
        if not options and (name.startswith(".") or not source.doc.get("installed_relative")):
            options = self.by_stem.get(name.rsplit(".",1)[-1],[])
        distinct = {}
        for r in options:
            distinct.setdefault(r.get("sha256") or r["id"],r)
        if len(distinct)!=1:
            return None, ("ambiguous_snapshot" if distinct else ("catalogue_budget" if self.truncated else "not_observed"))
        return next(iter(distinct.values())),None

    def find(self, index, name, line, *, simple=True):
        parts = name.split(".")
        if parts[0] in index.shadowed:
            return None,None,None,None,None
        if simple and len(parts)==1:
            # Lexical same-module definitions; only file-level here.
            if name in index.units or name in index.classes:
                return index,name,"same_module",None,None
        if parts[0] in index.imports:
            mod,symbol,declared = index.imports[parts[0]]
            rest = ([symbol] if symbol else []) + parts[1:]
            if mod.endswith(".") and rest:
                mod += rest.pop(0)
            row, gap = self.match(index,mod)
            if gap:
                return None,None,None,gap,(mod,name,line)
            to, gap = self.load(row)
            if gap:
                return None,None,None,gap,(mod,name,line)
            target = ".".join(rest)
            bound = ("exact_import" if _qualified(index.name,mod,index.package)==to.name
                     and index.doc.get("installed_relative") and to.doc.get("installed_relative")
                     else "observed_import_candidate")
            if target and (target in to.units or target in to.classes):
                return to,target,bound,None,declared
            return None,None,None,"definition_not_found",(mod,name,line)
        return None,None,None,None,None

    def edge(self,index,unit,call):
        name,line,deferred = call
        parts = name.split(".")
        owner = unit.name.split(".")[0]
        to,target,kind,gap,detail = (None,)*5
        outer_local=any(parts[0] in index.units[p].local for i in range(1,len(unit.name.split(".")))
                        if (p:=".".join(unit.name.split(".")[:i])) in index.units)
        if parts[0] in unit.local or outer_local:
            if parts[0] not in {"self","cls"}:
                if deferred and len(parts)==2:
                    return None,(unit.key,"",name,line,"dynamic_receiver")
                return None,None
        if parts[0]=="self" and owner in index.classes:
            if len(parts)==2 and owner+"."+parts[1] in index.units:
                to,target,kind=index,owner+"."+parts[1],"self_method"
            elif len(parts)==3:
                field_types=index.fields.get((owner,parts[1]),set())
                if len(field_types)==1 and (ctor:=next(iter(field_types))):
                    to,typ,kind,gap,detail=self.find(index,ctor,line)
                    if to and typ in to.classes:
                        target=typ+"."+parts[-1]
                        if target not in to.units:
                            to=None
                    else:
                        to=None
        elif len(parts)==1 and "." in unit.name:
            parent = unit.name.rsplit(".",1)[0]
            candidates = [unit.name+"."+name, parent+"."+name] if parent not in index.classes else [unit.name+"."+name]
            nesting = next((n for n in candidates if n in index.units),None)
            if nesting:
                to,target,kind=index,nesting,"local_definition"
            else:
                to,target,kind,gap,detail=self.find(index,name,line)
        else:
            to,target,kind,gap,detail=self.find(index,name,line)
        if to and target in to.classes:
            target += ".__init__"
        if to and target in to.units:
            return (unit.key, to.units[target].key, name,line,kind,deferred,detail),None
        if gap:
            mod,call_name,location=detail
            return None,(unit.key,mod,call_name,location,gap)
        if deferred and len(parts)==2 and parts[0] not in {"self","cls"} and parts[-1] not in {"get","set","emit"}:
            # Unbound callback receivers are never resolved by global name uniqueness.
            return None,(unit.key,"",name,line,"dynamic_receiver")
        return None,None


def _keywords(query):
    groups = [set(words.split()) for pattern,words in LEXICON if re.search(pattern,query,re.I)]
    return groups, {x.casefold() for x in targets(query)}, _bigrams(query)


def _score(unit, index, groups, exact, japanese):
    names = _words(unit.name)
    call_names = set().union(*(_words(call[0].split(".")[-1]) for call in unit.calls))
    match = sum(bool(names & group) for group in groups)
    call_match = sum(bool(call_names & group) for group in groups)
    explicit = unit.name.casefold() in exact or unit.name.rsplit(".",1)[-1].casefold() in exact
    jp = min(4,len(japanese&_bigrams(unit.hints)))
    return 35*explicit + 6*match + 2*call_match + jp, names


def retrieve(store, query, anchor=None, explicit=()):
    """First rank symbols; then expand selected callers into observed definitions.

    Every edge retains immutable observation IDs and a call-site line. No
    additional reads outside the observation database are performed.
    """
    search = Search(store,anchor,explicit)
    groups,wanted,japanese = _keywords(query)
    explicit_names={n.casefold() for n in explicit}
    selected=set()
    if anchor:
        selected.add(anchor["id"])
    selected.update(r["id"] for r in search.rows if r["filename"].casefold() in explicit_names)
    # Phase 1: candidate anchors from the catalogue, not "last imported file".
    # Prefer a related basename or explicitly named snapshots under the cap.
    def relevance(r):
        name=_words(_logical(r).rsplit(".",1)[-1])
        return (r["id"] in selected,sum(bool(name&group) for group in groups))
    seed_candidates=sorted(search.rows,key=lambda r:(*relevance(r),r["filename"].casefold(),r["id"]),reverse=True)
    explicit_gaps=[]
    for wanted_name in sorted(explicit_names):
        variants=[r for r in search.rows if r["filename"].casefold()==wanted_name]
        if len({r.get("sha256") or r["id"] for r in variants})>1:
            explicit_gaps.append((wanted_name,"ambiguous_snapshot"))
        elif not variants:
            # Record lookup covers non-Python observations too. Don't report a
            # saved document as absent merely because it is outside this index.
            present=store.db.execute("""
                SELECT 1 FROM observed_documents WHERE
                lower(json_extract(body,'$.filename')) = ? LIMIT 1
            """,(wanted_name,)).fetchone()
            explicit_gaps.append((wanted_name, "observed_structure_unavailable" if present else
                                  "catalogue_budget" if search.truncated else "not_observed"))
    blocked={name for name,code in explicit_gaps if code=="ambiguous_snapshot"}
    seed_candidates=[row for row in seed_candidates if row["filename"].casefold() not in blocked]
    def indexes(start):
        for row in start:
            search.load(row)
    indexes(seed_candidates[:min(18,MAX_FILES//2)])
    restrict=anchor["id"] if anchor and len(set(explicit))==1 and not re.search(
        r"横断|すべての資料|全ファイル|across",query,re.I) else None
    def rank():
        scored=[]
        for idx in search.index.values():
            if restrict and idx.doc["id"]!=restrict:
                continue
            for unit in idx.units.values():
                score,names = _score(unit,idx,groups,wanted,japanese)
                if score:
                    scored.append((score + (3 if idx.doc["id"] in selected else 0), unit.key, unit, names))
        return sorted(scored,key=lambda u:(-u[0], search.index[u[1][0]].name,u[2].line))
    ranked=rank()
    # Retry from the not-yet-indexed catalogue if no strong anchors.
    if not ranked or ranked[0][0]<6:
        indexes(seed_candidates[16:MAX_FILES])
        ranked=rank()
    seeds,seen_docs=set(),set()
    # Domain/operation diversity rather than one file's first N chunks.
    for group in groups:
        best=next((u for u in ranked if u[3]&group),None)
        if best:
            seeds.add(best[1])
    # An input handler can be named after the operation (e.g. chat)
    # while containing an ingress call (e.g. send). Seed that intersection.
    if len(groups)>=2:
        start=next((u for u in ranked if any(_words(c[0].split(".")[-1]) &
                      {"send","submit","enqueue","dispatch","oninput"} for c in u[2].calls)),None)
        if start:
            seeds.add(start[1])
        sink=next((u for u in ranked if any(_words(c[0].split(".")[-1]) & {"sethtml","display","present"}
                                             for c in u[2].calls)),None)
        if sink:
            seeds.add(sink[1])
    for score,key,unit,_ in ranked:
        if len(seeds)>=8:
            break
        if key[0] not in seen_docs or len(seeds)<4:
            seeds.add(key)
            seen_docs.add(key[0])
    if not seeds and restrict and restrict in search.index:
        # An explicit file can contain unfamiliar identifiers. In a small
        # pinned snapshot, try only functions with actual outgoing calls;
        # never use this fallback to pick an arbitrary unnamed observation.
        pinned=search.index[restrict]
        plausible=[u for u in pinned.units.values() if u.calls and not u.name.endswith(".__init__")]
        if 0<len(plausible)<=5:
            ranked=[(1,u.key,u,_words(u.name)) for u in plausible]
            seeds={u.key for u in plausible}
    if not seeds:
        return {"edges":[],"gaps":[],"seeds":[],"rounds":0,"status":"no_relevant_symbols",
                "searched":len(search.index),"omitted":search.truncated or len(search.status)<len(search.rows),
                "observed_gaps": explicit_gaps+[(r["filename"],search.status[r["id"]]) for r in seed_candidates
                                  if search.status.get(r["id"]) and (r["id"] in selected or relevance(r)[1])]}
    # Phase 2: best-first expansion. Prioritize calls with competing plausible
    # targets, then reevaluate by actual definition relevance, not by file order.
    scores={key:score for score,key,_,_ in ranked}
    frontier={key:0 for key in seeds}
    expanded=set()
    candidates,gaps=[],[]
    rounds=0
    for round_no in range(3):
        if not frontier:
            break
        rounds += 1
        phase=sorted(frontier,key=lambda k:(k not in seeds,-scores.get(k,0),search.index[k[0]].name,
                                             search.index[k[0]].units[k[1]].line))[:14]
        frontier={}
        for key in phase:
            if key in expanded:
                continue
            expanded.add(key)
            idx=search.index[key[0]]
            unit=idx.units[key[1]]
            def weight(call):
                return sum(bool(_words(call[0].split(".")[-1]) & g) for g in groups)
            calls = sorted(unit.calls,key=lambda c:(-weight(c), c[1],c[0]))[:64]
            for call in calls:
                edge,gap=search.edge(idx,unit,call)
                if edge:
                    target=edge[1]
                    dest=search.index[target[0]]
                    s=scores.get(target)
                    if s is None:
                        s=_score(dest.units[target[1]],dest,groups,wanted,japanese)[0]
                        scores[target]=s
                    priority=scores.get(key,0)*.55 + s*.65 + 4*weight(call) + (4 if key[0]!=target[0] else 0) - round_no
                    candidates.append((priority,round_no,edge))
                    if target not in expanded:
                        frontier[target]=round_no+1
                elif gap:
                    gaps.append((scores.get(key,0)+6*weight(call)-round_no, gap))
        # Supplement weak/one-sided retrieval by indexing other stored files.
        if round_no==0 and not any(e[2][0][0]!=e[2][1][0] for e in candidates):
            indexes(seed_candidates[16:MAX_FILES])
            for score,key,_,_ in rank()[:10]:
                if key not in expanded:
                    scores[key]=score
                    frontier[key]=round_no+1
    chosen={}
    for quality,_,edge in sorted(candidates,key=lambda e:(-e[0],e[2][0],e[2][3])):
        a,b,name,line,*_=edge
        chosen.setdefault((a,b),(quality,edge))
    useful_roots=sorted(seeds, key=lambda k:(-scores.get(k,0),search.index[k[0]].name,k[1]))
    # Candidate two/three-edge paths are rescored by joint query coverage.
    adjacency=defaultdict(list)
    for _,edge in chosen.values():
        adjacency[edge[0]].append(edge)
    paths=[]
    def consider(chain, visited):
        if chain:
            coverage=set()
            for e in chain:
                names=_words(e[0][1]) | _words(e[1][1]) | _words(e[2].split(".")[-1])
                coverage.update(i for i,g in enumerate(groups) if names&g)
            weight=3*len(coverage)+sum(chosen[(e[0],e[1])][0] for e in chain)/len(chain)
            weight+=sum(3 for e in chain if e[0][0]!=e[1][0])+len(chain)
            paths.append((weight,tuple(chain)))
        if len(chain)<3:
            node=visited[-1]
            for e in adjacency[node][:5]:
                if e[1] not in visited:
                    consider([*chain,e],[*visited,e[1]])
    for root in useful_roots:
        consider([], [root])
    picked, picked_keys, selected_paths=[],set(),[]
    def add(e):
        key=e[0],e[1]
        if key not in picked_keys and len(picked)<MAX_EDGES:
            picked_keys.add(key)
            picked.append(e)
    # Cover both entry and display when the query asks for boundary-to-boundary.
    io_scope = bool(re.search(r"入力|送信|質問|受信|聞い|尋ね|返事|submit|chat",query,re.I) and
                    re.search(r"画面|表示|描画|届|出力|目に|順番|順序|display|render|show|order",query,re.I))
    functions=[entry[2] for entry in ranked[:60]]
    ingress=[u for u in functions if any(_words(c[0].split(".")[-1]) & {"send","submit","enqueue","dispatch"}
                                         for c in u.calls)]
    terminal=[u for u in functions if any(_words(c[0].split(".")[-1]) & {"sethtml","render","display","present"}
                                          for c in u.calls)]
    boundaries=[]
    bindings=[]
    if io_scope:
        head=re.split(r"[。！？!?]",query,maxsplit=1)[0]
        head_groups,_,_=_keywords(head)
        def ingress_rank(u):
            names = _words(u.name)
            deferred_names=set().union(*(_words(c[0].split(".")[-1]) for c in u.calls if c[2]))
            return -(3*sum(bool(names&g) for g in head_groups)+
                     2*sum(bool(deferred_names&g) for g in head_groups))
        ingress.sort(key=ingress_rank)
        terminal.sort(key=lambda u:not any(_words(c[0].split(".")[-1]) & {"sethtml","display","present"}
                                             for c in u.calls))
        for units, label in ((ingress,"入力側"),(terminal,"表示側")):
            unit=next(iter(units),None)
            if unit:
                chosen_call=next((c for c in unit.calls if _words(c[0].split(".")[-1]) &
                    ({"send","submit","enqueue","dispatch"} if label=="入力側" else {"sethtml","render","display","present"})),None)
                chain=next((p for _,p in sorted(paths,key=lambda p:-p[0]) if p[0][0]==unit.key
                            and (label=="表示側" or p[0][3]==chosen_call[1])),())
                if label=="入力側" and chosen_call:
                    direct, gap = search.edge(search.index[unit.key[0]],unit,chosen_call)
                    if direct:
                        add(direct)
                        intermediate=search.index[direct[1][0]]
                        bridge=intermediate.units[direct[1][1]]
                        for call in bridge.calls:
                            linked,_ = search.edge(intermediate,bridge,call)
                            if linked:
                                add(linked)
                                break
                    elif gap:
                        gaps.append((scores.get(unit.key,0),gap))
                for e in chain[:2]:
                    add(e)
                if label=="表示側":
                    display_idx=search.index[unit.key[0]]
                    for call in unit.calls:
                        if call[1] > (chosen_call[1] if chosen_call else unit.end):
                            continue
                        linked,_=search.edge(display_idx,unit,call)
                        if linked and linked[0][0]!=linked[1][0]:
                            add(linked)
                            break
                    for edge in [e for e in adjacency[unit.key] if e[0][0]!=e[1][0]][:2]:
                        add(edge)
                if chosen_call:
                    boundaries.append((label,unit.key,*chosen_call))
                if label=="入力側" and chosen_call:
                    for call in unit.calls:
                        if call[1]==chosen_call[1] and call[2]:
                            boundaries.append(("渡されるコールバック内",unit.key,*call))
        for index in search.index.values():
            for source,signal,slot,line in index.connects:
                parts=signal.split(".")
                owner=source[1].split(".")[0]
                if len(parts)!=3 or parts[-1] not in {"result","response","reply","completed","finished"}:
                    continue
                typ=index.fields.get((owner,parts[1]),set())
                if len(typ)!=1 or (ctor:=next(iter(typ))) not in index.classes:
                    continue
                for name,u in index.units.items():
                    if not name.startswith(ctor+"."):
                        continue
                    for call,origin,_ in u.calls:
                        if call == "self."+parts[-1]+".emit":
                            candidate=(source,signal,slot,line,u.key,origin)
                            if candidate not in bindings:
                                bindings.append(candidate)
    bindings=bindings[:3]
    missing_boundaries=[]
    if io_scope:
        found={boundary[0] for boundary in boundaries}
        missing_boundaries=[name for name in ("入力側","表示側") if name not in found]
    # A cross-file call should not be displaced by a long run of local,
    # similarly-named helpers when the question asks across documents.
    for _,edge in [item for item in chosen.values() if item[1][0][0]!=item[1][1][0]][:3]:
        add(edge)
    used_roots=set()
    for _,chain in sorted(paths,key=lambda p:-p[0]):
        root=chain[0][0]
        if root in used_roots or len(selected_paths)>=3:
            continue
        if len(chain)==1:
            continue
        if sum((e[0],e[1]) not in picked_keys for e in chain)>MAX_EDGES-len(picked):
            continue
        for e in chain:
            add(e)
        selected_paths.append(chain)
        used_roots.add(root)
    for _,e in chosen.values():
        add(e)
    seen_units={k for e in picked for k in e[:2]} | set(seeds)
    useful=[]
    for _,gap in sorted(gaps,key=lambda a:(-a[0],a[1])):
        key,mod,name,line,code=gap
        if key not in seen_units or any(old[1:3]==gap[1:3] for old in useful):
            continue
        if code=="dynamic_receiver" and not any(_words(name.split(".")[-1])&g for g in groups):
            continue
        useful.append(gap)
        if len(useful)==6:
            break
    return {"edges":picked, "gaps":useful,"seeds":[k for _,k,_,_ in ranked if k in seeds], "rounds":rounds,
            "status":"linked" if picked else "no_resolved_edges", "searched":len(search.index),
            "omitted":search.truncated or len(search.status)<len(search.rows) or any(s=="search_budget" for s in search.status.values()),
            "observed_gaps":explicit_gaps+[(r["filename"],search.status[r["id"]]) for r in seed_candidates
                             if search.status.get(r["id"]) and (r["id"] in selected or relevance(r)[1])],
            "index":search.index,"paths":selected_paths,"boundaries":boundaries,"bindings":bindings,"missing_boundaries":missing_boundaries}


def render(bundle):
    idx=bundle.get("index",{})
    if not bundle["edges"]:
        if not bundle["gaps"] and not bundle["observed_gaps"]:
            return None,[]
    out=["保存済みの観測を横断し、関数の呼び出し位置と定義を照合しました。静的な構造であり、実行した順序・結果ではありません。"]
    evidence=[]
    def label(key,line=None):
        d=idx[key[0]].doc
        s=idx[key[0]].units[key[1]]
        # Installed path disambiguates package __init__ snapshots.
        name=d.get("installed_relative") or d["filename"]
        return reference({"filename":name},line or s.line)
    if not bundle["edges"]:
        out.append("関連する静的呼び出し先を確認できませんでした。")
    for scope,key,call,line,deferred in bundle.get("boundaries",[]):
        note = "（コールバックとして渡しており、実行時の受け渡しは未確認）" if deferred else ""
        out.append(f"{scope}：`{key[1]}` の `{call}` {label(key,line)}{note}。")
        doc=idx[key[0]].doc
        evidence.append({"id":doc["id"],"sha256":doc["sha256"],"line":line,"kind":"boundary"})
    for source,signal,slot,line,emitter,origin in bundle.get("bindings",[]):
        out.append(f"結果通知：`{emitter[1]}` の送出 {label(emitter,origin)}。"
                   f"`{signal}` を `{slot}` へ接続 {label(source,line)}（実行時配送は未確認）。")
        doc=idx[source[0]].doc
        for location in (line,origin):
            evidence.append({"id":doc["id"],"sha256":doc["sha256"],"line":location,"kind":"signal"})
    for chain in bundle.get("paths",[]):
        out.append("コード上でつながる一部の経路："+" → ".join(
            [f"`{chain[0][0][1]}`"]+[f"`{edge[1][1]}`" for edge in chain])+"。")
    for a,b,called,line,kind,deferred,import_line in bundle["edges"]:
        left,right=idx[a[0]].doc,idx[b[0]].doc
        evidence.extend(({"id":left["id"],"sha256":left["sha256"],"line":line,"kind":"call"},
                         {"id":right["id"],"sha256":right["sha256"],"line":idx[b[0]].units[b[1]].line,"kind":"definition"}))
        qualifiers=[]
        if kind=="observed_import_candidate":
            qualifiers.append("importに一致する観測上の候補")
        if deferred:
            qualifiers.append("コールバック内。実行条件は未確認")
        if import_line:
            qualifiers.append("import "+label(a,import_line))
        extra=f"（{'、'.join(qualifiers)}）" if qualifiers else ""
        out.append(f"- `{a[1]}` の `{called}` {label(a,line)} → `{b[1]}` {label(b)}{extra}")
    gaps=[]
    for key,mod,name,line,code in bundle["gaps"]:
        gaps.append(f"`{name}` {label(key,line)}："+
                    ("コールバック引数の実行先は、この静的な照合では未確定" if code=="dynamic_receiver"
                     else f"{mod}：{GAP[code]}"))
    for name,code in bundle["observed_gaps"][:4]:
        gaps.append(f"{name}：{GAP[code]}")
    for label_text in bundle.get("missing_boundaries",[]):
        gaps.append(f"{label_text}：対応する処理の定義を検索した範囲から特定できません。"
                    "観測済み資料にないかどうかまでは未確定です。")
    if gaps:
        out.append("不足している根拠：\n- "+"\n- ".join(dict.fromkeys(gaps)))
    if bundle["omitted"]:
        out.append("探索上限で未照合の観測もあります。未照合と未観測は区別しています。")
    evidence = list({(c["id"],c["line"],c["kind"]):c for c in evidence}.values())
    return "\n".join(out),evidence
