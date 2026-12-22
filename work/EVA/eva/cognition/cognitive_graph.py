"""A bounded grammar of typed, pure specialist dataflow graphs.

A graph compiles to the existing DSL, not a callback, instruction, permission
or function selected by the model. A result is a bool advisory prediction.
"""
from dataclasses import dataclass
from itertools import combinations, product

from ..dsl import execute, node, validate
from ..kernel import canonical, digest

VERSION=1
PORTS=("Criticism", "Reflection", "Metacognition")
THRESHOLDS=(.25,.5,.75)
MAX_NODES=12
MAX_TRAIN=16
MAX_CANDIDATES=180
THRESHOLD_WIRE=frozenset(THRESHOLDS)
TYPES={"lt":(("num","num"),"bool"),"and":(("bool","bool"),"bool"),
       "or":(("bool","bool"),"bool"),"not":(("bool",),"bool")}


def _port(number):
    src=node("input","nums")
    first=node("first","num",src)
    last=node("last","num",src)
    return (first,node("sub","num",node("sub","num",node("sum","num",src),first),last),last)[number]


def projection(values):
    if (type(values) not in (tuple,list) or len(values)!=len(PORTS)
            or any(type(x) not in (int,float) or x not in (0,.125,.25,.375,.5,.625,.75,.875,1) for x in values)):
        raise ValueError("bad_specialist_projection")
    return [float(x) for x in values]


def _decode(graph):
    if (type(graph) is not dict or set(graph)!={"version","nodes","out"}
            or type(graph["version"]) is not int or graph["version"]!=VERSION
            or type(graph["nodes"]) is not list or not 1<=len(graph["nodes"])<=MAX_NODES
            or type(graph["out"]) is not int or graph["out"]!=len(graph["nodes"])-1):
        raise ValueError("bad_cognitive_graph_envelope")
    types=[]
    expressions=[]
    declared=[]
    used=[]
    for index,event in enumerate(graph["nodes"]):
        if type(event) is not list or not event or type(event[0]) is not str:
            raise ValueError("bad_cognitive_graph_node")
        op=event[0]
        args=event[1:]
        if op=="port":
            if len(args)!=1 or type(args[0]) is not str or args[0] not in PORTS:
                raise ValueError("unapproved_specialist_output")
            value=_port(PORTS.index(args[0]))
            used.append({args[0]})
        elif op=="bound":
            if len(args)!=1 or type(args[0]) not in (float,int) or args[0] not in THRESHOLD_WIRE:
                raise ValueError("unapproved_cognitive_constant")
            value=node("const","num",value=float(args[0]))
            used.append(set())
        else:
            if op not in TYPES:
                raise ValueError("unapproved_cognitive_operator")
            signature,kind=TYPES[op]
            if (len(args)!=len(signature) or any(type(arg) is not int or not 0<=arg<index for arg in args)
                    or tuple(types[n] for n in args)!=signature):
                raise ValueError("bad_cognitive_graph_edge")
            value=node(op,kind,*(expressions[n] for n in args))
            used.append(set().union(*(used[n] for n in args)))
        types.append(value["type"])
        declared.append(tuple(args) if op in TYPES else ())
        expressions.append(value)
    needed={graph["out"]}
    for idx in reversed(range(len(declared))):
        if idx in needed:
            needed.update(declared[idx])
    if len(needed)!=len(declared) or types[-1]!="bool":
        raise ValueError("unconnected_or_wrong_output_type")
    return expressions[-1], frozenset(used[-1])


def compile(graph):
    ast,_=_decode(graph)
    program={"input_type":"nums","output_type":"bool","ast":ast}
    validate(program,{})
    return program


def _graph(nodes):
    return {"version":VERSION,"nodes":nodes,"out":len(nodes)-1}


def _atom(role,threshold, low):
    terms=[["port",role],["bound",threshold],["lt",0,1]]
    return _graph([*terms,["not",2]] if not low else terms)


def _join(left,right,op):
    offset=len(left["nodes"])
    second=[[n[0],*(i+offset for i in n[1:])] if n[0] in TYPES else n for n in right["nodes"]]
    return _graph([*left["nodes"],*second,[op,left["out"],offset+right["out"]]])


def _candidates():
    # Generated products of projected roles, not complete pre-wired routes.
    # 18 atomic candidates + 96 independent composites + 6 role comparisons.
    options={port:[_atom(port,t,low) for t,low in product(THRESHOLDS,(False,True))] for port in PORTS}
    for atoms in options.values():
        yield from atoms
    for p,q in combinations(PORTS,2):
        # Restrict composition to evidenced half-/quarter-scale checks. Each
        # direction and operator can be recombined independently on each pair.
        for a,b,kind in product(options[p][2:6],options[q][2:6],("and","or")):
            yield _join(a,b,kind)
        yield _graph([["port",p],["port",q],["lt",0,1]])
        yield _graph([["port",q],["port",p],["lt",0,1]])


@dataclass(frozen=True)
class Example:
    projection: tuple
    found: bool


@dataclass(frozen=True)
class Proposal:
    candidate: dict
    baseline: dict
    training_ids: tuple
    trained: int
    baseline_training_exact: int
    candidate_training_exact: int
    searched: int


def _training_cases(cases):
    if not 4<=len(cases)<=MAX_TRAIN or any(type(c.found) is not bool for c in cases):
        raise ValueError("insufficient_graph_training")
    ids=tuple(digest(projection(c.projection)) for c in cases)
    if len(set(ids))!=len(ids) or any(sum(c.found is flag for c in cases)<2 for flag in (True,False)):
        raise ValueError("unbalanced_or_repeated_graph_training")
    return ids


def propose(training):
    """Read training only, freeze the strongest single-role control plus a composition."""
    ids=_training_cases(training)
    best={}
    searched=0
    for graph in _candidates():
        searched+=1
        if searched>MAX_CANDIDATES:
            raise ValueError("cognitive_grammar_candidate_limit")
        program=compile(graph)
        roles=_decode(graph)[1]
        outputs=[execute(program,projection(case.projection),{},checked=True) for case in training]
        correct=sum(got is case.found for (got,_),case in zip(outputs,training))
        key=(-correct,sum(cost for _,cost in outputs), len(graph["nodes"]),canonical(graph))
        lane="atomic" if len(roles)==1 else "composed"
        if lane not in best or key<best[lane][0]:
            best[lane]=(key,graph)
    single,base=best["atomic"]
    composite,candidate=best["composed"]
    if -composite[0] <= -single[0]:
        return None
    return Proposal(candidate,base,ids,len(ids),-single[0],-composite[0],searched)
