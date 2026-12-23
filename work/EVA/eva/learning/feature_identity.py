"""A detached feature enumerator; does not normalize stored/user programs."""
from ..dsl import SIGNATURES
from ..kernel import digest
from . import _native_features as native_features

_CALL={'op','type','skill','args'}
_REVERSE={'op','type','args'}
_INPUT={'op':'input','type':'nums'}


def _argument(value, op, kind, keys):
    if (type(value) is dict and value.keys()==keys and value['op']==op
            and value['type']==kind and type(value['args']) is list and len(value['args'])==1):
        return value['args'][0]
    return None


def counterpart(feature, skills):
    """Only call(existing,reverse(reverse(input:nums))) has a counterpart."""
    if (SIGNATURES.get('reverse')!=(('nums',),'nums') or type(feature) is not dict
            or feature.keys()!=_CALL or type(feature['skill']) is not str):
        return None
    ability=skills.get(feature['skill'],{})
    if (type(ability) is not dict or ability.get('input_type')!='nums'
            or feature['type']!=ability.get('output_type')):
        return None
    outer=_argument(feature,'call',feature['type'],_CALL)
    inner=_argument(outer,'reverse','nums',_REVERSE)
    original=_argument(inner,'reverse','nums',_REVERSE)
    if original==_INPUT:
        return {**feature,'args':[_INPUT]}
    return None


def duplicate_filtered(stream, output, skills, recipes=(), *, expected_direct=()):
    """Suppress a composed twin of a direct skill call already presented.

    Candidate families are interleaved, so direct calls no longer form a
    stream prefix: track every expected direct call as it appears, in
    whatever round, and suppress its reverse(reverse(...)) twin only
    once the direct form has actually been presented.  No rewritten AST
    is emitted and a supplied recipe is never suppressed.
    """
    previous_direct=set()
    expected={digest(feature) for feature in expected_direct}
    explicit={digest(recipe) for recipe in recipes[:8]}
    for feature in stream:
        key=digest(feature)
        eligible=feature['type']==output or output=='bool' and feature['type']=='num'
        if eligible and key in expected:
            previous_direct.add(key)
        elif eligible and key not in explicit:
            if (twin:=counterpart(feature,skills)) is not None and digest(twin) in previous_direct:
                continue
        yield feature


def features(task,skills,strategy,recipes=()):
    stream=native_features(task,skills,strategy,recipes)
    if task.input_type!='nums' or strategy=='novelty':
        yield from stream
    else:
        direct=({'op':'call','type':known['output_type'],'skill':key,'args':[_INPUT]}
                for key,known in skills.items() if known['input_type']=='nums'
                and (known['output_type']==task.output_type or task.output_type=='num'))
        yield from duplicate_filtered(stream,task.output_type,skills,recipes,expected_direct=direct)
