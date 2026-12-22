"""Offline inventory, evidence index, and immutable file comparison. Run on unpacked code."""
import ast,csv,hashlib,json,re
from pathlib import Path
root=Path(__file__).resolve().parent
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def table(name,rows):
    with (root/name).open('w',encoding='utf-8-sig',newline='') as f:
        csv.writer(f).writerows(rows)
spec=root/'MASTER_SPEC.md'
assert sha(spec)=='cb45cef5ac2f3a3bdbd7fe0b80ef92263430a29dc74ae3d15ea61622a7b32bbc'
changes=[]
for line in (root/'R21-ORIGINAL.sha256').read_text().splitlines():
    h,name=line.split('  ',1)
    if sha(root/name)!=h: changes.append(name)
allowed={'cognition/source_walk.py','cognition/__init__.py','learning/daily_growth.py','evolution/__init__.py','cognition/daily_wire_exposure.py','cognition/experience_learning.py','learning/daily_profile_lease.py','perception/documents.py','perception/example_manifest.py','daily.py','cognition/daily_training_nomination.py','cognition/experience_context.py','cognition/independent_material.py','cognition/session.py','gui/__init__.py','intelligence/router.py'}
assert set(changes)==({'work/EVA/eva/'+n for n in allowed}|{'work/operator/daily_evaluation_supply.py','work/operator/daily_material_author.py'}),changes
inventory=[['path','sha256','functions','classes','pending lines']]
for base in ['qa','evaluator','work','tests','reference-tests']:
    for p in sorted((root/base).rglob('*.py')):
        text=p.read_text(encoding='utf-8-sig')
        tree=ast.parse(text)
        inventory.append([p.relative_to(root).as_posix(),sha(p),sum(isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) for n in ast.walk(tree)),sum(isinstance(n,ast.ClassDef) for n in ast.walk(tree)),','.join(str(i) for i,x in enumerate(text.splitlines(),1) if 'pending_independent_material' in x)])
table('SOURCE-INDEX.csv',inventory)
sources=['app','resources/__init__','memory/__init__','app','cognition/center','cognition/inquiry_threads','cognition/session','cognition/experience_context','intelligence/router','research/public_lane','learning/__init__','learning/daily_protected_adoption','cognition/daily_training_nomination','evolution/__init__','learning/daily_growth','emotion/__init__','cognition/daily_social','authenticated_read','resources/__init__','distributed/__init__','app','gui/__init__','__main__','app','app']
tests='multi_daily resource_recovery controlled_chain daily_launch_supply cognition cognition daily_desktop controlled_chain multi_daily public_research_connection experience_learning daily_growth_cold_inbox controlled_chain evolution controlled_chain emotion_consumer_legacy daily_spoken_dialogue daily_browser_web resource_recovery sync_restore_lineage resource_recovery daily_desktop_mascot daily_launch_supply controlled_chain autonomous_growth'.split()
coverage={int(m[1]):m[2] for m in re.finditer(r'^\| (\d+) \| (.+?) \|',(root/'SPEC-COVERAGE-JA.md').read_text(encoding='utf8'),re.M)}
accept=list(csv.reader((root/'ACCEPTANCE-35.csv').open(encoding='utf-8-sig')))[1:]
rows=[['章','行','節','原文','章の関連ソース（eva/）','関連試験候補','旧版資料の記述（今回の判定に使用せず）','今回の判定範囲','実LLM']]
section=''; chapter=0
for i,line in enumerate(spec.read_text(encoding='utf8').splitlines(),1):
    if line.startswith('#'):
        section=line
        m=re.match(r'## (\d+)\.',line)
        if m: chapter=int(m[1])
        continue
    if not line.strip() or line.startswith('| ---'):continue
    test='test_'+tests[chapter]+'.py'
    if chapter==23 and (m:=re.match(r'(\d+)\.',line)):
        test=accept[int(m[1])-1][2]
    file=sources[chapter]+'.py'
    assert (root/'work/EVA/eva'/file).exists(),file
    state='条項判定保留・章の関連箇所のみ'
    if chapter==8: state='部分実装・Dailyの模擬選択試験。個別の全条件は未照合'
    if chapter in (10,11,12,14):state='部分実装・制御実験のみ。個別の全条件は未照合'
    rows.append([chapter,i,section,line,file,test,coverage[chapter],state,'未実施'])
table('CLAUSES.csv',rows)
print('syntax',len(inventory)-1,'spec lines',len(rows)-1,'original changed',changes)
