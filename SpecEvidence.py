"""Join the immutable spec with AST locations and observed entry points. No inference from names of reports."""
import ast, csv, json, re, hashlib, collections
from pathlib import Path
root=Path(__file__).resolve().parent
ev=root/'evidence'/'continuation'
spec=(root/'MASTER_SPEC.md').read_bytes()
assert hashlib.sha256(spec).hexdigest()=='cb45cef5ac2f3a3bdbd7fe0b80ef92263430a29dc74ae3d15ea61622a7b32bbc'
rules="""0 daily Daily.configure 既存設定と権限。開発手順はコード単体では判定不能
1 resources Resources.sample 実機の資源採取。全デバイス組合せ未確認
1.2 app EVA.__init__ Python3.12環境で初期化。全依存の実サービス未確認
2 memory Store.identity 再起動と切替を試験。長期の人格変化は未評価
2.2 memory Store.self_state DNA照合と根幹理念の不変性は別判定
2.3 memory Store._initialize 初期値と長期変化の対照が必要
3 app EVA.start 起動時の各監督タスク。全経路同時実証なし
4 cognition Workspace.process ワークスペースの更新。全イベント組合せ未確認
4.2 memory Store.emit 永続イベント投入
4.3 cognition/specialists refresh 専門機構更新
4.4 cognition Workspace.choose 候補選択
4.5 cognition/session _reason 通常研究の推論
5 memory Knowledge.activate 関心への長期寄与未実証
5.1 memory Knowledge.concept 概念形成
5.3 cognition Workspace._interest 関心更新
5.4 cognition Workspace.finish 活動成果の更新
5.5 cognition Workspace.duplicate 重複抑制
6 cognition Workspace.choose 選択方策
6.1 cognition Workspace._goal 目的形成
6.2 cognition Thompson.choose 候補比較
6.3 app EVA._perform_activity 各活動の実行可否は個別確認が必要
7 memory Store.episode 原記録の保存
7.2 memory Knowledge.claim 出典と意味知識
7.3 evolution Evolution.inherited 継承した手続きの取出し
7.4 memory Store.self_state 自己記録と検証
7.5 cognition/inquiry_threads InquiryThreads.recover 未完の質問の再開。展望記憶全般は保留
7.6 cognition/experience_context select 参照可能な経験を選択。長期実効性は未検証
8 intelligence/router Router.ranked テキストモデルの選択。実モデル未確認
8.2 intelligence/backends InferenceBackend.generate 互換API実装
8.3 intelligence/router Router.generate 共通の生成要求
8.4 intelligence/backends InferenceRequest 要求データ型。クラスの存在と送信は別判定
8.5 intelligence/registry Registry.configure 接続の登録
8.6 intelligence/registry Registry.refresh 設定済みローカルモデルの検出
8.7 intelligence/router Router.ranked A/B排他性・C分担・D順位を模擬検証
8.8 intelligence/benchmark benchmark 評価値の利用を試験。実測の自律更新は未確認
8.9 intelligence/router Router._generation_window 生成予算。VRAM不足時の実機回復は未確認
8.10 intelligence/backends structured JSON検査
9 research/public_lane step 許可済み公開取得。未知の研究の無介入完遂は未確認
10 learning synthesize 訓練例からDSLを合成
10.1 memory Knowledge.claim 意味知識の登録
10.2 cognition/daily_training_nomination TrainingInbox.poll 訓練署名照合と候補生成。採用は別の署名が必要
10.3 learning select_strategy 合成失敗履歴による探索量対照。実運用の因果は未実証
11 evolution Evolution.improve 候補改善処理
11.1 learning/daily_verdict_transfer consume 署名判定の消費。保護境界全体の証明ではない
11.2 evolution Evolution.inherited 既存能力範囲の読出し
11.3 dsl validate 型付きDSL検証
11.4 learning synthesize 候補列挙
11.5 laboratory evaluate_worker 試験用隔離実行。運用上のOS役割は別途必要
11.6 learning/daily_protected_adoption apply 署名済み判定の適用。Linuxの合成採点は別ログ
12 learning record_method 方法記録。方法の再帰的獲得は未証明
13 evolution stagnation 停滞検出
13.2 learning features 探索順変更。長期の新奇性未測定
13.3 evolution Evolution._archive アーカイブ更新
13.4 learning select_strategy 停滞時の方式変更
14 memory Store.move_genome 世代ポインタ移動。合成の能力再実行は別試験
15 emotion update 感情の更新
16 cognition/daily_social exchange 自発対話。実音声未実施
17 perception Perception.allowed 観測権限
17.1 perception/file_access read 読取時のポリシー確認。全別名対照は未確定
17.2 authenticated_read setup 認証サービス実接続なし
17.3 perception/file_access recheck 権限再照合。全送信経路の独立性は未確認
18 resources Resources.budget 各資源モードの実負荷検証が必要
19 distributed Hub.connect 複数実端末での同期未実施
20 app EVA._start_repair 起動時の修復処理。全障害からの復旧は未確認
21 gui run_gui GUI実操作とオフスクリーン試験は区別
21.1 intelligence/registry Registry.configure モデル管理API。GUI全操作は未確認
21.2 app EVA.start 常駐サービス
22 daily Daily.configure 既存個体には未適用
23 app EVA.tick 試験条件ごとに追加証拠が必要
24 app EVA.start 全体未達。実機、権限別独立運用、長期比較を要する"""
rules={x[0]:x[1:] for x in (line.split(' ',3) for line in rules.splitlines())}
testkeys="2 4.2 5.3 5.5 5.4 5.2 7.2 10.2 11.5 7.3 10.3 13 11.6 11.1 14 14 11.1 15 15 16 17 8.2 8.6 8.7 8.10 8.7 2 8 18 19 19 8.6 21 4.5 9".split()
tests=list(csv.reader((root/'ACCEPTANCE-35.csv').open(encoding='utf-8-sig')))[1:]
calls=collections.defaultdict(list)
for line in (ev/'trace3.jsonl').read_text(encoding='utf8').splitlines():
    r=json.loads(line)
    for name,items in r["calls"].items():
        for n,fn in items:
            calls[name,fn].append(r["test"])
def resolve(module,fn):
    f=root/'work/EVA/eva'/module
    f=f/'__init__.py' if f.is_dir() else f.with_suffix('.py')
    name=f.relative_to(root).as_posix()
    tree=ast.parse(f.read_text(encoding='utf-8-sig'))
    items=tree.body
    for key in fn.split('.'):
        match=next((x for x in items if getattr(x,'name',None)==key),None)
        if not match:return name+' 未定位 '+fn,[],None
        items=match.body
    return f'{name}#{match.lineno} {fn}',calls[name,fn],match.lineno
from functools import lru_cache
resolve=lru_cache(None)(resolve)
result=[['行','条項','原文','関連する実装位置','関数到達実測','実測した試験（最大3件）','23章既存参照','評価範囲と残る条件','条項全体','実モデル']]
chap=section='0'
for i,line in enumerate(spec.decode('utf8').splitlines(),1):
    if line.startswith('#'):
        if m:=re.match(r'## (\d+)\.',line):chap=m[1]
        section=m[1] if (m:=re.match(r'### (\d+\.\d+) ',line)) else chap
        continue
    if not line.strip() or line.startswith('| ---'):continue
    key=section
    test=''
    if chap=='23' and (m:=re.match(r'(\d+)\. ',line)):
        n=int(m[1])-1
        key=testkeys[n]
        test=tests[n][2]
    module,fn,limit=rules.get(key,rules[key.split('.')[0]])
    if 'Embedding' in line:module,fn,limit='intelligence/router','Router.embed','異空間の混合防止とモデル利用可否は別判定'
    if '会話履歴' in line:module,fn,limit='cognition/dialogue_recall','recall','検索対象と引用範囲の実モデル対照未実施'
    location,touched,position=resolve(module,fn)
    ordinary=[t for t in touched if t.startswith(('tests/test_daily','tests/test_controlled_chain','qa/test_transfer_path'))]
    outcome='Daily関連試験内で到達' if ordinary else '個別試験で到達' if touched else '未観測'
    result.append([i,section,line,location,outcome,' | '.join((ordinary or touched)[:3]),test,limit,'部分確認・判定保留' if touched else '実装候補のみ・未実証' if position else '未確認','未実施'])
with (root/'SPEC-EVIDENCE.csv').open('w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows(result)
print(len(result)-1,collections.Counter(r[4] for r in result[1:]),{r[3] for r in result if '未定位' in r[3]})
