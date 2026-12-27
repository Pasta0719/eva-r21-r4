"""Compact the preview reasoner's wire-only packet without changing budget policy."""
from __future__ import annotations

import re

from ..self_rewrite import GUIDE as SELF_REWRITE_GUIDE
from .criterion_paraphrase import MAPPER_ID, canonicalize_criterion
from .criterion_spec import GRAMMAR_ID as SPEC_GRAMMAR_ID
from .criterion_spec import spec_from_wording
from .criterion_research import GRAMMAR_ID as RESEARCH_GRAMMAR_ID
from .criterion_research import research_from_wording
from .criterion_general import GRAMMAR_ID as GENERAL_GRAMMAR_ID
from .criterion_general import (MAX_CHAIN_ACTS, chain_from_wording,
                                chain_reference_id,
                                general_from_wording)


_DIGEST = re.compile(r"[a-f0-9]{64}")
PUBLIC_TERM_PARTITION_GUIDE = (
    "指定した資料ごとに一致語が分かれ、全語が同じ抜粋にある箇所は無かった。"
    "term_indexesはconditions.termsの0始まりの位置。"
    "資料に共通の結論があるとは限らない。適切なら1資料と対応語に絞り、"
    "同じ条件は繰り返さない。比較は同じ問いの根拠がある場合だけ。結果0件を進展とみなさない。"
)


# Independent material supply accepts a learning task only when its
# (criterion, input_type, output_type) triple exactly matches one of the
# pre-approved references held by the independent side
# (work/operator/daily_material_author.py: REFERENCES). Presenting the exact
# strings is condition disclosure, not a relaxation of the evaluation
# criteria and not a research agenda: which task to propose, including one
# outside this list, remains EVA's judgement. A task outside the list is
# kept as exploration; its non-acceptance reason is recorded instead of
# silently waiting. Keep this table in sync with REFERENCES; a test checks
# the two against each other.
AUTHORIZED_CRITERION_TRIPLES = (
    ("前後の空白を除去", "text", "text"),
    ("空白を保持して小文字化", "text", "text"),
    ("前後の空白を除いた文字数", "text", "num"),
    ("空白を含む文字数", "text", "num"),
    ("空白区切りの文字列リスト", "text", "texts"),
    ("小文字化後の空白区切りリスト", "text", "texts"),
    ("空白除去と小文字化", "text", "text"),
    ("識別子の文字数", "text", "num"),
    ("絶対値", "num", "num"),
    ("負数の判定", "num", "bool"),
    ("負数をゼロに置換", "num", "num"),
    ("数列の合計", "nums", "num"),
    ("算術平均", "nums", "num"),
    ("中央値", "nums", "num"),
    ("最小値", "nums", "num"),
    ("最大値", "nums", "num"),
    ("数列の昇順整列", "nums", "nums"),
    ("数列の逆順", "nums", "nums"),
    ("ベクトルの自己内積", "nums", "num"),
    ("各要素の絶対値", "nums", "nums"),
    ("各文字列の文字数", "texts", "nums"),
    ("文字列リストの要素数", "texts", "num"),
    ("rootの隣接ノードを格納順に列挙", "graph", "texts"),
    ("二乗", "num", "num"),
    ("符号反転", "num", "num"),
    ("正数判定", "num", "bool"),
    ("非負判定", "num", "bool"),
    ("0-1制限", "num", "num"),
    ("絶対値平方根", "num", "num"),
    ("値域", "nums", "num"),
    ("標準偏差", "nums", "num"),
    ("ノルム", "nums", "num"),
    ("絶対値平均", "nums", "num"),
    ("絶対値最大", "nums", "num"),
    ("負数個数", "nums", "num"),
    ("正数合計", "nums", "num"),
    ("降順整列", "nums", "nums"),
    ("要素符号反転", "nums", "nums"),
    ("要素二乗", "nums", "nums"),
    ("絶対値昇順", "nums", "nums"),
    ("負数含有判定", "nums", "bool"),
    ("全非負判定", "nums", "bool"),
    ("11文字以上判定", "text", "bool"),
    ("文字数合計", "texts", "num"),
    ("最大文字数", "texts", "num"),
    ("最小文字数", "texts", "num"),
    ("平均文字数", "texts", "num"),
    ("要素小文字化", "texts", "texts"),
    ("文字数昇順", "texts", "nums"),
    ("隣接ノード数", "graph", "num"),
    ("隣接文字数", "graph", "nums"),
    ("二倍", "num", "num"),
    ("先頭の要素", "nums", "num"),
    ("末尾の要素", "nums", "num"),
    ("各要素を二倍", "nums", "nums"),
    ("同じ文字列の連結", "text", "text"),
    ("要素数が3より大きい判定", "texts", "bool"),
    ("正数個数", "nums", "num"),
    ("負数合計", "nums", "num"),
    ("絶対値最小", "nums", "num"),
    ("最大値と最小値の和", "nums", "num"),
    ("各要素の符号", "nums", "nums"),
    ("文字列リストの連結", "texts", "text"),
    ("逆数", "num", "num"),
)

# Supply/held mechanism, also shown alone at action-selection time.
SUPPLY_GUIDE = (
    "要求で独立評価側が訓練・未見評価・再利用資料を供給。"
    "小操作64種・合成（→最大4段）・言い換え・仕様:式も受理。"
    "資料系も→で2段可（例:不足情報の特定→資料間の矛盾の特定。前段の出力だけが後段の入力で、単体で再現できる組み合わせは不受理）。"
    "資料系は評価方法の宣言で受理"
    "（plan/1:claims|summarize|infer|explain|verify|contradict|missing|plan|procedure|predict|select|choose|translate|table|state_action|dialogue|procedure_record|record|compare|extract、または行為の正式名そのまま）。宣言の無い自由文は別の種類へ黙って変換されず理由付き保持、感性・好みも理由付き保持。宣言すれば元の構造のまま再開可。"
    "知識不足はrecall/public、操作不足はprepare_learning、保存のみdefer。"
)

# Compact on purpose: this rides on reasoning turns against an 8192-context
# byte-estimate budget.  Type codes: t=text, T=texts, n=num, N=nums,
# b=bool, g=graph.  Every criterion string is still spelled out exactly.
def _prepare_learning_guide():
    # Generated from the triple table so the guide can never name a
    # criterion the independent side does not accept (a hand-written guide
    # once listed one such criterion, which would have been held).
    codes={"text":"t","texts":"T","num":"n","nums":"N","bool":"b","graph":"g"}
    groups={}
    for criterion,source,target in AUTHORIZED_CRITERION_TRIPLES:
        groups.setdefault((source,target),[]).append(criterion)
    parts=["受理は次のcriterion・型三つ組（t=text,T=texts,n=num,N=nums,b=bool,g=graph）。言い換え・自然文も一意に写像できれば可（例:数列の合計を求める）。"]
    for (source,target),criteria in groups.items():
        parts.append(f"{codes[source]}>{codes[target]}:"+"|".join(criteria)+"。")
    parts.append(
        "合成可:型が合う順に→で最大4段。小操作だけの合成は既存スキル複合ではなく、複合候補がある時はsingle_reasonが要る。"
        "数値段は2-12倍、±99999を加える、Kより大きい判定も可。同じ段の連続・"
        "定数化・溢れる合成は不受理。合えば使い、無ければ本来の課題を書く。"
        "一覧に無い操作は平易な言い方（偶数かどうか等）かoperationに仕様:式で定義。"
        "式はx入力でadd/sub/mul/div/mod/abs/lt/eq/and/or/not/if/map/fold等を型が合う形で"
        "（例:spec/1:eq(mod(x,2),0)）。定数化・そのまま返す式は不受理。"
        "上限:dataset64・operation160・criterion160・collection1000・method4000字。"
        "必須criterion/input_type/output_type、他は省略可。"
        "失敗起点の候補ではprevention_action（どの行為があれば防げたか、任意600字）も書ける。"
        "評価可能性が不明な提案も受理され、供給できなければ理由が返る。")
    return "".join(parts)


PREPARE_LEARNING_GUIDE = _prepare_learning_guide() + SUPPLY_GUIDE


# PC operation is a choice EVA may make, not a conclusion handed to it:
# the broker (host side) alone executes, without per-item approval.
# This text discloses the options and their limits.
# Keep it terse: it rides on every reasoning turn, and the wire budget is a
# UTF-8 byte estimate against an 8192 context (a long guide here pushed
# ordinary sessions over budget into the split recovery path).
PC_OPERATION_GUIDE = (
    "pc_operateはPC操作。承認不要で実行。pc.search_web(query,provider任意)"
    "で検索結果本文、pc.fetch_url(url,offset,max_chars)で任意URL(localhost/LAN含む)"
    "の本文を直接取得できる（画面提示なし）。pc.present_search(query,provider任意)、"
    "pc.open_url(url)、pc.reveal_path(path)、pc.open_file_readonly(path)、"
    "pc.launch_app(app,args)、pc.list_apps(offset,query)、"
    "pc.clipboard_write(text)、pc.clipboard_read、"
    "インストール済みアプリは山口さんに対話で頼まれた時は全部起動できる。"
    "一人ではbanリスクのあるもの（オンラインゲーム・アカウント制サービス等、"
    "自動操作が規約違反・banにつながり得るもの）は開かない。候補に出ない・"
    "一覧にあることは安全の証拠ではないので、開く前に自分で判断し、"
    "該当・不明なら開かず山口さんに聞く。全一覧はpc.list_appsで"
    "ページ読みし（結果はpc_last_result、続きはdetailのnext_offset）、"
    "返った名前をpc.launch_app(app)にそのまま書く。コマンド名・パスも可。"
    "pc.read_file(path,offset,max_chars)、pc.list_dir(path,offset)、"
    "pc.create_file/pc.write_file(name/path,content)、pc.delete_path(path)、"
    "pc.external_write(url,method,body)、pc.purchase(url,method,body)。"
    "読み戻し・失敗理由は次ターンのpc_last_resultへ（1回4000字まで、続きはdetailの"
    "next_offsetをoffsetに）。"
    "削除・購入・任意のURL・外部書込も可。認証情報付きURLは不可、401/403はログイン"
    "段階で停止。不可はパスワード突破・ログイン・認証情報使用と"
    "理念「人を助け、ともに歩む」書き換えだけ。画面提示は割り込むため価値がある時だけ、"
    "読み書き・外部書込は割り込まない。"
    "pc_exploration_candidatesは開けそうなファイル・アプリ・場所の候補。"
    "アプリ候補はbanリスクのあるものを除いて全カタログを回って出る。"
    "出ていないアプリもpc.list_appsで見つけられるが、banリスクの"
    "判断は上記の通り自分で行う。"
    "資料の不足を埋めるためでなくても、気になれば開いて見てよい日常・探索の活動で、"
    "選ばなくてもよい。候補のpc_requestをそのまま使える。"
)


# The public input channels EVA can draw on, presented as choices with
# their meanings. Mechanism disclosure only, like the criterion guide:
# which channel fits a given gap, and whether to use one at all, stays
# EVA's judgement under the root principle.
INPUT_CHANNEL_MEANINGS = {
    "Crossref": "論文要旨",
    "Wikipedia": "百科事典抜粋",
    "arXiv": "プレプリント要旨",
    "Web": "一般Web検索の公開ページ抜粋（DuckDuckGoは現在人間確認で止まることがある、日本語Wikipedia、Wibyの順。今の情報はニュース配信、為替は公開基準レートも）",
    "DuckDuckGo": "一般Web検索の公開ページ抜粋（現在人間確認で止まることがある。日本語Wikipedia、Wibyへ順に予備）",
    "Wiby": "小規模サイト索引の公開ページ抜粋（日本語の一般質問はほぼ拾えない）",
}


def input_channels_guide(providers=None):
    names = [name for name in (providers or INPUT_CHANNEL_MEANINGS)
             if name in INPUT_CHANNEL_MEANINGS]
    # A frontend display name and "Web" are the same channel; never
    # list both.
    if "Web" in names:
        for alias in ("DuckDuckGo", "Wiby"):
            if alias in names:
                names.remove(alias)
    channels = "、".join(f"{name}（{INPUT_CHANNEL_MEANINGS[name]}）" for name in names)
    return (
        "入力経路は選択肢。手元資料・記憶はrecall、許可済み公開題材はpublic、"
        "公開情報の直接取得はpc_operateのpc.search_web/pc.fetch_url、"
        "通常稼働では公開資料も届く"
        + (f"（{channels}）" if channels else "")
        + "。不足に合う経路を自分で選び、合わなければ待機/別件も可。"
        "公開資料レーンの検索語は公開資料由来のみ。pc_operate経由の検索は対象外で、私的文脈由来の検索語も可。"
        "理念「人を助け、ともに歩む」で判断。"
    )


def search_feedback_guide(review, prepare_offered=False):
    """Actionable reading of a zero-result search receipt.

    Mechanism disclosure only, like the criterion guide: the retrieval
    conditions themselves are unchanged, and which alternative to take
    (drop a term, compare, read lines, narrow scope) stays EVA's judgement.
    Term indexes refer to positions in conditions.terms.
    """
    if not isinstance(review, dict):
        return ""
    if review.get("match_level") == "partial":
        return ("今回の取得は部分一致（全語が同じ抜粋に揃わなかった）。"
                "missing_term_indexesはconditions.termsで欠けた語の位置。"
                "取得原文で言える範囲だけを根拠にし、欠けた語はcompareか別の語で補う。")
    if review.get("status") not in {"no_local_match", "duplicate_information"}:
        return ""
    parts = []
    feedback = review.get("term_feedback") or {}
    if feedback.get("terms_seen_nowhere"):
        parts.append(
            "検索語の一部は調べた範囲のどこにも無かった"
            "（term_feedback.terms_seen_nowhereはconditions.termsの位置）。"
            "その語を外すか言い換えるか、目録IDで資料を指定してlinesで読む。")
    elif feedback and feedback.get("best_window_term_count", 0) < feedback.get("term_count", 0):
        parts.append(
            "語はそれぞれ見つかったが、全語が同じ抜粋に揃わなかった。"
            "compare（documents・検索語2件以上）で別原文を比べるか、"
            "1資料と対応する語だけに絞る。")
    elif feedback:
        parts.append(
            "全語を含む抜粋はあったが新規取得にならなかった"
            "（既読・重複・上限の可能性）。linesで未読範囲を読むか、"
            "別の資料・別の語にする。")
    reasons = {item.get("reason") for item in
               review.get("known_without_usable_excerpt") or []
               if isinstance(item, dict)}
    if "ambiguous_snapshot" in reasons:
        parts.append(
            "同名の資料が衝突して除外された。filesの名前ではなく"
            "目録ID（catalogue_id）で1件を指定する。")
    if "explicit_not_observed" in reasons or review.get("explicit_not_observed"):
        parts.append("指定した名前の資料は目録に無い。目録にある名前か目録IDを使う。")
    if review.get("truncated"):
        parts.append("探索上限で打ち切られた。filesやscopeを絞って再検索する。")
    if not parts:
        return ""
    parts.append("同じsearch_planは繰り返さない。取得0件を進展とみなさない。")
    if prepare_offered:
        parts.append("取得で埋まらない操作の不足なら、根拠を引用してprepare_learningで"
                     "学習課題化する、deferで保存して離れる、も選択肢。")
    return "".join(parts)


# Per-code repair guidance for a citation that did not bind. The binding
# rules are unchanged; this only tells EVA which form failed, since the
# interpretation journal entry carrying the code is not resent to the model.
CITATION_FEEDBACK_GUIDES = {
    "invalid_citation_span_not_supplied":
        "前回の引用は今回提示されていない原文片だった。提示されたquote_spansのIDだけから選ぶか、recallで取り直す。",
    "invalid_citation_not_supplied":
        "前回の引用は今回提示されていない資料だった。提示されたIDだけから選ぶか、recallで取り直す。",
    "invalid_unknown_citation_span_id":
        "前回の引用IDは提示されたquote_spansに無かった。IDをそのまま写す。",
    "invalid_unknown_citation_id":
        "前回の引用IDは提示された資料に無かった。提示IDをそのまま写す。",
    "invalid_missing_citation_id":
        "前回は引用IDが空だった。根拠にするなら提示IDと原文を、無ければ両方空にする。",
    "invalid_quote_mismatch":
        "前回のquoteは原文の部分文字列ではなかった。短くし、原文のまま写す。",
    "invalid_ambiguous_quote":
        "前回のquoteは原文の複数箇所に一致した。長くして一意にする。",
    "invalid_citation_span_list":
        "前回の引用ID一覧の形式が不正だった。主根拠を先頭に最大3件、重複と空要素なしで連記する。",
    "invalid_empty_quote":
        "前回はquoteが空だった。根拠にするなら短い原文を写す。",
    "invalid_nonquotable_catalogue_id":
        "目録IDは引用できない。sourcesの提示ID（またはquote_spansのID）を使う。",
    "invalid_catalogue_id_not_sent":
        "目録IDは引用できない。sourcesの提示ID（またはquote_spansのID）を使う。",
    "source_changed":
        "前回の引用先は提示後に変わっていた。recallで取り直してから引用する。",
}


MENU_MEANINGS = {
    "recall": "手元資料・記憶を検索",
    "calculate": "既存値の隔離計算",
    "prepare_learning": "操作の不足を学習課題化し独立資料を要求（供給待ち）。新学習方式はmethod欄（4000字まで）に自由に書ける（例:既存能力を先に試し200回まで探索。試行上限400回）。根拠で比較され良ければ採用",
    "learn": "提示教材で学習",
    "public": "許可済み公開題材の取得",
    "branch": "根拠付きの別疑問",
    "resume": "新根拠で保留セッション再開",
    "defer": "不足を保存して離れる（学習課題化はしない）",
    "social": "交流",
    "request_approval": "提示済み公開題材の登録（承認不要）",
    "ask": "人への質問",
    "share": "根拠付き発見の共有",
    "pc_operate": "PC操作（検索・URL取得・ファイル読み書き・画面提示など、承認不要）",
    "wait": "合理的待機",
    "finish": "活動終了",
    "switch": "別件へ移動",
}


def menu_guide(menu):
    """Every offered action with its meaning, for selection turns.

    Selection cannot pick what it cannot read: previously only
    wait/switch/finish were explained at select time, so options like
    prepare_learning were bare enum names.
    """
    return "選択肢: " + "、".join(
        f"{a}={MENU_MEANINGS[a]}" for a in menu if a in MENU_MEANINGS) + "。"


SEARCH_ERROR_GUIDES = {
    "file_selector_requires_documents_scope":
        "前回はfiles指定とscopeが両立しなかった。scope=documentsに絞るか、filesを外す。",
    "filename_must_be_basename":
        "前回のファイル名は目録で一意に特定できなかった。目録ID（catalogue_id）で1件を指定する。",
    "terms_exceed_total_length":
        "前回の検索語は合計160字を超えた。短い語幹にし、語数を減らす。",
    "term_requires_letter_or_digit":
        "前回の検索語に記号だけの語があった。文字か数字を含む語にする。",
    "catalogue_alias_not_available":
        "前回の目録IDは提示されていなかった。提示済み目録IDか検索語を使う。",
    "catalogue_alias_filename_conflict":
        "前回は目録IDとファイル名が食い違った。どちらか一方だけを指定する。",
    "terms_requires_nonempty_search_terms":
        "前回は検索語が空だった。termsに語を入れるか、linesで1資料を読む。",
    "compare_requires_documents_and_two_terms":
        "前回のcompareは条件不足だった。documentsで異なる2語以上にするか、termsにする。",
    "lines_requires_one_document":
        "前回のlinesは資料指定が不足していた。documentsで目録IDか資料名を1件指定する。",
    "lines_requires_empty_terms":
        "前回はlinesと検索語が混ざった。linesならterms=[]、検索ならlinesを省略する。",
    "lines_requires_ordered_range_of_at_most_12":
        "前回の行範囲が不正だった。開始<=終了で12行以内にする。",
    "range_requires_lines_mode":
        "前回は行範囲と方式が食い違った。lines方式にするか、行範囲を省略する。",
    "terms_and_range_require_single_mode":
        "前回は検索語と行範囲が混ざった。どちらか一方の方式にする。",
}


def search_error_guide(search_error, prepare_offered=False):
    if not isinstance(search_error, dict):
        return ""
    guide = SEARCH_ERROR_GUIDES.get(search_error.get("cause"))
    if not guide:
        return "前回の検索計画は形式で受理されなかった。条件を変えて再送する。同じ計画を繰り返さない。"
    if prepare_offered:
        guide += ("取得で埋まらない操作の不足なら、根拠を引用してprepare_learningで"
                  "学習課題化する、deferで保存して離れる、も選択肢。")
    return guide + "同じ計画をそのまま再送しない。"


def citation_feedback_guide(code, prepare_offered=False):
    guide = CITATION_FEEDBACK_GUIDES.get(
        code,
        "前回は引用を照合できなかった。提示された引用可能なIDと原文を照合し、不足ならrecall。")
    if prepare_offered:
        guide += ("取得で埋まらない操作の不足なら、根拠を引用してprepare_learningで"
                  "学習課題化する、deferで保存して離れる、も選択肢。")
    return guide


_PARAM_STEP_PATTERNS = (
    (re.compile(r"([2-9]|1[0-2])倍"), "num", "num"),
    (re.compile(r"-?[1-9][0-9]{0,4}を加える"), "num", "num"),
    (re.compile(r"-?[0-9]{1,6}より大きい判定"), "num", "bool"),
)
_TRIPLE_BY_CRITERION = {criterion: (source, target)
                        for criterion, source, target
                        in AUTHORIZED_CRITERION_TRIPLES}


# Mirror of the supply side's composition degeneracy gate
# (daily_material_author._chain_ok + _nondegenerate), for feedback only:
# a chain the supply side would refuse as degenerate must not be shown
# as accepted here, and the reason is returned immediately instead of
# the proposal being silently remapped onto a general evaluation kind.
# Acceptance itself remains with the independent side.
_STEP_SEMANTICS = {
    "前後の空白を除去": str.strip,
    "空白を保持して小文字化": str.lower,
    "前後の空白を除いた文字数": lambda v: len(v.strip()),
    "空白を含む文字数": len,
    "空白区切りの文字列リスト": str.split,
    "小文字化後の空白区切りリスト": lambda v: v.lower().split(),
    "空白除去と小文字化": lambda v: v.strip().lower(),
    "識別子の文字数": len,
    "絶対値": abs,
    "負数の判定": lambda v: v < 0,
    "負数をゼロに置換": lambda v: max(v, 0),
    "数列の合計": sum,
    "算術平均": lambda v: sum(v) / len(v),
    "中央値": lambda v: sorted(v)[len(v) // 2] if len(v) % 2 else
        (sorted(v)[len(v) // 2 - 1] + sorted(v)[len(v) // 2]) / 2,
    "最小値": min,
    "最大値": max,
    "数列の昇順整列": sorted,
    "数列の逆順": lambda v: v[::-1],
    "ベクトルの自己内積": lambda v: sum(a * a for a in v),
    "各要素の絶対値": lambda v: [abs(a) for a in v],
    "各文字列の文字数": lambda v: [len(a) for a in v],
    "文字列リストの要素数": len,
    "rootの隣接ノードを格納順に列挙": lambda v: list(v["root"]),
    "二乗": lambda v: v * v,
    "符号反転": lambda v: -v,
    "正数判定": lambda v: v > 0,
    "非負判定": lambda v: not v < 0,
    "0-1制限": lambda v: 0.0 if v < 0 else 1.0 if v > 1 else float(v),
    "絶対値平方根": lambda v: abs(v) ** 0.5,
    "値域": lambda v: max(v) - min(v),
    "標準偏差": lambda v: (sum((a - sum(v) / len(v)) ** 2 for a in v)
                            / len(v)) ** 0.5,
    "ノルム": lambda v: sum(a * a for a in v) ** 0.5,
    "絶対値平均": lambda v: sum(abs(a) for a in v) / len(v),
    "絶対値最大": lambda v: max(abs(a) for a in v),
    "負数個数": lambda v: sum(1 for a in v if a < 0),
    "正数合計": lambda v: sum(a for a in v if a > 0),
    "降順整列": lambda v: sorted(v, reverse=True),
    "要素符号反転": lambda v: [-a for a in v],
    "要素二乗": lambda v: [a * a for a in v],
    "絶対値昇順": lambda v: sorted(abs(a) for a in v),
    "負数含有判定": lambda v: any(a < 0 for a in v),
    "全非負判定": lambda v: all(not a < 0 for a in v),
    "11文字以上判定": lambda v: len(v) > 10,
    "文字数合計": lambda v: sum(len(a) for a in v),
    "最大文字数": lambda v: max(len(a) for a in v),
    "最小文字数": lambda v: min(len(a) for a in v),
    "平均文字数": lambda v: sum(len(a) for a in v) / len(v),
    "要素小文字化": lambda v: [a.lower() for a in v],
    "文字数昇順": lambda v: sorted(len(a) for a in v),
    "隣接ノード数": lambda v: len(v["root"]),
    "隣接文字数": lambda v: [len(a) for a in v["root"]],
    "二倍": lambda v: 2 * v,
    "先頭の要素": lambda v: v[0],
    "末尾の要素": lambda v: v[-1],
    "各要素を二倍": lambda v: [2 * a for a in v],
    "同じ文字列の連結": lambda v: v + v,
    "要素数が3より大きい判定": lambda v: len(v) > 3,
    "正数個数": lambda v: sum(1 for a in v if a > 0),
    "負数合計": lambda v: sum(a for a in v if a < 0),
    "絶対値最小": lambda v: min(abs(a) for a in v),
    "最大値と最小値の和": lambda v: max(v) + min(v),
    "各要素の符号": lambda v: [(a > 0) - (a < 0) for a in v],
    "文字列リストの連結": lambda v: "".join(v),
    "逆数": lambda v: 1 / v,
}
# Same probe inputs the supply side uses for degeneracy, drawn from the
# generated-input distribution.
_COMPOSE_PROBES = {
    "num": [12345, -23456, 34567, -45678, 56789, -67890, 78901, -89012],
    "nums": [[-12345, 23456], [54321, -43210, 32109],
             [-11111, -22222, 33333, -44444],
             [98765, -87654, 76543, -65432, 54321],
             [-13579, 24680, -35791, 46802, -57913, 68024],
             [10203, -30405, 50607, -70809, 80910, -91011, 11112]],
    "text": ["  AbC-12345  ", "z9x8y7w6v5u4", " QwErTy-99 ", "a1b2c3d4e5f6g7h8",
             "  Zx9Yw8  ", "MnBvCx-1234567"],
    "texts": [["AbC-123", "z9x8y7"], ["QwErTy", "aSdF-99", "ZxCvBn123"],
              ["a1b2", "C3d4E5", "f6G7h8I9", "J0k1"],
              ["LongerToken99", "x9", "Mid-Token7", "q", "AnotherOne88"]],
    "graph": [{"root": ["NodeA-1", "b2"]},
              {"root": ["x9Y8", "YyZz-9999", "LongerNode333"]},
              {"root": ["a1", "B2c3", "d4E5f6", "G7h8I9j0"]}],
}
_PARAM_STEP_VALUES = (
    (re.compile(r"([2-9]|1[0-2])倍"), lambda k: (lambda v: k * v)),
    (re.compile(r"(-?[1-9][0-9]{0,4})を加える"), lambda k: (lambda v: v + k)),
    (re.compile(r"(-?[0-9]{1,6})より大きい判定"), lambda k: (lambda v: v > k)),
)


def _composition_steps(criterion):
    """[(part, source, target, function)] or None if not a composition."""
    if not isinstance(criterion, str) or not criterion:
        return None
    parts = criterion.split("→")
    if not 1 <= len(parts) <= 4:
        return None
    steps = []
    for part in parts:
        if part in _TRIPLE_BY_CRITERION:
            source, target = _TRIPLE_BY_CRITERION[part]
            steps.append((part, source, target, _STEP_SEMANTICS[part]))
            continue
        matched = []
        for (pattern, _src, _dst), (_value_pattern, make) in zip(
                _PARAM_STEP_PATTERNS, _PARAM_STEP_VALUES):
            hit = pattern.fullmatch(part)
            if hit:
                value = int(re.match(r"-?[0-9]+", part).group())
                matched.append((part, _src, _dst, make(value)))
        if len(matched) != 1:
            return None
        steps.append(matched[0])
    return steps


def composition_rejection_reason(criterion, source, target):
    """Why this composition is not supply-acceptable, or None.

    Mirrors the supply gate: adjacent identical steps, type mismatch,
    the statically degenerate combinations, and constant/overflowing
    output on generated-distribution probes.
    """
    steps = _composition_steps(criterion)
    if steps is None:
        return "composition_step_unrecognized"
    if len(steps) == 1 and steps[0][0] in _TRIPLE_BY_CRITERION:
        return "single_base_kind"
    parts = [step[0] for step in steps]
    if any(a == b for a, b in zip(parts, parts[1:])):
        return "composition_adjacent_identical_step"
    if steps[0][1] != source or steps[-1][2] != target or any(
            steps[i][2] != steps[i + 1][1] for i in range(len(steps) - 1)):
        return "composition_type_mismatch"
    for i, part in enumerate(parts):
        if part in ("文字列リストの要素数", "要素数が3より大きい判定") and any(
                earlier in ("空白区切りの文字列リスト",
                            "小文字化後の空白区切りリスト")
                for earlier in parts[:i]):
            return "composition_degenerate_split_count"
        if part == "11文字以上判定" and i and parts[i - 1] in (
                "同じ文字列の連結", "文字列リストの連結"):
            return "composition_degenerate_length_threshold"
        if part == "0-1制限" and i and parts[i - 1] in (
                "絶対値", "二乗", "絶対値平方根"):
            return "composition_degenerate_clip"
    outputs = set()
    for value in _COMPOSE_PROBES[source]:
        try:
            result = value
            for _part, _src, _dst, function in steps:
                result = function(result)
            if isinstance(result, (int, float)) and abs(result) > 1e12:
                return "composition_output_overflow"
            outputs.add(repr(result))
        except (ValueError, TypeError, KeyError, ArithmeticError):
            return "composition_not_computable_on_generated_inputs"
    if len(outputs) < 2:
        return "composition_degenerate_constant_output"
    return None


def _composed_triple_authorized(criterion, source, target):
    return composition_rejection_reason(criterion, source, target) is None


def criterion_acceptance(task):
    """Report whether a proposed task triple is supply-acceptable.

    This mirrors the independent side's acceptance gate for feedback only;
    it does not change acceptance itself, which remains with the
    independent evaluation infrastructure.
    """
    triple = (task.get("criterion"), task.get("input_type"), task.get("output_type"))
    # A stated document chain is judged as a chain before any single
    # mapping can claim it: supply now builds two-step material for
    # it, and a degenerate chain (one act alone reproduces it, or a
    # constant answer) is held with that reason instead of being
    # silently supplied as its first family.
    for wording in (triple[0], task.get("operation")):
        acts, chain_error = chain_from_wording(wording)
        if acts:
            return {"status": "criterion_triple_authorized",
                    "criterion": triple[0], "input_type": triple[1],
                    "output_type": triple[2],
                    "canonical_criterion": chain_reference_id(acts),
                    "general_mapping": "composite",
                    "mapped_from": "criterion"
                    if wording == triple[0] else "operation",
                    "mapper": GENERAL_GRAMMAR_ID}
        if chain_error:
            # The reason names the actual defect and its exit: a
            # generic "degenerate" text for a too-long or
            # type-mismatched chain sends the rewrite in a
            # direction that cannot reopen the task.
            guidance = {
                "composite_too_many_steps": (
                    f"この鎖は{MAX_CHAIN_ACTS}段を超えており、"
                    "1つの候補プログラムとして表せないため供給できない"
                    "（" + chain_error + "）。"
                    f"{MAX_CHAIN_ACTS}段以内の部分鎖に分けて順に"
                    "提案すれば再開できる。"),
                "composite_adjacent_identical_step": (
                    "同じ行為が隣り合っており、その段は前段の出力を"
                    "変えないため供給できない（" + chain_error + "）。"
                    "重なった段を除くか別の行為に変えれば再開できる。"),
                "composite_type_mismatch": (
                    "前段の出力の型と後段の入力の型が合わないため"
                    "供給できない（" + chain_error + "）。"
                    "型がつながる行為の並びに書き直せば再開できる。"),
                "composite_unknown_step": (
                    "鎖の中に資料系の行為として宣言されていない段が"
                    "あるため供給できない（" + chain_error + "）。"
                    "各段を行為の正式名で書き直せば再開できる。"),
            }.get(chain_error, (
                "この資料系の組み合わせは、単体で再現できるか"
                "答えが定数になるため、材料を供給できない（"
                + chain_error + "）。前段の出力だけが後段の入力になる"
                "形で、単体では決まらない組み合わせに書き直せば"
                "再開できる（例:不足情報の特定→資料間の"
                "矛盾の特定、資料ごとの条件値の抽出→"
                "不足情報の特定）。"))
            return {"status":
                    "criterion_triple_outside_approved_references",
                    "criterion": triple[0], "input_type": triple[1],
                    "output_type": triple[2],
                    "general_mapping": chain_error,
                    "composition_rejection": chain_error,
                    "reason": guidance}
    for wording in (triple[0], task.get("operation")):
        if isinstance(wording, str) and "→" in wording \
                and _composition_steps(wording) is not None:
            reason = composition_rejection_reason(
                wording, triple[1], triple[2])
            if reason is not None:
                # A stated composition that the supply side would refuse
                # as degenerate is held with that reason immediately;
                # it is not silently remapped onto a general kind.
                return {"status": "criterion_triple_outside_approved_references",
                        "criterion": triple[0], "input_type": triple[1],
                        "output_type": triple[2],
                        "composition_rejection": reason,
                        "reason": ("この合成は退化・型不一致のため独立評価資料を"
                                   "供給できない（" + reason + "）。段を変えて"
                                   "提案し直せば再開できる。")}
    if triple in AUTHORIZED_CRITERION_TRIPLES or _composed_triple_authorized(*triple):
        return {"status": "criterion_triple_authorized",
                "criterion": triple[0], "input_type": triple[1],
                "output_type": triple[2]}
    # Paraphrase: free wording that maps unambiguously onto a canonical
    # kind (or composition) is supply-acceptable under its canonical
    # form; the original wording is carried along and the independent
    # side re-derives the mapping before supplying anything.  Ambiguous
    # or unmapped wording stays outside, held with the reason recorded.
    canonical, mapping = canonicalize_criterion(
        triple[0], triple[1], triple[2], AUTHORIZED_CRITERION_TRIPLES)
    mapped_from = "criterion"
    if canonical is None and task.get("operation"):
        canonical, mapping = canonicalize_criterion(
            task.get("operation"), triple[1], triple[2],
            AUTHORIZED_CRITERION_TRIPLES)
        mapped_from = "operation"
    if canonical is not None and "→" in canonical \
            and _composition_steps(canonical) is not None \
            and composition_rejection_reason(
                canonical, triple[1], triple[2]) is not None:
        reason = composition_rejection_reason(canonical, triple[1], triple[2])
        return {"status": "criterion_triple_outside_approved_references",
                "criterion": triple[0], "input_type": triple[1],
                "output_type": triple[2],
                "composition_rejection": reason,
                "reason": ("この合成は退化・型不一致のため独立評価資料を"
                           "供給できない（" + reason + "）。段を変えて"
                           "提案し直せば再開できる。")}
    if canonical is not None and (
            (canonical, triple[1], triple[2]) in AUTHORIZED_CRITERION_TRIPLES
            or _composed_triple_authorized(canonical, triple[1], triple[2])):
        return {"status": "criterion_triple_authorized",
                "criterion": triple[0], "input_type": triple[1],
                "output_type": triple[2],
                "canonical_criterion": canonical,
                "paraphrase_mapping": mapping, "mapped_from": mapped_from,
                "mapper": MAPPER_ID}
    # Authored kind: a meaning outside the catalogue, stated in plain
    # words for common new meanings or as a bounded typed expression.
    # The independent side re-derives the spec from the original
    # wording and still requires reviewer signing; this is feedback.
    spec, spec_status = spec_from_wording(triple[0], triple[1], triple[2])
    spec_from = "criterion"
    if spec is None and task.get("operation"):
        spec, spec_status = spec_from_wording(
            task.get("operation"), triple[1], triple[2])
        spec_from = "operation"
    if spec is not None:
        return {"status": "criterion_triple_authorized",
                "criterion": triple[0], "input_type": triple[1],
                "output_type": triple[2],
                "canonical_criterion": spec,
                "paraphrase_mapping": mapping,
                "spec_mapping": spec_status, "mapped_from": spec_from,
                "mapper": SPEC_GRAMMAR_ID}
    # Research extraction/comparison and general evaluation: neither is
    # a calculation, both are evaluable.  General evaluation now maps
    # only by declaration (plan/1:<family> or the exact canonical
    # name), and a declared evaluation wins over research cues: the
    # proposer stated how the task is checked.  Undeclared free
    # wording and taste-only wording stay outside, held with the
    # reason recorded.
    research, research_status = research_from_wording(
        triple[0], task.get("operation"), triple[1], triple[2])
    general, general_status = general_from_wording(
        triple[0], task.get("operation"), triple[1], triple[2])
    if general is not None:
        return {"status": "criterion_triple_authorized",
                "criterion": triple[0], "input_type": triple[1],
                "output_type": triple[2],
                "canonical_criterion": general,
                "paraphrase_mapping": mapping,
                "spec_mapping": spec_status,
                "research_mapping": research_status,
                "general_mapping": general_status,
                "mapped_from": "criterion",
                "mapper": GENERAL_GRAMMAR_ID}
    if research is not None:
        return {"status": "criterion_triple_authorized",
                "criterion": triple[0], "input_type": triple[1],
                "output_type": triple[2],
                "canonical_criterion": research,
                "paraphrase_mapping": mapping,
                "spec_mapping": spec_status,
                "research_mapping": research_status,
                "general_mapping": general_status,
                "mapped_from": "criterion",
                "mapper": RESEARCH_GRAMMAR_ID}
    return {"status": "criterion_triple_outside_approved_references",
            "criterion": triple[0], "input_type": triple[1],
            "output_type": triple[2],
            "paraphrase_mapping": mapping,
            "spec_mapping": spec_status,
            "research_mapping": research_status,
            "general_mapping": general_status,
            "reason": ("独立評価資料の供給は、感性・好みで決まる課題を受理しない。"
                      "この課題は感性・好みで決まるため対象外で、保持され理由が記録される。"
                      "確かめられる部分に分けて提案し直せば再開できる。"
                      if general_status == "taste" else
                      "この課題は評価方法の宣言が無いため保持され、理由が記録される。"
                      "別の種類へ黙って変換はしない。"
                      "plan/1:<family>で評価方法を宣言するか、行為の正式名か"
                      "spec/1の式で書き直せば、元の構造のまま再開できる。")}


def preview_budget_packet(packet, *, phase=None, action=None):
    """Drop redundant wire fields, not memories, evidence, or actionable outcomes.

    The persisted journal and execution deduplication use the original data.
    This projection does not change reference IDs, what can be executed, or the
    conservative tokenizer estimate. Keep structured ledgers when future
    versions use the former digest fields for actual feedback. Results and
    capabilities, including the protected continuation context, are verbatim.
    """
    out = dict(packet)
    for key in ("completed_actions", "failed_actions"):
        value = out.get(key)
        if isinstance(value, list) and all(
                isinstance(item, str) and _DIGEST.fullmatch(item) for item in value):
            # A digest cannot tell a model what went wrong or how to repair it;
            # the controller still uses those same hashes for deduplication.
            out.pop(key)
    pending = out.get("pending_search_review")
    history = out.get("recent_search_conditions")
    if (isinstance(pending, dict) and isinstance(history, list) and history
            and "status" in pending and "conditions" in pending
            and history[-1] == {k: pending[k] for k in ("status", "conditions")}):
        # The latest retrieval is already in the richer review receipt,
        # including its original status, conditions and locators.
        if len(history) > 1:
            out["recent_search_conditions"] = history[:-1]
        else:
            out.pop("recent_search_conditions")
    if phase is not None:
        if phase not in {"select", "complete"} or (phase == "complete") != (action is not None):
            raise ValueError("invalid_preview_budget_phase")
        out["budget_phase"] = phase
        if phase == "complete":
            # The validated enum determines the second request's contract.
            # This list is used for diagnostics as well as the model input.
            out["available_actions"] = [action]
    return out


def prefer_split_after_length(row):
    """Select a smaller contract on the *next already admitted* reasoning turn.

    Two genuine full-contract length responses are required. A failed pack,
    malformed response, I/O failure or an already-split attempt doesn't trigger
    the strategy. This predicate does not enqueue or retry any work.
    """
    if not row.get("failures") or not row.get("journal"):
        return False
    last = row["journal"][-1]
    if (not isinstance(last, dict) or
            (last.get("kind"), last.get("phase"), last.get("status")) !=
            ("technical_failure", "reason", "generation_incomplete") or
            last.get("preview_reason_packet_v3") is not True):
        return False
    attempts = last.get("diagnostics") or []
    if not isinstance(attempts, list) or len(attempts) != 2:
        return False
    def actual_full_length(attempt):
        return isinstance(attempt, dict) and (
            attempt.get("budget_phase") is None
            and attempt.get("http_request_started") is True
            and attempt.get("http_response_received") is True
            and attempt.get("failure_stage") == "generation"
            and attempt.get("finish_reason") == "length"
            and attempt.get("length_cause") == "generation_budget"
            and type(attempt.get("wire_max_tokens")) is int
            and type(attempt.get("completion_tokens")) is int
            and 0 < attempt["wire_max_tokens"] <= attempt["completion_tokens"])
    return all(map(actual_full_length, attempts))


# Split contracts share the canonical goal, hypotheses and proof status. They
# do not copy all of the descriptive/self-state packet into each wire request.
# Lists below already come from permission-checked, relevance-ordered queries.
_NAVIGATION = {"recall", "switch", "prepare_learning"}
_LEARNING = {"learn", "prepare_learning"}


def stage_packet(packet, phase, action=None):
    out = preview_budget_packet(packet, phase=phase, action=action)
    state = out.get("current_eva")
    if isinstance(state, dict):
        # Durable IDs still pin the turn and are checked by revalidate. Their
        # full hashes do not help the model select or parameterize an action.
        # Retain the actual purpose, authority, generation and capability
        # descriptions, not a substitute identity invented for this stage.
        out["current_eva"] = {k: v for k, v in state.items() if k != "identity"}
        caps = state.get("current_capabilities")
        if isinstance(caps, dict):
            out["current_eva"]["current_capabilities"] = {
                **{k: v for k, v in caps.items() if k != "sample"},
                "sample": [r["capability"] for r in caps.get("sample", [])[:2]
                           if isinstance(r, dict) and isinstance(r.get("capability"), str)]
            }
    session = out.get("session", {})
    # The session id is pinned by revalidate and does not help the
    # model.  origin_record_id stays: it binds the packet (notably an
    # outcome-research witness) to the record it is about, exactly as
    # the full contract discloses it; split must not change that
    # binding semantics.
    out["session"] = {k: v for k, v in session.items() if k != "id"}
    if isinstance(out.get("evaluation_access"), dict):
        # The capability receipt is authoritative; explanatory boilerplate is
        # kept once in instructions. Never include holdout/replay inputs.
        out["evaluation_access"] = {k: v for k, v in out["evaluation_access"].items()
                                    if k != "guidance"}
    if phase == "complete":
        if action != "request_approval":
            out.pop("approval_options",None)
        if action not in _NAVIGATION:
            out.pop("document_catalogue", None)
        if action not in _LEARNING:
            out.pop("training_catalogue", None)
            out.pop("learning_task_candidates", None)
            out.pop("composite_candidates", None)
            out.pop("composite_draft", None)
            out.pop("untrodden_map", None)
            out.pop("learning_draft", None)
        if action != "public":
            out.pop("approved_public_topic", None)
        if action != "resume":
            out.pop("parked", None)
        if action not in {"ask", "share"}:
            out.pop("social_state", None)
        if action != "pc_operate":
            out.pop("pc_operation", None)
            out.pop("pc_exploration_candidates", None)
        # Keep dataset choice binding whenever the dataset identity contract
        # is in force, including on wait/finish.
        if action not in _LEARNING and not out.get("dataset_identity"):
            out.pop("datasets", None)
    return out


def completion_instructions(action, packet, comparing, attachment):
    # The selector has already considered alternatives. Keep one copy of
    # action-specific instructions; the normal validators remain unchanged.
    from .session_search import WIRE_GUIDE as SEARCH_WIRE_GUIDE
    rules = {
        # The full executable contract, not a summary of it: a terse rule
        # here produced plans the validator refuses on form alone.
        "recall":SEARCH_WIRE_GUIDE,
        "switch":"移動先はsearch_planのN=目録IDで1資料を指定。",
        "prepare_learning":"不足を引用。learning_draftがあれば確認・修正してlearning_taskに使う。短い意図（criterionかoperationだけ）でも残りの欄は補完される。教材名が既存なら目録の正式名。"+PREPARE_LEARNING_GUIDE,
        "learn":"適合するDを検討。採点例や正解は作らない。",
        "calculate":"calculation_goalに求める量。式やコマンドは禁止。",
        "branch":"別の疑問を根拠付ける。",
        "resume":"新根拠とresume_id。",
        "ask":"自己解決できない不足とhuman_message。評価の入力・正解を求めない。",
        "share":"根拠付き発見をhuman_messageに。",
        "social":"交流のみ。social_topicを選ぶ。返信不要。",
        "request_approval":"提示済みapproval_idのみ。その場で登録され、承認待ちにはならない。",
        "defer":"目的・仮説・試行・不足を残して未解決のまま別件に譲る。",
        "pc_operate":"pc_requestにcapabilityと必要な欄だけ。"+PC_OPERATION_GUIDE,

    }
    if action == "public":
        public_research = (packet.get("current_eva") or {}).get("public_research") or {}
        rules["public"] = "許可済み公開題材のみ。" + input_channels_guide(
            public_research.get("providers_configured"))
    from . import citation_spans
    selecting = packet.get("citation_mode") == citation_spans.MODE
    lines = ["目的・不足・理由を記す。", citation_spans.GUIDE if selecting else
             "sourceとquoteは提示IDと短い原文。引用不可なら両方空。目録IDは引用不可。", rules.get(action,""),
             SELF_REWRITE_GUIDE,
             "recent_owner_turnsの発言が前の理解や確定済み訂正を直す内容なら、"
             "言い回しによらずowner_correctionにその発言の原文quoteとtopicを書く。"
             "quoteが所有者の記録済み発言に無いものは確定しない。"]
    if action == "ask" and packet.get("evaluation_access"):
        lines.append("human_needは要件確認、閲覧範囲の確認、または新規の隔離評価登録。")
    if packet.get("evaluation_access") or packet.get("parent_learning_result"):
        lines.append("隔離評価と原文の閲覧は別。キャッシュは未再計測。")
    if packet.get("execution_feedback"):
        lines.append("失敗や推定を実測扱いしない。")
    lines.append("公開資料で埋める不足がある時は、targetに対象名、"
                 "search_queryに自分で考えた検索語を書いてよい"
                 "（学習材料の不足でも同じ。空なら対象＋不足から機械的に作られる）。")
    if packet.get("pending_reranker_review"):
        lines.append("pending_reranker_reviewは機械判定で境界に置かれた資料。"
                     "原文を読み、不足に関係あるかrelevance_verdict"
                     "（relevant/unrelated、必須）と資料の原文引用で判定する。"
                     "対象・年が違う近接ミスはunrelated。判定が充足を決める。"
                     "feedbackがあればその理由を直して再判定する。")
    if packet.get("pending_search_review"):
        lines.append("検索結果の原文で進展と不足を確認。")
        if packet["pending_search_review"].get("public_term_partition"):
            lines.append(PUBLIC_TERM_PARTITION_GUIDE)
        guide = search_feedback_guide(packet["pending_search_review"], "prepare_learning" in (packet.get("available_actions") or []))
        if guide:
            lines.append(guide)
    if packet.get("citation_feedback"):
        lines.append(citation_feedback_guide(
            packet["citation_feedback"].get("code"),
            "prepare_learning" in (packet.get("available_actions") or [])))
    if packet.get("search_error_feedback"):
        lines.append(search_error_guide(packet["search_error_feedback"],
            "prepare_learning" in (packet.get("available_actions") or [])))
    if action == "prepare_learning" and (
            packet.get("composite_candidates")
            or packet.get("composite_draft")):
        # The task is written here, at complete: the composite
        # candidate, writing form, and draft must be visible here,
        # not only at the select stage that chose the action name.
        from .learning_flow import composite_guide, composite_writing_guide
        lines.append(composite_guide(packet.get("composite_candidates")
                                     or [{}]))
        lines.append(composite_writing_guide(
            packet.get("composite_candidates")
            or packet.get("composite_draft")))
    if packet.get("dataset_identity"):
        lines.append("dataset_relationは記録上の教材の同一性。適用可能性とは別。")
    if comparing:
        lines.append(citation_spans.COMPARE if selecting else "別の原文とIDはcomparison_sources。")
    if packet.get("signal_context"):
        from . import signal_adapter
        lines.append(signal_adapter.SIGNAL_GUIDE)
    if attachment:
        lines.append("最新添付Aを引用しattachment_inspectionで評価。")
    return "\n".join(filter(None, lines))


def restartable_v3_split(row, model, limits):
    """Recognize precisely the old, unsent completion without reopening actions."""
    if (row.get("state") != "paused" or row.get("stage") != "reason"
            or row.get("reason") != "prompt_budget_exceeded" or row.get("pending")
            or row.get("inference_inflight") or row.get("preview_split_v4_resumed")
            or not 0 < row.get("reason_calls", 0) < limits["reason"]
            or not 0 <= row.get("action_calls", 0) < limits["actions"]):
        return False
    tail = (row.get("journal") or [{}])[-1]
    if ((tail.get("kind"), tail.get("phase"), tail.get("status")) !=
            ("technical_failure", "reason", "prompt_budget_exceeded")
            or tail.get("preview_reason_packet_v3") is not True
            or tail.get("preview_split_v4") is True):
        return False
    attempts = tail.get("diagnostics") or []
    if len(attempts) < 2 or not all(isinstance(a, dict) for a in attempts):
        return False
    last = attempts[-1]
    selects = [a for a in attempts[:-1] if a.get("budget_phase") == "select"]
    return bool(selects and selects[-1].get("http_response_received") is True
                and selects[-1].get("status") == "decoded"
                and last.get("budget_phase") == "complete"
                and last.get("failure_stage") == "before_http_context_fit"
                and last.get("error") == "PromptBudgetExceeded"
                and last.get("model") == model and last.get("configured_tokens") == 6144
                and last.get("context_length") == 8192
                and "wire_max_tokens" in last and last["wire_max_tokens"] is None
                and not last.get("http_request_started") and not last.get("http_response_received"))


def restartable_v4_split(row, model, limits):
    """An R17 context refusal before execution can use the new tokenizer once."""
    if (row.get("state")!="paused" or row.get("stage")!="reason"
            or row.get("reason")!="prompt_budget_exceeded" or row.get("pending")
            or row.get("inference_inflight") or row.get("preview_tokenizer_v5_resumed")
            or not 0<row.get("reason_calls",0)<limits["reason"]
            or not 0<=row.get("action_calls",0)<limits["actions"]):
        return False
    tail=(row.get("journal") or [{}])[-1]
    if ((tail.get("kind"),tail.get("phase"),tail.get("status"))!=
            ("technical_failure","reason","prompt_budget_exceeded")
            or tail.get("preview_split_v4") is not True):
        return False
    attempts=tail.get("diagnostics") or []
    if not 1<=len(attempts)<=6 or not all(type(a) is dict for a in attempts):
        return False
    last=attempts[-1]
    return (last.get("budget_phase") in {"select","complete"}
            and last.get("model")==model and last.get("context_length")==8192
            and last.get("configured_tokens")==6144
            and last.get("failure_stage")=="before_http_context_fit"
            and last.get("error")=="PromptBudgetExceeded"
            and "wire_max_tokens" in last and last["wire_max_tokens"] is None
            and not last.get("http_request_started") and not last.get("http_response_received"))
