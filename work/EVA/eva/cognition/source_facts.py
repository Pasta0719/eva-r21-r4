"""Extract control and data-flow observations, never execute code or infer uptime."""
from __future__ import annotations
import ast
import re


def logic(tree, lines):
    """Recognize bounded, inspectable relationships over the observed AST."""
    out=[]
    for fn in (n for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))):
        # Search only this function body; do not merge facts from nested defs.
        nodes=[]
        queue=list(fn.body)
        while queue:
            node=queue.pop()
            nodes.append(node)
            if not isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef,ast.Lambda)):
                queue.extend(ast.iter_child_nodes(node))
        def expr(node):
            try: return ast.unparse(node)[:220]
            except (RecursionError,ValueError): return ""
        def fact(kind,line,end,text):
            out.append({"kind":kind,"first":line,"last":end,"name":fn.name,"text":text})
        fn_src="\n".join(lines[fn.lineno-1:fn.end_lineno])
        # Look for both halves of ID-based grouping, not merely one occurrence
        # of 'turn_id' or an assertion in a docstring.
        if ("'turn_id'" in fn_src or '"turn_id"' in fn_src) and "conversation_event" in fn_src:
            joins=[n for n in nodes if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=="extend"
                   and any("replies.get" in expr(a) for a in n.args)]
            keys=[n for n in nodes if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=="setdefault"
                  and n.args and "target" in expr(n.args[0])]
            if joins and keys:
                fact("order",min(keys[0].lineno,joins[0].lineno),max(keys[0].lineno,joins[0].lineno),
                     "通常の返答は conversation_event で対応する質問IDに結び付け、質問の直後に並べます。"
                     "この表示順は応答が生成された到着順とは別です。")
        for node in nodes:
            if isinstance(node,ast.AsyncWith):
                for part in node.items:
                    e=expr(part.context_expr)
                    if re.search(r"(?:chat|dialogue|conversation).*lock",e,re.I):
                        fact("serialize",node.lineno,node.lineno,f"`{fn.name}` は `{e}` を取得してから処理します。"
                             "同じロックを使う対話処理は同時にこの区間へ入りません。")
            if isinstance(node,ast.If):
                test=expr(node.test)
                sample=[expr(body) for body in node.body[:4]]
                if "chat_pending" in test and any("allowed.add('dialogue')" in row for row in sample):
                    fact("initiative",node.lineno,node.lineno+1,
                         "対話待ちがないなどの条件を満たす場合だけ、自発対話を活動候補へ追加します。"
                         "この条件は、思考や学習を含む活動全体を止めるものではありません。")
                elif "chat_pending" in test and any(isinstance(n,ast.Return) for n in node.body[:2]):
                    if "dialogue" in test:
                        fact("initiative",node.lineno,node.lineno+1,
                             "自発対話の活動候補が選ばれても、対話要求が待機中ならその場で実行しません。")
                if "running.priority" in test and any(".cancel" in row for row in sample) and re.search("priority",fn_src):
                    fact("preemption",node.lineno,node.end_lineno,
                         "優先度の低い実行中の推論に対して、条件に該当するとキャンセルを要求します。"
                         "対象はこの推論ジョブであり、非推論の活動まで停止したとは言えません。")
    return sorted(out,key=lambda f:(f["first"],f["kind"]))[:60]


def wanted(query,topics):
    kinds=set()
    if 1 in topics:
        kinds.update(("order","serialize"))
    if 2 in topics:
        kinds.update(("initiative","preemption"))
        if 0 in topics:
            kinds.add("serialize")
    return kinds
