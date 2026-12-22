"""Pure byte generator for founder-visible synthetic signed-list lessons.

Supplies public training, separately defined small learner checks, and prose.
It does not supply the independent pilot assessment, a grant, a candidate or
proof of learning. The ordinary learner's existing partition fence still applies.
"""
from hashlib import sha256
from uuid import UUID
from statistics import median

from eva.kernel import canonical


def _training(category):
    for n in range(3, 15):
        readings = [-3*n-category, 2*n+5, -n-4, 0, n%4+1]
        shift = (n+category) % len(readings)
        yield readings[shift:] + readings[:shift]


def _practice_checks(category):
    # Independently laid out observations; not a split of one produced list.
    # These task-local checks are separate from the >=1000 anchor domain.
    for n in range(8):
        readings = [114+2*n+category, -(72+3*n), 0, -177-n, 144-2*n]
        shift = (2*n+category) % len(readings)
        yield readings[shift:] + readings[:shift]


def _replay(category):
    # A distinct unlabelled exercise for the ordinary learner to replay.
    yield [-421, 83+category, -339, 5, 218]


def _rows(category, split, aggregate):
    build = {"training": _training, "holdout": _practice_checks, "replay": _replay}[split]
    return ([[xs] for xs in build(category)] if split == "replay"
            else [[xs, aggregate(abs(v) for v in xs)] for xs in build(category)])


def public_founder_material(owner):
    """Return a fresh filename->bytes inventory; do not read/write any path."""
    if type(owner) is not str or len(owner) != 36 or str(UUID(owner)) != owner:
        raise ValueError("preview_public_founder_canonical_owner_required")
    files = {
        "signed_list_lessons.txt": (
            "公開合成資料：符号付き整数リストの集計\n"
            "観測値の符号を取り除いた絶対値について、総和と中央値を考えます。"
            "符号付きのまま集計した結果とは異なる場合があります。\n"
            "この資料は練習と教材内の確認用です。独立した評価試行の資料、許可、"
            "候補、または学習成果ではありません。\n"
        ).encode("utf-8"),
    }
    for kind, (label, aggregate) in enumerate((("absolute_sum", sum), ("absolute_median", median))):
        schema = {"dataset": "public_founder_" + label,
                  "context": "Public synthetic arithmetic practice and task-local check only",
                  "criterion": "Total magnitude" if kind == 0 else "Median magnitude",
                  "input_type": "nums", "output_type": "num"}
        for split in ("training", "holdout", "replay"):
            files[label + "_" + split + ".json"] = canonical({
                "format": "eva-observed-examples/1", "split": split,
                "schema": schema, "rows": _rows(kind, split, aggregate),
            }).encode("utf-8")
    manifest = {"format": "eva-preview-founder-sources/1", "owner": owner,
                "files": {name: sha256(raw).hexdigest() for name, raw in files.items()}}
    return {"sources.json": canonical(manifest).encode("utf-8"), **files}


def admitted_public_family(owner, visible_training_sha256):
    """Determine eligible bounded pilot family, not evaluation authorization.

    The second argument must be obtained from a verified live selection, not
    from a request body or from a model's declaration of its task family.
    """
    from eva.learning.method_lifecycle import _hex, visible_training_fingerprint
    from eva.perception.example_manifest import parse_table

    if not _hex(visible_training_sha256):
        return None
    files = public_founder_material(owner)
    matching = []
    for name in ("absolute_sum", "absolute_median"):
        spec, split, rows = parse_table(files[name + "_training.json"].decode("utf-8"))
        if split != "training":
            raise ValueError("preview_public_founder_wrong_partition")
        if visible_training_fingerprint(spec["input_type"], spec["output_type"], rows) == visible_training_sha256:
            matching.append(name)
    return matching[0] if len(matching) == 1 else None


def public_founder_catalog(owner):
    """Reconstruct exact public observation coordinates without reading paths."""
    from eva.kernel import digest
    catalog = {}
    for name, raw in public_founder_material(owner).items():
        if name != "sources.json":
            sha = sha256(raw).hexdigest()
            catalog[digest(["eva-preview-founder-observation/1", owner, name, sha])] = sha
    return catalog
