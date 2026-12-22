"""Check already required native blind leaf locations before starting work A."""
from pathlib import Path
import os

from deployment_material import _data_json
from prospective_blind_corpus import MAX_BYTES
from prospective_comparison_host import _SOURCE_MAX, _file_stamp, _require_unused, _root_id
from prospective_scope_index import resolve


def checked_inventory(root, index_bytes, scope):
    """Check only protected metadata. No blind body, secret, or trial spend."""
    from eva.perception.file_access import _linux_mounts
    from wsl_preview import _trusted_path

    if not isinstance(root,Path) or root.name!="research-blind":
        raise PermissionError("preview_research_blind_preflight_wrong_root")
    _trusted_path(root,private=True,directory=True)
    _linux_mounts(root)
    root_id = _root_id(root.lstat())
    index=_data_json(index_bytes)
    try:
        entries=index["entries"]
        first=entries[0]
        resolve(index, expected_sha256=scope.applicability_sha256, owner=scope.owner,
                plan=scope.plan_sha256, task_scope=first["task_scope"],
                training=first["training"], ordered_components=())
    except (KeyError,TypeError,IndexError) as exc:
        raise PermissionError("preview_research_blind_preflight_bad_index") from exc
    if index["components"]:
        raise PermissionError("preview_research_blind_preflight_not_single_method")
    pins=[]
    for row in entries:
        reservation=row["reservation"]
        _require_unused(root,reservation)
        source,blind=(root/(reservation+s) for s in (".sources.json",".json"))
        _linux_mounts(source)
        _linux_mounts(blind)
        pins.append((reservation,_file_stamp(source,_SOURCE_MAX),_file_stamp(blind,MAX_BYTES)))
    if _root_id(root.lstat()) != root_id:
        raise PermissionError("preview_research_blind_preflight_moved_vault")
    return root_id, tuple(pins)


def checked_exact_inventory(root,index_bytes,scope):
    inventory=checked_inventory(root,index_bytes,scope)
    expected={key+suffix for key,*_ in inventory[1] for suffix in (".json",".sources.json")}
    if (root.lstat().st_dev,root.lstat().st_ino)!=inventory[0] or set(os.listdir(root))!=expected:
        raise PermissionError("preview_blind_stage_unexpected_inventory")
    return inventory
