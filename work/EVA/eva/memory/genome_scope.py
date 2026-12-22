"""Conservative wire boundary for standalone-only graph DNA.

There is no synthesized peer DNA and no local ID to mask by editing its hash.
Existing paired lineages stay ordinary; legacy/private heads can at most
expose the last actual verified public ancestor to already authorized peers.
"""
import json

from ..kernel import digest

LOCAL_GRAPH_SLOT = "public_cache_prediction_graph"
MAX_PUBLIC_ANCESTORS = 48


def local_only(genome):
    return genome.get("_local_experience") is True or LOCAL_GRAPH_SLOT in genome


def peer_present(store):
    # A malformed legacy device doesn't prove there are no authorized peers.
    return bool(store.db.execute("""
        SELECT 1 FROM devices WHERE CASE WHEN json_valid(body)
          THEN COALESCE(json_type(body, '$.enabled') != 'false', 1)
          ELSE 1 END LIMIT 1
    """).fetchone())


def legacy_pairing_hold(store):
    """Prior prototype did not attest all standalone experiment publications."""
    return bool(store.db.execute("""
        SELECT 1 FROM genomes WHERE CASE WHEN json_valid(body) THEN
            json_type(body,'$.public_cache_prediction_graph')='object'
            AND COALESCE(json_extract(body,'$.public_cache_prediction_graph.proof_scope'),'')!='standalone-local-lab-v2'
            ELSE 0 END LIMIT 1
    """).fetchone())


def public_identity(store, identity):
    """Caller holds Hub's existing consistent read snapshot."""
    head = identity["current_genome"]
    for _ in range(MAX_PUBLIC_ANCESTORS):
        row = store.get("genomes", head)
        if (not isinstance(row, dict) or row.get("genome_id") != head or row.get("eva_id") != identity["id"]
                or digest({k:v for k,v in row.items() if k!="genome_id"}) != head):
            break
        if not local_only(row):
            # An ordinary verified head is unchanged (same wire format). A
            # historical fallback may not be synthesized from private data.
            if head == identity["current_genome"]:
                return identity
            exact = store.db.execute("""
                SELECT body FROM sync_events WHERE table_name='genomes' AND row_id=?
                ORDER BY sequence DESC LIMIT 1
            """,(head,)).fetchone()
            if exact is None or not exact["body"] or digest(row) != digest(json.loads(exact["body"])):
                break
            return {**identity,"current_genome":head}
        parents = row.get("parent_genome_ids")
        if not isinstance(parents,list) or len(parents)!=1 or not isinstance(parents[0],str):
            break
        head=parents[0]
    raise PermissionError("同期用に検証済みの公開DNAがありません")
