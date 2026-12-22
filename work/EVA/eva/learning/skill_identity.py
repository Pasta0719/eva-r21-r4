"""Separate verified local/private and public skill registrations without overwriting old proof."""
from ..kernel import digest

LOCAL = "standalone_graph"
SHARED_AFTER_PRIVATE = "shared_revalidated_after_private"


def identifier(task, executable, scope=None):
    if scope is None:
        return digest([task,executable])
    if scope in (LOCAL,SHARED_AFTER_PRIVATE):
        return digest(["skill-identity-v2",scope,task,executable])
    return None


def verified_registration(skill, task, key):
    if (not isinstance(skill,dict) or type(key) is not str or skill.get("id")!=key
            or skill.get("task")!=task or not isinstance(skill.get("executable_representation"),dict)):
        return False
    scope=skill.get("skill_identity_scope")
    if (scope==LOCAL and skill.get("_local_experience") is not True
            or scope==SHARED_AFTER_PRIVATE and skill.get("_local_experience") is True):
        return False
    return identifier(task,skill["executable_representation"],scope)==key


def for_adoption(store, task, executable, standalone):
    original=identifier(task,executable)
    if standalone:
        return identifier(task,executable,LOCAL),LOCAL
    prior=store.get("skills",original,{})
    # Sticky privacy protects old bytes. Only the freshly and independently
    # evaluated registration may sync, under its own distinct identifier.
    if isinstance(prior,dict) and prior.get("_local_experience") is True:
        return identifier(task,executable,SHARED_AFTER_PRIVATE),SHARED_AFTER_PRIVATE
    return original,None
