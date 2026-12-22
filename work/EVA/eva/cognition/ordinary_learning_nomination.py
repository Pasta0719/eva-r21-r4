"""Local evidence of an ordinary task choice; never verifier or authority input."""
from ..kernel import digest
from ..learning import Task
from .parent_result import FAILURES, running_attempt


def capture(store, task, attempt, sources):
    """Bind an uncached, grounded ordinary selection before its evaluation.

    The typed task and sources have already been validated by ExperienceLearning.
    Reports do not prove any independent cohort eligibility, retained method,
    actual use or benefit. No task prose or raw rows enter the result.
    """
    try:
        if (type(task) is not Task or not store.db.in_transaction
                or not running_attempt(store,task.key,attempt)):
            return None
        item=store.get("experience_learning",attempt["owner"],{})
        parent=store.get("operational",attempt["parent"],{})
        if (item.get("sources")!=sources or type(sources) is not dict
                or set(sources)!={"training","holdout","replay"}
                or not all(type(partition) is list and partition for partition in sources.values())
                or any(type(source) is not dict or set(source)!={"document_id","sha256"}
                       for partition in sources.values() for source in partition)):
            return None
        last=parent["journal"][-1]
        if (last.get("kind"),last.get("status"))!=("validated_plan","validated_for_execution"):
            return None
        plan=last.get("plan")
        selection=last.get("dataset_selection")
        if (type(plan) is not dict or type(plan.get("dataset")) is not str
                or type(selection) is not dict or set(selection)!={"offered","supplied","selected"}
                or type(selection["supplied"]) is not list
                or selection["offered"]!=selection["supplied"]
                or selection["selected"]!=plan["dataset"]
                or not plan["dataset"] or plan["dataset"] not in selection["supplied"]):
            return None
        state=store.self_state()
        if state["status"]!="ok":
            return None
        owner,genome=state["identity"]["id"],state["genome"]["genome_id"]
        epoch=store.genome_pointer_epoch(owner,genome)
        if type(epoch) is not int or epoch<0:
            return None
        return {"format":"eva-local-ordinary-learning-nomination/1",
                "trust":"local_choice_only", "owner":owner,"genome":genome,"epoch":epoch,
                "session":attempt["parent"],"attempt_sha256":digest(attempt),
                "model_plan_sha256":digest(last),
                "task_scope_sha256":digest(["typed-observed-task/1",task.key,sources]),
                "training_sha256":digest(task.training),
                "input_type":task.input_type,"output_type":task.output_type}
    except FAILURES:
        return None
