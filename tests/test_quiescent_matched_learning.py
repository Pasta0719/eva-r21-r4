from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from eva.kernel import digest
from eva.cognition import learning_origin as original_learning, parent_result
import matched_research_projection as m

origin = original_learning


class ProtectedB(unittest.TestCase):
    def setUp(self):
        self.id="aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee"
        self.event="bbbbbbbb-bbbb-4ccc-8ddd-eeeeeeeeeeee"
        self.candidate="cccccccc-bbbb-4ccc-8ddd-eeeeeeeeeeee"
        self.session="cognition-session:"+digest("ordinary B")
        self.exp=digest("experience")
        self.task="experience:"+digest("task")
        self.sources=[digest("source")]
        self.method=digest("method")
        self.plan=digest("plan")
        self.head=digest("B head")
        self.before=digest("A head")
        self.skill="inherited-skill"
        self.intent=digest("intent")
        self.evaluation="dddddddd-bbbb-4ccc-8ddd-eeeeeeeeeeee"
        self.report="report"
        self.sealed=digest("closed B")
        self.anchor=m.Anchor(digest("expected request"),digest("retained A"),self.id,
           self.before,1,self.head,2,self.sealed,self.method,digest(["typed-observed-task/1",self.task,self.sources]),
           self.session,self.event,self.exp,self.candidate)
        result={"skill_id":self.skill}
        parent={"kind":"cognition_session","id":self.session,"state":"ready","stage":"reason",
                "pending":None,"inference_inflight":None,"completed_intents":[self.intent],
                "skill_application":result,"journal":[{"kind":"skill_result","action":"learn",
                "status":"applied","learning_id":self.exp,"skill_ids":[self.skill],
                "parent_result_binding":{"event":self.event}}]}
        event={"id":self.event,"event_type":"learning_result","source":"laboratory","content":{},
               "provenance":{}}
        experiment={"independent_replay":True,"repeatable":True,"passed":True,
                    "all_examples_matched":True,"score":1.0,"inputs":[1,2,3,4]}
        nominated={"status":"adopted","target_capability":self.task,"measured_results":experiment,
                   "parent_genome_id":self.before,"proposed_structure":{},
                   "typed_method_id":self.method,"typed_plan_sha256":self.plan}
        report={"status":"adopted","task":self.task,"generation":2,
                "typed_method_use":"typed-method-acquisition:"+self.candidate}
        self.parent=parent
        self.rows={
            ("operational",self.session):parent,
            ("operational",origin.COMMIT+self.event):{"candidate":self.candidate,
              "candidate_hash":digest(nominated),"report":self.report,"report_hash":digest(report),
              "event_hash":origin._hash_event(event),"genome":self.head,"parent_session":self.session,
              "experiment":self.evaluation,"experiment_hash":digest(experiment)},
            ("operational","isolated-learning-check:"+self.evaluation):{"experiment_hash":digest(experiment)},
            ("operational",report["typed_method_use"]):{"_local_experience":True,"status":"adopted",
                "method_id":self.method,"plan_sha256":self.plan,"experiment":self.evaluation},
            ("events",self.event):event, ("experiments",self.evaluation):experiment,
            ("learning_results",self.report):report,("evolution_candidates",self.candidate):nominated,
            ("skills",self.skill):{"evaluation_results":[self.evaluation]},
            ("generation_history",self.head):{"previous":self.before,"candidate":self.candidate,
                "generation":2,"skills":[self.skill],"status":"adopted"},
            ("experience_learning",self.exp):{"state":"applied","evaluation_origin":"own_attempt",
                "origin_table":"operational","origin_id":self.session,"task":self.task,
                "sources":self.sources,"result":result,"skill_id":self.skill,
                "evaluation_attempt":{"parent":self.session,"owner":self.exp,"intent":self.intent}},
        }
        self.store=SimpleNamespace(get=lambda t,k,d=None:self.rows.get((t,k),d),
           identity=lambda:{"id":self.id},genome=lambda:{"genome_id":self.head,"inherited_skill_ids":[self.skill]},
           genome_pointer_epoch=lambda *_:2,transaction=nullcontext)
        self.measurement={"locator":self.evaluation,"adoption":"current","proof":"independent_holdout","passed":True}

    def checked(self,**opts):
        from eva.cognition import parent_result
        from eva.learning import skill_identity
        with (patch("eva.cognition.learning_origin",origin),
              patch.object(parent_result,"_measurement",return_value=self.measurement),
              patch.object(skill_identity,"identifier",return_value=self.skill)):
            return m.stopped_matched_learning_summary(self.store,self.anchor,
                                **{"database_sha256":self.sealed,"plan_sha256":self.plan,"live":lambda:True,**opts})

    def test_quiescent_ready_allowed_in_protected_lane_only(self):
        with patch("eva.learning.skill_identity.identifier",return_value=self.skill):
            assert origin.verify(self.store,self.event,self.rows["events",self.event],parent_followthrough=True)[1] == "learning_event_parent_outcome_not_settled"
        self.assertEqual(self.checked()["skill_id"],self.skill)
        self.assertEqual(self.parent["state"],"ready")

    def test_drift_or_false_proof_does_not_fall_back(self):
        for update in ({"pending":{"running":True}},{"inference_inflight":"reason"},
                       {"completed_intents":[]},{"stage":"learn"},{"journal":[]},
                       {"skill_application":{"skill_id":"wrong"}}):
            old=dict(self.parent)
            try:
                self.parent.update(update)
                self.assertIsNone(self.checked())
            finally:
                self.parent.update(old)
        self.assertIsNone(self.checked(database_sha256=digest("other bytes")))
        self.assertIsNone(self.checked(plan_sha256=digest("other plan")))
        self.measurement["passed"]=False
        self.assertIsNone(self.checked())

    def frozen_receiver(self):
        app=SimpleNamespace(store=self.store)
        view={"kind":"matched_research_comparison","scope":m.DOMAIN,"metric":m.METRIC,
              "adoption_allowed":False,"task_choice_compared":False,"cpu_rss_matched":False,
              "status":"validated_acquisition_advantage"}
        incoming=m.ColdResearchReceipt(self.anchor,lambda a:view if a==self.anchor else None)
        m.attach_cold_research_context(app,incoming,database_sha256=self.sealed,
            retained_sha256=self.anchor.original_install_sha256,
            inherited=lambda:SimpleNamespace(method_id=self.method,plan_hash=self.plan))
        return app._protected_matched_learning_summary

    def test_receiver_frozen_acquisition_survives_benign_parent_progress(self):
        from eva.learning import skill_identity
        with (patch("eva.cognition.learning_origin",origin),
              patch.object(parent_result,"_measurement",return_value=self.measurement),
              patch.object(skill_identity,"identifier",return_value=self.skill)):
            check=self.frozen_receiver()
            initial=check(self.event)
            self.assertTrue(initial)
            self.parent.update(state="finished",reason="independent followup",reason_calls=2)
            self.parent["journal"].append({"kind":"interpretation","status":"unbound_proposal"})
            self.assertEqual(check(self.event),initial)
            self.parent["pending"]={"running":True}
            self.assertIsNone(check(self.event))
            self.parent["pending"]=None
            self.parent["journal"][0]["foreign"]="changed evidence despite same exact event"
            self.assertIsNone(check(self.event))

    def test_bracket_live(self):
        live=iter((True,False))
        self.assertIsNone(self.checked(live=lambda:next(live)))
