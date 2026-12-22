from types import SimpleNamespace
import unittest
from eva.kernel import digest
from matched_research_projection import Anchor, DOMAIN, METRIC
from stopped_c_witness import PREFIX, _inspect


class Witness(unittest.TestCase):
    def setUp(self):
        self.request="1"*64
        self.identity="aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee"
        self.anchor=Anchor(self.request, "2"*64, self.identity, "3"*64,0,"4"*64,1,
                           "5"*64,"6"*64,"7"*64,"cognition-session:"+"8"*64,
                           self.identity,"9"*64,self.identity)
        self.projection={"kind":"matched_research_comparison","scope":DOMAIN,"metric":METRIC,
                         "adoption_allowed":False,"task_choice_compared":False,
                         "cpu_rss_matched":False,"status":"validated_acquisition_advantage"}
        self.seed="a"*64
        record=digest(["matched_outcome",self.request])
        self.sid="cognition-session:"+digest(["outcome_research",record,self.seed])
        self.intent="b"*64
        self.decision={"kind":"interpretation","citation":"exact",
                       "provenance":{"bound_id":"O1"}}
        self.outcome={"kind":"measured_result","status":"reproduced","action":"calculate"}
        self.packet={"status":"decoded","http_request_started":True,"http_response_received":True,
                     "wire_matched_projection_sha256":digest(self.projection),"budget_phase":"complete"}
        self.rows={
            "outcome-research-matched:"+self.request:{"turn":self.sid},
            self.sid:{"id":self.sid,"kind":"cognition_session",
                "seed":{"table":"outcome_research","matched_request":self.request,
                        "event_id":self.anchor.event,"record":record,"content":self.seed},
                "journal":[self.decision,self.outcome],"completed_intents":[self.intent]},
            PREFIX+self.sid:{"kind":"cold_research_action_witness","request":self.request,
                "event":self.anchor.event,"session":self.sid,"projection_sha256":digest(self.projection),
                "reason_call":1,"decision_index":0,"decision_sha256":digest(self.decision),
                "outcome_index":1,"outcome_sha256":digest(self.outcome),
                "intent":self.intent,"action":"calculate"},
            "session_input:"+self.sid+":1":{"session_id":self.sid,"sent_to_provider":True,
                "input_audit":{"wire_attempts":[self.packet]}},
        }
        self.view=SimpleNamespace(identity=lambda:{"id":self.identity},
                                  get=lambda _,key,default:self.rows.get(key,default))

    def witness(self,live=lambda:True):
        return _inspect(self.view,anchor=self.anchor,expected_seed=self.seed,
                        expected_projection=self.projection,live=live)

    def test_complete_nonretrieval_action(self):
        self.assertEqual(self.witness().action,"calculate")

    def test_unconfirmed_or_select_only_or_wrong_wire_fail_closed(self):
        for change in ({"http_response_received":False},{"budget_phase":"select"},
                       {"wire_matched_projection_sha256":"f"*64}):
            with self.subTest(change=change):
                old=dict(self.packet)
                self.packet.update(change)
                with self.assertRaises(PermissionError):
                    self.witness()
                self.packet.update(old)

    def test_missing_attestation_or_wrong_journal_refuses(self):
        self.outcome["status"]="no_local_match"
        with self.assertRaises(PermissionError):
            self.witness()
        self.outcome["status"]="reproduced"
        self.rows.pop(PREFIX+self.sid)
        self.rows[self.sid]["action_calls"]=1000
        with self.assertRaises(PermissionError):
            self.witness()

    def test_recall_requires_followup_on_exact_intent(self):
        proof=self.rows[PREFIX+self.sid]
        self.decision.pop("provenance")
        self.outcome.update(action="recall",kind="retrieval",status="records_retrieved_unassessed",attempt=self.intent)
        proof.update(action="recall",decision_sha256=digest(self.decision),outcome_sha256=digest(self.outcome))
        assessment={"kind":"retrieval_assessment","status":"criterion_witnessed_provisional",
                    "attempt":"f"*64,"provenance":{"bound_id":"O2"}}
        self.rows[self.sid]["journal"].append(assessment)
        with self.assertRaises(PermissionError):
            self.witness()
        assessment["attempt"]=self.intent
        self.assertEqual(self.witness().action,"recall")

    def test_live_bracket(self):
        state=iter((True,False))
        with self.assertRaises(PermissionError):
            self.witness(lambda:next(state))
