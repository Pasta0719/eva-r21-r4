from contextlib import nullcontext
import json
from types import SimpleNamespace
import unittest
from eva.kernel import digest


from eva.cognition import cold_action_witness as w
from eva.intelligence import prompt_budget as p


class RuntimeEvidence(unittest.TestCase):
    def setup_witness(self,packet):
        self.view={"kind":"matched_research_comparison","status":"example"}
        self.sid="cognition-session:"+"3"*64
        self.intent="2"*64
        self.key=w.PREFIX+self.sid
        self.rows={
          "session_input:"+self.sid+":1":{"input_audit":{"wire_attempts":[packet]}}}
        self.row={"id":self.sid,"reason_calls":1,"seed":{"table":"outcome_research",
                  "matched_request":"1"*64,"event_id":"local-event"},
                  "journal":[{"kind":"interpretation"}]}
        self.store=SimpleNamespace(get=lambda _,k,d=None:self.rows.get(k,d),
                       put=lambda _,k,value:self.rows.__setitem__(k,value),
                       local_experience=nullcontext)
        return w.stage(self.store,self.row,action="recall",intent=self.intent,comparison=self.view)

    def packet(self):
        return {"wire_matched_projection_sha256":digest({"kind":"matched_research_comparison","status":"example"}),
                "http_request_started":True,"http_response_received":True,"status":"decoded","budget_phase":"complete"}

    def test_exact_transport_and_same_outcome_intent(self):
        proof=self.setup_witness(self.packet())
        self.assertIsNotNone(proof)
        pending={"intent":self.intent,"cold_action_witness":proof}
        self.row["journal"].append({"kind":"retrieval","status":"records_retrieved_unassessed","action":"recall"})
        self.row["completed_intents"]=["0"*64]
        w.seal(self.store,self.row,pending,"retrieval","records_retrieved_unassessed")
        self.assertNotIn(self.key,self.rows)
        self.row["completed_intents"].append(self.intent)
        w.seal(self.store,self.row,pending,"retrieval","records_retrieved_unassessed")
        self.assertIn(self.key,self.rows)
        self.assertEqual(self.rows[self.key]["outcome_sha256"],digest(self.row["journal"][-1]))

    def test_unsent_or_select_is_not_staged(self):
        for change in ({"http_request_started":False},{"http_response_received":False},
                       {"budget_phase":"select"},{"wire_matched_projection_sha256":None}):
            self.assertIsNone(self.setup_witness({**self.packet(),**change}))

    def test_actual_pruned_payload_digest(self):
        def metrics(limit):
            view={"kind":"matched_research_comparison","status":"test","test":"w"*2000}
            req=SimpleNamespace(messages=[{"role":"user","content":json.dumps(
                       {"continuation_context":{"matched_comparison":view}})}],
                       context={},token_budget=30,context_length=limit,extra_prompt_guard=0,
                       packet=p.Packet(("continuation_context",)),budget_feedback=None,
                       optional_context=(),response_schema=None)
            render=lambda messages,_:("/test",{"messages":messages})
            _,body,result,_=p.pack(req,render)
            matched=(json.loads(body["messages"][-1]["content"]).get("continuation_context")
                     or {}).get("matched_comparison")
            return matched,result["wire_matched_projection_sha256"]
        value,sha=metrics(9000)
        self.assertIsNotNone(value)
        self.assertEqual(sha,digest(value))
        self.assertEqual(metrics(600),(None,None))
