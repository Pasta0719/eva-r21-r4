"""Match the exact pre-HTTP budget refusal, not a provider or action retry."""
import asyncio

import pytest

from eva.cognition import session
from eva.cognition.design_findings import schema as finding_schema


@pytest.mark.parametrize("was_sent", [False, True])
def test_optional_design_contract_cannot_block_previous_action(monkeypatch, was_sent):
    evidence = {"prior_acquisition":{"scope":"previous_independent_holdout_only"}}
    packet = {"self_structure":{"roles":[{"role":"research"}]},
              "continuation_context":evidence, "sources":[{"id":"S1","text":"bound reference"}]}
    schema = {"required":["action"],"properties":{"action":{"enum":["recall"]},
                                                  "design_finding":finding_schema()}}
    request_rows = []
    last = {"error":"PromptBudgetExceeded","failure_stage":"before_http_context_fit",
            "wire_max_tokens":None,"http_request_started":was_sent,
            "fit_reasons":["protected_input_and_generation_floor_exceed_context"]}

    async def first_or_second(app, row, stage, sent, instructions, contract, **kwargs):
        request_rows.append((sent,instructions,contract))
        kwargs["local_source_check"]()
        assert kwargs["protected"] == ["S1"]
        assert sent["continuation_context"] is evidence and sent["sources"] == packet["sources"]
        if len(request_rows)==1:
            return None,None,{},[last],"prompt_budget_exceeded"
        assert not was_sent and "self_structure" not in sent
        assert "design_finding" not in contract["properties"] and instructions=="ordinary"
        assert kwargs["prior_attempts"]==[last] and last["budget_phase"]=="full_fit"
        return {"action":"recall"},"test",{"sources":{"S1"}},[last,{"status":"decoded"}],None

    monkeypatch.setattr(session,"infer",first_or_second)
    result=asyncio.run(session._infer_reason(None,{"failures":0},packet,"ordinary",schema,
                       ["S1"],{},preview=True,comparing=False,attachment=False,revalidate=lambda:True))
    assert len(request_rows)==(1 if was_sent else 2)
    assert bool(result[-1])==was_sent
