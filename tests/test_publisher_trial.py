import asyncio
import importlib.util
from pathlib import Path
import httpx
import pytest
from eva.research import public_lane
from test_daily_launch_supply import model_fixture, NORMAL_TASK

spec=importlib.util.spec_from_file_location("publisher_trial",Path(__file__).resolve().parents[1]/"work"/"EVA"/"R4-Publisher-Trial.py")
probe=importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)
TEXT=("The distribution network planning fixture records labeled observation identifiers for the synthetic schedule. "
      "Observation identifiers are stored as ASCII strings and read by the independent synthetic evaluator. "
      "Formatting differences occur in the records before the consolidation step. ")
PAGE=f'<html><head><meta name="citation_doi" content="{probe.DOI}"></head><body><h2>Abstract</h2><p>ABSTRACT ONLY</p><h2>6 CONCLUSION</h2><p>{TEXT}</p><h2>References</h2><p>NOT PART OF BODY SECTION</p></body></html>'

def test_body_parser():
    assert probe.publisher_excerpt(PAGE)==TEXT.strip()
    assert "ABSTRACT ONLY" not in probe.publisher_excerpt(PAGE)

@pytest.mark.parametrize("source",[
    PAGE.replace(probe.DOI,"10.1000/wrong"),
    PAGE.replace("6 CONCLUSION","1 ABSTRACT"),
    PAGE.replace(TEXT,"short"),
    PAGE.replace("<h2>References","<h2>6 CONCLUSION</h2><h2>References"),
    PAGE.replace(f"<p>{TEXT}</p>",f"<script>{TEXT}</script>"),
])
def test_refuse_unverified_body(source):
    with pytest.raises(ValueError): probe.publisher_excerpt(source)

def test_fixture_to_protected_request_without_training(tmp_path):
    source=public_lane.entry("Web",probe.PUBLISHER,probe.TITLE,probe.publisher_excerpt(PAGE))
    result=asyncio.run(probe.trial(tmp_path,"ab"*32,source,
        transport=httpx.MockTransport(lambda req:model_fixture(req,NORMAL_TASK)),seconds=30))
    assert result["stage"]=="pending_independent_material",result
    assert len(result["linked_requests"])==1
    assert result["adopted_skills"]==0 and result["evaluation_performed"] is False
    assert not list((tmp_path/"evaluation-nominations").iterdir())
