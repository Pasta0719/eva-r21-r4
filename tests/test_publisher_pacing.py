import asyncio
import pytest
from eva.research import browser_web as web

URL="https://publisher.example.org/doi/article"

@pytest.mark.parametrize("rules,budget,result,wait",[
    ("Crawl-delay: 10",0,"web_robots_pacing",None),
    ("Crawl-delay: 10",180,"body",10),
    ("Crawl-delay: 10.5",180,"body",11),
    ("Crawl-delay: 10\nRequest-rate: 4/60",180,"body",60),
    ("Crawl-delay: 181",180,"web_robots_pacing_over_budget",None),
    ("Request-rate: 2/10m",180,"web_robots_pacing_unsupported",None),
    ("Disallow: /doi/\nCrawl-delay: 5",180,"web_robots_disallowed",None),
    ("Crawl-delay: 50",180,"public_research_revoked",50),
    ("Request-rate: 2/3",180,"web_access_restricted",3),
    ("Crawl-delay: 0",180,"body",None),
])
def test_publisher_pacing_respects_existing_stops(monkeypatch,rules,budget,result,wait):
    sequence=[]
    permitted=True

    async def test():
        reader=web.Reader(lambda:permitted)
        async def request(url,types,**kwargs):
            sequence.append(("request",url))
            if url.endswith("/robots.txt"):
                return "User-agent: *\n"+rules
            if result=="web_access_restricted":
                raise web.WebStopped(result)
            return "body"
        async def sleep(delay):
            nonlocal permitted
            sequence.append(("wait",delay))
            if result=="public_research_revoked":
                permitted=False
        monkeypatch.setattr(reader,"get",request)
        monkeypatch.setattr(web.asyncio,"sleep",sleep)
        try:
            if result=="body":
                assert await reader.document(URL,max_pacing_wait=budget)==result
            else:
                with pytest.raises((web.WebStopped,PermissionError),match=result):
                    await reader.document(URL,max_pacing_wait=budget)
        finally:
            await reader.http.aclose()
    asyncio.run(test())
    expected=[("request","https://publisher.example.org/robots.txt")]
    if wait: expected.append(("wait",wait))
    if result in {"body","web_access_restricted"}: expected.append(("request",URL))
    assert sequence==expected
