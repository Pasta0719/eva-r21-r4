"""Fixed, profile-free LAMQ transport shared with preview policy."""
import json
import httpx

BACKEND = "preview-lamq-local"
MODEL = "qwen4-35b-a3b"
BASE = "http://127.0.0.1:8000/v1"
TEMPLATE_PATH = "/apply-template"
TOKENIZE_PATH = "/tokenize"
_UTILITY_PATHS = {TEMPLATE_PATH, TOKENIZE_PATH}
_CHAT_FIELDS = {"model", "messages", "max_tokens", "stream", "reasoning_effort",
                "temperature", "response_format", "stream_options"}


def permitted_utility(path, payload):
    # Same narrow data plane as local chat: no tools, images, URL fetch,
    # API keys or path input. The model cannot request these operations.
    if type(payload) is not dict:
        return False
    if path == TOKENIZE_PATH:
        return (set(payload) == {"content", "add_special"}
                and type(payload["content"]) is str and bool(payload["content"])
                and payload["add_special"] is False)
    if path != TEMPLATE_PATH or not payload.keys() <= _CHAT_FIELDS | {"add_generation_prompt"}:
        return False
    if (payload.get("model") != MODEL or payload.get("reasoning_effort", "low") != "low"
            or payload.get("add_generation_prompt", True) is not True
            or type(payload.get("max_tokens")) is not int or not 1 <= payload["max_tokens"] <= 6144):
        return False
    messages = payload.get("messages")
    return (type(messages) is list and 1 <= len(messages) <= 32
            and all(type(m) is dict and set(m) == {"role", "content"}
                    and m["role"] in ("system", "user", "assistant")
                    and type(m["content"]) is str for m in messages))


class _FixedLAMQ(httpx.AsyncBaseTransport):
    def __init__(self, delegate=None, *, token_utilities=False):
        self.token_utilities = token_utilities
        self.delegate = delegate if delegate is not None else httpx.AsyncHTTPTransport(retries=0)

    async def handle_async_request(self, request):
        url = request.url
        if (url.scheme, url.host, url.port) != ("http", "127.0.0.1", 8000) or url.query:
            raise httpx.RequestError("preview model destination refused", request=request)
        if (request.method, url.path) == ("POST", "/v1/chat/completions"):
            try:
                content = await request.aread()
                payload = json.loads(content)
                if len(content) > 1024*1024 or type(payload) is not dict or payload.get("model") != MODEL:
                    raise ValueError
            except (TypeError, ValueError):
                raise httpx.RequestError("preview model selection refused", request=request) from None
        elif request.method == "POST" and self.token_utilities and url.path in _UTILITY_PATHS:
            try:
                content = await request.aread()
                if len(content) > 114688 or not permitted_utility(url.path, json.loads(content)):
                    raise ValueError
            except (ValueError, TypeError, RecursionError):
                raise httpx.RequestError("preview tokenizer operation refused", request=request) from None
        elif (request.method, url.path) != ("GET", "/v1/models"):
            raise httpx.RequestError("preview model operation refused", request=request)
        return await self.delegate.handle_async_request(request)

    async def aclose(self):
        await self.delegate.aclose()

