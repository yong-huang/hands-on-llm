import json
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, JSONResponse
app = FastAPI()
TC1 = '{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\\"ci"}}'
TC2 = '{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"ty\\": \\"北京\\"}"}}'
@app.get("/health")
async def health(): return {"status": "ok"}
@app.post("/v1/chat/completions")
async def chat(request: Request):
    payload = await request.json()
    if payload.get("stream"):
        async def sse():
            for tc in (TC1, TC2):
                chunk = {"id":"c1","object":"chat.completion.chunk","model":"mock",
                         "choices":[{"index":0,"delta":{"tool_calls":[json.loads(tc)]},"finish_reason":None}]}
                yield f"data: {json.dumps(chunk)}\n\n".encode()
            fin = {"id":"c1","object":"chat.completion.chunk","model":"mock",
                   "choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}
            yield f"data: {json.dumps(fin)}\n\n".encode()
            yield b"data: [DONE]\n\n"
        return StreamingResponse(sse(), media_type="text/event-stream")
    return JSONResponse({"id":"c1","object":"chat.completion","created":0,"model":"mock",
        "choices":[{"index":0,"message":{"role":"assistant","content":None,
        "tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":'{"city": "北京"}'}}]},"finish_reason":"tool_calls"}]})
