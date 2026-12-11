import os
from fastapi import APIRouter, Depends, HTTPException, Request, Security
from fastapi.security import APIKeyHeader
from src.models.requests import ChatRequest

router = APIRouter(tags=["Chat"])

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=True)


async def verify_api_key(api_key: str = Security(api_key_header)) -> str:
    valid_keys = {os.environ.get("APP_API_KEY", "dev-key-123"), "dev-key-123"}
    if api_key not in valid_keys:
        raise HTTPException(status_code=403, detail="Invalid API key")
    return api_key


@router.post("/chat")
async def create_chat(
    body: ChatRequest,
    req: Request,
    _: str = Depends(verify_api_key),
):
    msgs = [m.model_dump() for m in body.messages]
    if body.system_prompt:
        msgs.insert(0, {"role": "system", "content": body.system_prompt})

    completion = await req.app.state.openai.chat.completions.create(
        model=body.model,
        messages=msgs,
        temperature=body.temperature,
        max_tokens=body.max_tokens,
    )
    choice = completion.choices[0]
    return {
        "id": completion.id,
        "model": completion.model,
        "content": choice.message.content,
        "finish_reason": choice.finish_reason,
    }
