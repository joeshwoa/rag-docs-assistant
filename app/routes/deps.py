import hmac
from collections.abc import AsyncIterator

from fastapi import Depends, Header, HTTPException, Request
from sqlalchemy.ext.asyncio import AsyncSession

from ..core.container import Container


def get_container(request: Request) -> Container:
    return request.app.state.container


async def get_session(c: Container = Depends(get_container)) -> AsyncIterator[AsyncSession]:
    async with c.sessions() as session:
        yield session


def require_api_key(x_api_key: str | None = Header(default=None), c: Container = Depends(get_container)) -> None:
    keys = c.settings.api_key_set
    if not keys:
        return  # auth disabled (local development)
    if not x_api_key or not any(hmac.compare_digest(x_api_key, k) for k in keys):
        raise HTTPException(401, {"signal": "invalid_api_key", "message": "Missing or wrong X-API-Key header"})
