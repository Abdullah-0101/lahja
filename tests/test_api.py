"""HTTP behaviour of the FastAPI app (in-process, no server)."""

from __future__ import annotations

import httpx2

from lahja.api.app import app


async def test_web_files_are_revalidated_on_every_load() -> None:
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://lahja.test") as client:
        for path in ("/", "/app.js", "/style.css", "/logo.svg"):
            response = await client.get(path)
            assert response.status_code == 200, path
            assert response.headers["cache-control"] == "no-cache", path
