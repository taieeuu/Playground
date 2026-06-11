import os
import httpx
from fastapi import FastAPI, HTTPException

app = FastAPI()
INSTANCE_ID = os.getenv("INSTANCE_ID", "unknown")


@app.get("/ip")
async def get_ip():
    proxy = os.getenv("HTTPS_PROXY") or os.getenv("HTTP_PROXY")
    try:
        async with httpx.AsyncClient(proxy=proxy, timeout=10) as client:
            resp = await client.get("https://api.ipify.org?format=json")
            resp.raise_for_status()
            return {**resp.json(), "instance": INSTANCE_ID}
    except httpx.RequestError as e:
        raise HTTPException(status_code=502, detail=str(e))
