"""同一个 FastAPI 进程提供网页和已有接口。"""

from pathlib import Path

from fastapi.responses import FileResponse

from finrag_api import app


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(
        Path(__file__).parent / "web" / "finrag.html",
        headers={"Cache-Control": "no-store"},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8010)
