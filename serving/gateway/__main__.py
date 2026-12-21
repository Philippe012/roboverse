import os

import uvicorn

uvicorn.run(
    "serving.gateway.app:app",
    host=os.environ.get("ROBOVERSE_HOST", "127.0.0.1"),
    port=int(os.environ.get("ROBOVERSE_PORT", "8000")),
)
