from __future__ import annotations

import uvicorn

from orchestrator.api.app import create_app
from orchestrator.config import get_settings


def main() -> None:
    settings = get_settings()
    uvicorn.run(
        create_app(settings),
        host="0.0.0.0",  # noqa: S104 - intentional container-friendly bind
        port=8000,
        log_level=settings.log_level.lower(),
    )


if __name__ == "__main__":
    main()
