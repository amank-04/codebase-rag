import json
from pathlib import Path
from typing import Any

from qdrant_client.http.models import QueryResponse


def save_output(
    data: QueryResponse | list[tuple[str, Any]],
    file_name: str = "output.json",
):
    serialized: Any

    if isinstance(data, QueryResponse):
        serialized = [
            {
                "id": str(point.id),
                "score": point.score,
                "payload": point.payload,
            }
            for point in data.points
        ]

    else:
        serialized = [
            {
                "text": item[0],
                "meta": item[1],
            }
            for item in data
        ]

    path = Path(file_name)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            serialized,
            f,
            indent=2,
            ensure_ascii=False,
            default=str,
        )
