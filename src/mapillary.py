import random
import sys
import time
from pathlib import Path
from typing import Any

import requests

from .config import (
    API_LIMIT,
    MAPILLARY_API_URL,
    MAPILLARY_FIELDS,
    START_CAPTURED_AT,
)

MAX_RETRIES = 6
BASE_RETRY_DELAY = 3.0
RETRY_STATUS_CODES = {408, 429, 500, 502, 503, 504}


def _requisitar_com_retry(
    session: requests.Session,
    url: str,
    headers: dict[str, str] | None = None,
    params: dict[str, str | int] | None = None,
    timeout: float = 30.0,
    max_retries: int = MAX_RETRIES,
) -> requests.Response:
    """Execute a GET request with exponential backoff and jitter for transient errors."""
    last_exc: Exception | None = None

    for tentativa in range(1, max_retries + 1):
        try:
            response = session.get(
                url,
                headers=headers,
                params=params,
                timeout=timeout,
            )

            if response.status_code in RETRY_STATUS_CODES:
                raise requests.HTTPError(
                    f"HTTP {response.status_code} temporário",
                    response=response,
                )

            response.raise_for_status()
            return response

        except requests.RequestException as exc:
            last_exc = exc
            is_retryable = isinstance(
                exc,
                (requests.Timeout, requests.ConnectionError),
            ) or (
                isinstance(exc, requests.HTTPError)
                and exc.response is not None
                and exc.response.status_code in RETRY_STATUS_CODES
            )

            if not is_retryable or tentativa == max_retries:
                raise

            jitter = random.uniform(0.2, 1.5)
            espera = BASE_RETRY_DELAY * (2 ** (tentativa - 1)) + jitter
            print(
                f"  [!] Tentativa {tentativa}/{max_retries} falhou "
                f"({exc}). Tentando novamente em {espera:.1f}s...",
                file=sys.stderr,
            )
            time.sleep(espera)

    raise RuntimeError(f"Falha inesperada na requisição para {url}") from last_exc


def consultar_celula(
    session: requests.Session,
    celula: tuple[float, float, float, float],
    headers: dict[str, str],
) -> list[dict[str, Any]]:
    """
    Query Mapillary images for a geographic cell.

    Automatically follows pagination until no additional pages are available.
    If a cell or pagination page still fails after retries, logs a warning and
    returns partial/empty results without aborting the whole collection.
    """
    if not MAPILLARY_API_URL:
        raise RuntimeError(
            "MAPILLARY_API_URL não configurada. "
            "Verifique a variável no arquivo .env."
        )

    min_lon, min_lat, max_lon, max_lat = celula
    bbox_str = f"{min_lon},{min_lat},{max_lon},{max_lat}"

    params: dict[str, str | int] | None = {
        "bbox": bbox_str,
        "fields": MAPILLARY_FIELDS,
        "is_pano": "false",
        "start_captured_at": START_CAPTURED_AT,
        "limit": API_LIMIT,
    }

    url: str | None = MAPILLARY_API_URL
    registros: list[dict[str, Any]] = []
    urls_visitadas: set[str] = set()

    while url:
        if url in urls_visitadas:
            print(
                f"  [!] Paginação repetida detectada para {bbox_str}.",
                file=sys.stderr,
            )
            break

        urls_visitadas.add(url)

        try:
            response = _requisitar_com_retry(
                session=session,
                url=url,
                headers=headers,
                params=params,
                timeout=30.0,
            )
            payload = response.json()

        except (requests.RequestException, ValueError) as exc:
            print(
                f"  [!] Falha persistente na célula {bbox_str}: {exc}. "
                "Seguindo para a próxima consulta...",
                file=sys.stderr,
            )
            break

        for item in payload.get("data", []):
            if item.get("is_pano") is True:
                continue

            image_id = str(item.get("id", "")).strip()
            thumb_url = item.get("thumb_1024_url")
            coordinates = (
                item.get("computed_geometry", {}).get("coordinates", [])
            )

            if not image_id or not thumb_url or len(coordinates) != 2:
                continue

            try:
                longitude = float(coordinates[0])
                latitude = float(coordinates[1])
            except (TypeError, ValueError):
                continue

            registros.append({
                "image_id": image_id,
                "thumb_1024_url": str(thumb_url),
                "longitude": longitude,
                "latitude": latitude,
                "compass_angle": item.get("computed_compass_angle"),
                "sequence_id": str(item.get("sequence") or "sem_sequencia"),
                "captured_at": item.get("captured_at", 0),
            })

        url = payload.get("paging", {}).get("next")
        params = None

    return registros


def baixar_imagem(
    session: requests.Session,
    url: str,
    destino: Path,
) -> bool:
    """Download an image, preserving existing non-empty files."""
    if destino.is_file() and destino.stat().st_size > 0:
        return True

    try:
        response = _requisitar_com_retry(
            session=session,
            url=url,
            headers=None,
            params=None,
            timeout=30.0,
        )

        if not response.content:
            print(
                f"  [!] Download vazio: {destino.name}",
                file=sys.stderr,
            )
            return False

        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_bytes(response.content)

        return True

    except requests.RequestException as exc:
        print(
            f"  [!] Falha ao baixar {destino.name}: {exc}",
            file=sys.stderr,
        )
        return False