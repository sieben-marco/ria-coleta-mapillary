import sys
import time
from typing import Any

import pandas as pd
import requests

from .config import (
    BBOX_STEP,
    DATASET_DIR,
    IMAGES_DIR,
    LOCATIONS,
    MAPILLARY_ACCESS_TOKEN,
    METADATA_CSV,
    PLACEHOLDER_TOKENS,
    TARGET_TOTAL_IMAGES,
    MIN_DISTANCE_METERS,
    RANDOM_SEED,
)
from .filtros import atribuir_split_por_sequencia, deduplicar_espacialmente
from .mapillary import baixar_imagem, consultar_celula
from .utils import gerar_grade_bbox


METADATA_COLUMNS = [
    "image_id",
    "filename",
    "location_name",
    "longitude",
    "latitude",
    "compass_angle",
    "sequence_id",
    "captured_at",
    "split",
]


def validar_configuracao() -> None:
    """Validate the collection settings before starting."""
    if MAPILLARY_ACCESS_TOKEN in PLACEHOLDER_TOKENS:
        raise SystemExit(
            "ERRO: MAPILLARY_ACCESS_TOKEN ausente ou inválido. "
            "Configure o token no arquivo .env."
        )

    if not LOCATIONS:
        raise SystemExit(
            "ERRO: nenhuma localidade configurada em LOCATIONS."
        )

    if TARGET_TOTAL_IMAGES <= 0:
        raise SystemExit(
            "ERRO: TARGET_TOTAL_IMAGES precisa ser maior que zero."
        )

    for location in LOCATIONS:
        if not location.get("name") or not location.get("bbox"):
            raise SystemExit(
                "ERRO: cada localidade precisa possuir name e bbox."
            )


def coletar_registros(
    session: requests.Session,
    headers: dict[str, str],
) -> list[dict[str, Any]]:
    """
    Collect Mapillary metadata from every configured location.

    Each record receives the name of the location where it was found.
    """
    todos_registros = []

    for indice_localidade, location in enumerate(LOCATIONS, start=1):
        nome = location["name"]
        bbox = location["bbox"]

        celulas = gerar_grade_bbox(bbox, BBOX_STEP)

        print(
            f"\n=== Localidade {indice_localidade}/{len(LOCATIONS)}: "
            f"{nome} ==="
        )
        print(f"Células para consultar: {len(celulas)}")

        registros_localidade = []

        for indice_celula, celula in enumerate(celulas, start=1):
            print(
                f"[{indice_celula}/{len(celulas)}] "
                f"Consultando célula {celula}..."
            )

            encontrados = consultar_celula(
                session,
                celula,
                headers,
            )

            for registro in encontrados:
                registro["location_name"] = nome

            registros_localidade.extend(encontrados)

            print(
                f"  -> {len(encontrados)} imagens retornadas."
            )

            time.sleep(0.2)

        print(
            f"Total bruto em {nome}: "
            f"{len(registros_localidade)} imagens."
        )

        todos_registros.extend(registros_localidade)

    return todos_registros


def selecionar_registros(
    registros: list[dict[str, Any]],
    quantidade_alvo: int,
    seed: int = RANDOM_SEED,
) -> list[dict[str, Any]]:
    """
    Select a balanced number of images across locations.

    Locations with fewer available images have their unused quota
    redistributed among locations with remaining images.
    """
    if not registros:
        return []

    dataframe = pd.DataFrame(registros)

    contagem_por_localidade = (
        dataframe["location_name"]
        .value_counts()
        .to_dict()
    )

    localidades = [
        location["name"]
        for location in LOCATIONS
    ]

    alocacao = {
        nome: 0
        for nome in localidades
    }

    total_disponivel = len(dataframe)
    quantidade_selecionada = min(
        quantidade_alvo,
        total_disponivel,
    )

    restante = quantidade_selecionada

    # Distribute the target evenly, redistributing unused quotas.
    while restante > 0:
        houve_alocacao = False

        for nome in localidades:
            disponivel = contagem_por_localidade.get(nome, 0)

            if alocacao[nome] >= disponivel:
                continue

            alocacao[nome] += 1
            restante -= 1
            houve_alocacao = True

            if restante == 0:
                break

        if not houve_alocacao:
            break

    registros_selecionados = []

    for indice, nome in enumerate(localidades):
        quantidade = alocacao[nome]

        if quantidade == 0:
            continue

        registros_localidade = dataframe[
            dataframe["location_name"] == nome
        ]

        selecionados = registros_localidade.sample(
            n=quantidade,
            random_state=seed + indice,
        )

        registros_selecionados.extend(
            selecionados.to_dict("records")
        )

    return registros_selecionados


def salvar_csv_vazio() -> None:
    """Create an empty metadata CSV with the expected columns."""
    pd.DataFrame(columns=METADATA_COLUMNS).to_csv(
        METADATA_CSV,
        index=False,
    )


def baixar_registros(
    session: requests.Session,
    registros: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Download selected images and prepare their metadata."""
    mapa_split = atribuir_split_por_sequencia(
        registros,
        seed=RANDOM_SEED,
    )

    linhas_csv = []
    total = len(registros)

    for indice, item in enumerate(registros, start=1):
        filename = f"{item['image_id']}.jpg"
        destino = IMAGES_DIR / filename

        if indice % 25 == 0 or indice == total:
            print(
                f"Baixando imagens: {indice}/{total}..."
            )

        if not baixar_imagem(
            session,
            item["thumb_1024_url"],
            destino,
        ):
            continue

        sequence_id = str(item["sequence_id"])

        linhas_csv.append({
            "image_id": item["image_id"],
            "filename": filename,
            "location_name": item["location_name"],
            "longitude": item["longitude"],
            "latitude": item["latitude"],
            "compass_angle": item["compass_angle"],
            "sequence_id": sequence_id,
            "captured_at": item["captured_at"],
            "split": mapa_split[sequence_id],
        })

    return linhas_csv


def exibir_resumo(dataframe: pd.DataFrame) -> None:
    """Display collection statistics."""
    print("\n=== Resumo da coleta ===")
    print(f"Meta total          : {TARGET_TOTAL_IMAGES}")
    print(f"Imagens baixadas    : {len(dataframe)}")

    if len(dataframe) < TARGET_TOTAL_IMAGES:
        print(
            "  [!] A meta não foi atingida. "
            "Não havia imagens suficientes disponíveis."
        )

    if dataframe.empty:
        return

    print("\nDistribuição por localidade:")

    resumo_localidades = (
        dataframe.groupby("location_name")
        .agg(
            imagens=("image_id", "count"),
            sequencias=("sequence_id", "nunique"),
        )
    )

    resumo_localidades["percentual (%)"] = (
        resumo_localidades["imagens"]
        / len(dataframe)
        * 100
    ).round(1)

    print(resumo_localidades.to_string())

    print("\nDistribuição por split:")

    resumo_split = (
        dataframe.groupby("split")
        .agg(
            imagens=("image_id", "count"),
            sequencias=("sequence_id", "nunique"),
        )
        .reindex(["train", "val", "test"], fill_value=0)
    )

    resumo_split["percentual (%)"] = (
        resumo_split["imagens"]
        / len(dataframe)
        * 100
    ).round(1)

    print(resumo_split.to_string())


def main() -> None:
    validar_configuracao()

    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    headers = {
        "Authorization": f"OAuth {MAPILLARY_ACCESS_TOKEN}"
    }

    print("Iniciando coleta de imagens do Mapillary...")
    print(f"Localidades configuradas: {len(LOCATIONS)}")
    print(f"Meta global de imagens: {TARGET_TOTAL_IMAGES}")

    with requests.Session() as session:
        todos_registros = coletar_registros(
            session,
            headers,
        )

        if not todos_registros:
            print(
                "\nNenhuma imagem encontrada "
                "para os critérios informados."
            )
            salvar_csv_vazio()
            return

        print(
            f"\nTotal bruto coletado: {len(todos_registros)}"
        )

        registros_filtrados = deduplicar_espacialmente(
            todos_registros,
            MIN_DISTANCE_METERS,
        )

        print(
            f"Após deduplicação: {len(registros_filtrados)}"
        )

        registros_selecionados = selecionar_registros(
            registros_filtrados,
            TARGET_TOTAL_IMAGES,
        )

        print(
            f"Imagens selecionadas para download: "
            f"{len(registros_selecionados)}"
        )

        linhas_csv = baixar_registros(
            session,
            registros_selecionados,
        )

    dataframe = pd.DataFrame(
        linhas_csv,
        columns=METADATA_COLUMNS,
    )

    dataframe.to_csv(
        METADATA_CSV,
        index=False,
    )

    print(f"\nMetadados salvos: {METADATA_CSV}")

    exibir_resumo(dataframe)


if __name__ == "__main__":
    main()