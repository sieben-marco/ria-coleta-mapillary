import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ultralytics import YOLOE

from .config import (
    CONF_THRESHOLD,
    IMAGE_SIZE,
    IMAGES_DIR,
    METADATA_CSV,
    METADATA_TRIAGE_CSV,
    MIN_NORMALIZED_HEIGHT,
    MODEL_WEIGHTS,
    POLE_CLASSES,
    POSTES_COM_ARVORES_PROXIMAS_DIR,
    POSTES_SEM_ARVORES_PROXIMAS_DIR,
    TARGET_CLASSES,
    TREE_CLASSES,
    TREE_POLE_PROXIMITY_RATIO,
)


def detectar_dispositivo() -> str:
    """Select MPS, CUDA, or CPU based on availability."""
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"

    if torch.cuda.is_available():
        return "cuda"

    return "cpu"


def distancia_entre_caixas(
    caixa_a: list[float],
    caixa_b: list[float],
) -> float:
    """
    Calculate the minimum Euclidean distance between two bounding boxes.

    Returns zero when the boxes overlap.
    """
    ax1, ay1, ax2, ay2 = caixa_a
    bx1, by1, bx2, by2 = caixa_b

    distancia_x = max(
        0.0,
        ax1 - bx2,
        bx1 - ax2,
    )

    distancia_y = max(
        0.0,
        ay1 - by2,
        by1 - ay2,
    )

    return (distancia_x**2 + distancia_y**2) ** 0.5


def distancia_entre_poligonos(
    poligono_a: np.ndarray,
    poligono_b: np.ndarray,
    passo_amostragem: int = 4,
) -> float:
    """
    Calculate approximate minimum Euclidean distance between two polygons.

    Subsamples vertices to keep runtime fast across hundreds of images.
    """
    if poligono_a.size == 0 or poligono_b.size == 0:
        return float("inf")

    pts_a = poligono_a[::passo_amostragem]
    pts_b = poligono_b[::passo_amostragem]

    if len(pts_a) == 0:
        pts_a = poligono_a[:1]
    if len(pts_b) == 0:
        pts_b = poligono_b[:1]

    min_dist_sq = float("inf")
    tamanho_bloco = 256

    for inicio in range(0, len(pts_a), tamanho_bloco):
        bloco_a = pts_a[inicio : inicio + tamanho_bloco]
        diff = bloco_a[:, None, :] - pts_b[None, :, :]
        dist_sq = np.sum(diff * diff, axis=-1)
        menor_bloco = float(np.min(dist_sq))
        if menor_bloco < min_dist_sq:
            min_dist_sq = menor_bloco

    return float(np.sqrt(min_dist_sq))


def distancia_entre_instancias(
    instancia_poste: dict[str, object],
    instancia_arvore: dict[str, object],
) -> float:
    """Compute distance using segmentation masks when available, else boxes."""
    mascara_poste = instancia_poste.get("mask")
    mascara_arvore = instancia_arvore.get("mask")

    if isinstance(mascara_poste, np.ndarray) and isinstance(
        mascara_arvore, np.ndarray
    ):
        if len(mascara_poste) >= 3 and len(mascara_arvore) >= 3:
            return distancia_entre_poligonos(mascara_poste, mascara_arvore)

    caixa_poste = instancia_poste["bbox"]
    caixa_arvore = instancia_arvore["bbox"]
    assert isinstance(caixa_poste, list) and isinstance(caixa_arvore, list)
    return distancia_entre_caixas(caixa_poste, caixa_arvore)


def imagem_possui_poste_valido(
    model: YOLOE,
    caminho_imagem: Path,
    device: str,
) -> tuple[bool, bool]:
    """
    Segment valid poles and trees in an image and check proximity.

    Returns:
        (has_valid_pole, has_nearby_tree)
    """
    resultados = model.predict(
        source=str(caminho_imagem),
        conf=CONF_THRESHOLD,
        imgsz=IMAGE_SIZE,
        device=device,
        verbose=False,
    )

    instancias_postes: list[dict[str, object]] = []
    instancias_arvores: list[dict[str, object]] = []
    classes_arvore = set(TREE_CLASSES) if TREE_CLASSES else {"tree"}

    for resultado in resultados:
        if resultado.boxes is None or len(resultado.boxes) == 0:
            continue

        poligonos = (
            resultado.masks.xy
            if getattr(resultado, "masks", None) is not None
            and resultado.masks is not None
            and resultado.masks.xy is not None
            else None
        )

        for idx, caixa in enumerate(resultado.boxes):
            class_id = int(caixa.cls.item())
            class_name = resultado.names[class_id]

            xyxy = [
                float(value)
                for value in caixa.xyxy[0].tolist()
            ]

            altura_normalizada = float(
                caixa.xywhn[0][3].item()
            )

            mascara_xy = (
                poligonos[idx]
                if poligonos is not None and idx < len(poligonos)
                else None
            )

            if class_name in POLE_CLASSES:
                if altura_normalizada >= MIN_NORMALIZED_HEIGHT:
                    instancias_postes.append({
                        "bbox": xyxy,
                        "mask": mascara_xy,
                    })

            elif class_name in classes_arvore:
                instancias_arvores.append({
                    "bbox": xyxy,
                    "mask": mascara_xy,
                })

    if not instancias_postes:
        return False, False

    if not instancias_arvores:
        return True, False

    for poste in instancias_postes:
        caixa_poste = poste["bbox"]
        assert isinstance(caixa_poste, list)
        altura_poste = caixa_poste[3] - caixa_poste[1]

        if altura_poste <= 0:
            continue

        distancia_maxima = (
            altura_poste * TREE_POLE_PROXIMITY_RATIO
        )

        for arvore in instancias_arvores:
            distancia = distancia_entre_instancias(poste, arvore)

            if distancia <= distancia_maxima:
                return True, True

    return True, False


def main() -> None:
    if not METADATA_CSV.is_file():
        raise SystemExit(
            f"ERRO: metadados não encontrados em {METADATA_CSV}. "
            "Execute a coleta primeiro."
        )

    if "world" in MODEL_WEIGHTS.name.lower():
        raise SystemExit(
            f"ERRO: {MODEL_WEIGHTS.name} é um peso do YOLO-World, não do YOLOE. "
            "Atualize MODEL_WEIGHTS no config.py para um peso YOLOE (ex.: yoloe-11s-seg.pt)."
        )

    POSTES_COM_ARVORES_PROXIMAS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    POSTES_SEM_ARVORES_PROXIMAS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = detectar_dispositivo()
    print(f"Dispositivo de inferência: {device}")

    print(f"Carregando modelo YOLOE {MODEL_WEIGHTS.name}...")
    model = YOLOE(str(MODEL_WEIGHTS))

    try:
        text_pe = model.get_text_pe(TARGET_CLASSES)
        model.set_classes(TARGET_CLASSES, text_pe)
    except AssertionError as exc:
        raise SystemExit(
            "ERRO: o modelo carregado não suporta text prompt com set_classes(). "
            "Use um checkpoint de segmentação YOLOE com prompt (ex.: yoloe-11s-seg.pt, sem '-pf')."
        ) from exc

    dataframe = pd.read_csv(METADATA_CSV)

    if dataframe.empty:
        print("O CSV está vazio. Nenhuma imagem para triar.")

        dataframe.assign(
            triage_class=pd.Series(dtype="object")
        ).to_csv(METADATA_TRIAGE_CSV, index=False)

        return

    registros_triagem = []

    com_arvores = 0
    sem_arvores = 0
    sem_postes = 0
    imagens_ausentes = 0

    total = len(dataframe)

    for progresso, (_, row) in enumerate(
        dataframe.iterrows(),
        start=1,
    ):
        filename = str(row["filename"])
        origem = IMAGES_DIR / filename

        if not origem.is_file():
            print(
                f"  [!] Imagem ausente, ignorando: {origem}",
                file=sys.stderr,
            )
            imagens_ausentes += 1
            continue

        possui_poste, possui_arvore_proxima = (
            imagem_possui_poste_valido(
                model,
                origem,
                device,
            )
        )

        if not possui_poste:
            sem_postes += 1
            continue

        registro = row.to_dict()

        if possui_arvore_proxima:
            destino = (
                POSTES_COM_ARVORES_PROXIMAS_DIR / filename
            )
            classe = "postes_com_arvores_proximas"
            com_arvores += 1

        else:
            destino = (
                POSTES_SEM_ARVORES_PROXIMAS_DIR / filename
            )
            classe = "postes_sem_arvores_proximas"
            sem_arvores += 1

        shutil.copy2(origem, destino)

        registro["triage_class"] = classe
        registros_triagem.append(registro)

        if progresso % 25 == 0 or progresso == total:
            print(
                f"Processadas: {progresso}/{total} | "
                f"Com árvores próximas: {com_arvores} | "
                f"Sem árvores próximas: {sem_arvores} | "
                f"Sem postes: {sem_postes}"
            )

    dataframe_triagem = pd.DataFrame(
        registros_triagem,
        columns=list(dataframe.columns) + ["triage_class"],
    )

    dataframe_triagem.to_csv(
        METADATA_TRIAGE_CSV,
        index=False,
    )

    print("\n=== Resumo da triagem YOLOE ===")
    print(f"Total de imagens       : {total}")
    print(f"Imagens com postes     : {com_arvores + sem_arvores}")
    print(f"Com árvores próximas   : {com_arvores}")
    print(f"Sem árvores próximas   : {sem_arvores}")
    print(f"Sem postes detectados  : {sem_postes}")
    print(f"Imagens ausentes       : {imagens_ausentes}")
    print(
        f"Com árvores próximas  -> "
        f"{POSTES_COM_ARVORES_PROXIMAS_DIR}"
    )
    print(
        f"Sem árvores próximas  -> "
        f"{POSTES_SEM_ARVORES_PROXIMAS_DIR}"
    )
    print(f"Metadados              : {METADATA_TRIAGE_CSV}")

    if not dataframe_triagem.empty and "split" in dataframe_triagem.columns:
        print("\nDistribuição por split:")
        print(
            dataframe_triagem["split"]
            .value_counts()
            .to_string()
        )


if __name__ == "__main__":
    main()