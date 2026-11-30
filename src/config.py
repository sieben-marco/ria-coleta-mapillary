from pathlib import Path
import os

from dotenv import load_dotenv

PROJECT_ROOT = Path.cwd()
load_dotenv(PROJECT_ROOT / ".env")

MAPILLARY_ACCESS_TOKEN = os.getenv("MAPILLARY_ACCESS_TOKEN", "").strip()
MAPILLARY_API_URL = os.getenv("MAPILLARY_API_URL", "").strip()
PLACEHOLDER_TOKENS = {"", "MLY|seu_token_aqui", "seu_token_aqui"}

# Locations to collect images from.
# BBOX format: [min_lon, min_lat, max_lon, max_lat].

LOCATIONS = [
    {
        "name": "canoas",
        "bbox": [-51.17801, -30.03878, -51.09904, -30.00185],
    },
    {
        "name": "jardim_itu_sabara",
        "bbox": [-51.16260, -30.03336, -51.11454, -30.00720],
    },
    {
        "name": "sao-geraldo",
        "bbox": [-51.22650, -30.02258, -51.17844, -29.99642],
    },
    {
        "name": "moinhos_vento_independencia",
        "bbox": [-51.21524, -30.03000, -51.19120, -30.01692],
    },
    {
        "name": "passo_das_pedras",
        "bbox": [-51.15093, -30.03488, -51.10286, -30.00872],
    },
    {
        "name": "vila_ipiranga",
        "bbox": [-51.17595, -30.03169, -51.12788, -30.00553],        
    }
]

BBOX_STEP = 0.008

# Global image collection limit across all locations.
TARGET_TOTAL_IMAGES = 1500

# Maximum number of results returned per Mapillary API request.
API_LIMIT = 200

# Target number of images per location.
# The global target is divided equally among configured locations.
TARGET_IMAGES_PER_LOCATION = (
    TARGET_TOTAL_IMAGES // len(LOCATIONS)
)


MAPILLARY_FIELDS = (
    "id,thumb_1024_url,computed_geometry,computed_compass_angle,"
    "captured_at,sequence,is_pano"
)
START_CAPTURED_AT = "2023-01-01T00:00:00Z"

MIN_DISTANCE_METERS = 15.0
RANDOM_SEED = 42

# Dataset directories.
DATASET_DIR = PROJECT_ROOT / "dataset_poa_mapillary"
IMAGES_DIR = DATASET_DIR / "images"

# Image classification directories.
POSTES_COM_ARVORES_PROXIMAS_DIR = (
    DATASET_DIR / "postes_com_arvores_proximas"
)
POSTES_SEM_ARVORES_PROXIMAS_DIR = (
    DATASET_DIR / "postes_sem_arvores_proximas"
)

METADATA_CSV = DATASET_DIR / "metadados_poa.csv"
METADATA_TRIAGE_CSV = DATASET_DIR / "metadados_triagem.csv"

# Model configuration.
MODEL_WEIGHTS = PROJECT_ROOT / "yolov8s-worldv2.pt"

POLE_CLASSES = [
    "utility pole",
    "electricity pole",
    "light pole",
]

TREE_CLASSES = [
    "tree",
]

TREE_POLE_PROXIMITY_RATIO = 0.5

TARGET_CLASSES = POLE_CLASSES + TREE_CLASSES

CONF_THRESHOLD = 0.18
IMAGE_SIZE = 640
MIN_NORMALIZED_HEIGHT = 0.15

CLIP_VIT_B32_SHA256 = (
    "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
)
CLIP_VIT_B32_URL = (
    f"https://openaipublic.azureedge.net/clip/models/"
    f"{CLIP_VIT_B32_SHA256}/ViT-B-32.pt"
)