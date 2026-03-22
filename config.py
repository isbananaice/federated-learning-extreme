from pathlib import Path
from datetime import datetime

# Global experiment settings
NUM_PARTITIONS = 10
BATCH_SIZE = 64
LOCAL_EPOCHS = 1
LR = 0.001
NUM_ROUNDS = 3
FRACTION_EVALUATE = 0.5

# Data partition settings

DATA_DISTRIBUTION = "iid"
#DATA_DISTRIBUTION = "dirichlet"
#DATA_DISTRIBUTION = "label"
DIRICHLET_ALPHA = 0.005
DATA_SEED = 42

# Runtime settings
CLIENT_NUM_CPUS = 2
CLIENT_NUM_GPUS_IF_AVAILABLE = 1.0

# Draw settings
DRAW_SAVE_DIR = "draws"
DRAW_SAVE_NAME = "client_distribution.png"
DRAW_SHOW_PLOT = True
DRAW_FIGSIZE = (8.28, 4.49)
PLOT_OUTPUT_ROOT_DIR = "draws"


def get_draw_output_path() -> Path:
    return Path(DRAW_SAVE_DIR) / DRAW_SAVE_NAME


def create_run_plot_output_dir() -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(PLOT_OUTPUT_ROOT_DIR) / f"run_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def validate_config() -> None:
    if DATA_DISTRIBUTION not in {"iid", "dirichlet", "label"}:
        raise ValueError("DATA_DISTRIBUTION must be one of: iid, dirichlet, label")
    if DIRICHLET_ALPHA <= 0:
        raise ValueError("DIRICHLET_ALPHA must be > 0")
    if NUM_PARTITIONS <= 0:
        raise ValueError("NUM_PARTITIONS must be > 0")
    if BATCH_SIZE <= 0:
        raise ValueError("BATCH_SIZE must be > 0")
