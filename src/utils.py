import logging
from pathlib import Path
import joblib
import pandas as pd


def setup_logging(log_level=logging.INFO, log_file=None):
    logger = logging.getLogger("forecasting_system")
    if logger.handlers:
        return logger
    logger.setLevel(log_level)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def ensure_parent_directory(file_path):
    path = Path(file_path)
    if not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    return path


def load_excel(path, **kwargs):
    return pd.read_excel(path, **kwargs)


def save_pickle(obj, destination):
    destination = ensure_parent_directory(destination)
    joblib.dump(obj, destination)
    return destination


def load_pickle(path):
    return joblib.load(path)


def save_dataframe(df, destination):
    destination = ensure_parent_directory(destination)
    df.to_csv(destination, index=False)
    return destination
