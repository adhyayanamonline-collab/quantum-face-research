import os
import sys
import yaml

APP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKSPACE_ROOT = os.path.dirname(APP_ROOT)

# Ensure parent workspace (Face_DB2.py, facenet_cnn.py) is importable
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)


def load_config(config_path=None):
    """Load YAML configuration from config.yaml."""
    path = config_path or os.path.join(APP_ROOT, "config.yaml")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(rel_or_abs_path):
    """Resolve a path relative to face_recognition_app/."""
    if os.path.isabs(rel_or_abs_path):
        return rel_or_abs_path
    return os.path.normpath(os.path.join(APP_ROOT, rel_or_abs_path))
