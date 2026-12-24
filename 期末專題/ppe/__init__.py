"""Personal protective equipment recognition project."""
import os
from pathlib import Path

# Keep application caches within the project for portability.
os.environ.setdefault('YOLO_CONFIG_DIR',str(Path(__file__).resolve().parents[1]/'.runtime/ultralytics'))
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[1]/'.runtime/matplotlib'))
Path(os.environ['YOLO_CONFIG_DIR']).mkdir(parents=True,exist_ok=True)
Path(os.environ['MPLCONFIGDIR']).mkdir(parents=True,exist_ok=True)
