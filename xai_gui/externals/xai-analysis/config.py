"""Shared configuration for XAI analysis tools."""
from pathlib import Path

ROOT_DIR = Path.home()
PROJECT_DIR = Path(__file__).parent

# CONTAINER
ROSBAG_DIR = ROOT_DIR / "rosbags"
LOGS_DIR = ROOT_DIR / "logs"
MODEL_PATH = str(PROJECT_DIR / "models/unified_yolov11.pt")

# HOST
VIDEO_DIR = ROOT_DIR / "videos"
XAI_OUTPUT_DIR = ROOT_DIR / "xai_videos"
