#!/usr/bin/env python3
"""
Generate video from ROS2 bag image topics.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from rosbags.rosbag2 import Reader
from rosbags.typesys import get_typestore, Stores

# Add parent directory to path for config import
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import ROOT_DIR, VIDEO_DIR


def extract_images_to_video(
    bag_path: str,
    topic: str,
    output_path: str,
    fps: float = 10.0,
    max_frames: int = None,
):
    """Extract images from a rosbag topic and create a video."""

    bag_path = Path(bag_path)
    if not bag_path.exists():
        raise FileNotFoundError(f"Bag path not found: {bag_path}")

    # Create a type store for ROS2 humble
    typestore = get_typestore(Stores.ROS2_HUMBLE)

    frames = []
    frame_count = 0

    print(f"Reading bag: {bag_path}")
    print(f"Topic: {topic}")

    with Reader(bag_path) as reader:
        # List available topics
        print("\nAvailable topics with Image type:")
        for conn in reader.connections:
            if "Image" in conn.msgtype:
                print(f"  - {conn.topic} ({conn.msgtype})")

        # Check if topic exists
        topic_exists = any(conn.topic == topic for conn in reader.connections)
        if not topic_exists:
            print(f"\nWarning: Topic '{topic}' not found in bag!")
            return

        # Read messages
        print(f"\nExtracting frames from {topic}...")
        for conn, timestamp, rawdata in reader.messages():
            if conn.topic == topic:
                msg = typestore.deserialize_cdr(rawdata, conn.msgtype)

                # Convert image message to numpy array
                if msg.encoding == "rgb8":
                    img = np.frombuffer(msg.data, dtype=np.uint8).reshape(
                        msg.height, msg.width, 3
                    )
                    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                elif msg.encoding == "bgr8":
                    img = np.frombuffer(msg.data, dtype=np.uint8).reshape(
                        msg.height, msg.width, 3
                    )
                elif msg.encoding == "bgra8":
                    img = np.frombuffer(msg.data, dtype=np.uint8).reshape(
                        msg.height, msg.width, 4
                    )
                    img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
                elif msg.encoding == "rgba8":
                    img = np.frombuffer(msg.data, dtype=np.uint8).reshape(
                        msg.height, msg.width, 4
                    )
                    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
                elif msg.encoding == "mono8":
                    img = np.frombuffer(msg.data, dtype=np.uint8).reshape(
                        msg.height, msg.width
                    )
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                elif msg.encoding == "16UC1":
                    img = np.frombuffer(msg.data, dtype=np.uint16).reshape(
                        msg.height, msg.width
                    )
                    img = (img / 256).astype(np.uint8)
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                else:
                    print(f"  Unsupported encoding: {msg.encoding}, skipping frame")
                    continue

                frames.append(img)
                frame_count += 1

                if frame_count % 100 == 0:
                    print(f"  Processed {frame_count} frames...")

                if max_frames and frame_count >= max_frames:
                    print(f"  Reached max frames limit: {max_frames}")
                    break

    if not frames:
        print("No frames extracted!")
        return

    print(f"\nTotal frames extracted: {len(frames)}")

    # Create video
    height, width = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    print(f"Writing video to: {output_path}")
    print(f"Resolution: {width}x{height}, FPS: {fps}")

    for frame in frames:
        out.write(frame)

    out.release()
    print(f"Video saved: {output_path}")
    print(f"Duration: {len(frames) / fps:.2f} seconds")


def main():
    parser = argparse.ArgumentParser(description="Convert ROS2 bag images to video")
    parser.add_argument(
        "bag_path",
        type=str,
        help="Path to the rosbag2 directory",
    )
    parser.add_argument(
        "--topic",
        "-t",
        type=str,
        default="/sensing/camera/camera0/image_rect_color_attack",
        help="Image topic to extract (default: /sensing/camera/camera0/image_rect_color_attack)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Output video file path (default: VIDEO_DIR/<bag_name>.mp4)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=10.0,
        help="Output video FPS (default: 10.0)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Maximum number of frames to extract (default: all)",
    )

    args = parser.parse_args()

    # Resolve bag path - if not absolute, look in ROOT_DIR
    bag_path = Path(args.bag_path)
    if not bag_path.is_absolute():
        bag_path = ROOT_DIR / bag_path

    # Auto-generate output path from bag name if not specified
    if args.output is None:
        VIDEO_DIR.mkdir(parents=True, exist_ok=True)
        bag_name = bag_path.name
        output_path = str(VIDEO_DIR / f"{bag_name}.mp4")
    else:
        output_path = args.output

    extract_images_to_video(
        bag_path=str(bag_path),
        topic=args.topic,
        output_path=output_path,
        fps=args.fps,
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    main()

# Usage:
#   python3 rosbag_to_video.py rosbag2_20260128_135832 --fps 10
#   -> Bag:    /home/xinyu/xai_wrap/rosbag2_20260128_135832
#   -> Output: /home/xinyu/xai_wrap/videos/rosbag2_20260128_135832.mp4
#
#   python3 rosbag_to_video.py /path/to/rosbag --fps 10
#   -> Uses absolute path directly