from contextlib import contextmanager
import time

import cv2
import numpy as np

from .client_utils import log

USE_REALSENSE = False

try:
    import pyrealsense2 as rs
    USE_REALSENSE = True
    log("info", "Using RealSense")
except ImportError:
    log("info", "Using OpenCV")


@contextmanager
def video_capture_cv2(camera_id=0):
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        raise RuntimeError("Failed to open camera")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    yield cap
    cap.release()


@contextmanager
def video_capture_realsense():
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    pipeline.start(config)
    yield pipeline
    pipeline.stop()


def capture_image_cv2() -> bytes:
    with video_capture_cv2() as cap:
        for _ in range(15):
            cap.read()
        ret, frame = cap.read()
        if not ret:
            raise RuntimeError("Failed to read frame")
        _, jpeg_frame = cv2.imencode('.jpg', frame)
        return jpeg_frame.tobytes()


def capture_image_realsense() -> bytes:
    with video_capture_realsense() as pipeline:
        for _ in range(15):
            pipeline.wait_for_frames()
        frames = pipeline.wait_for_frames()
        frame = frames.get_color_frame()
        if not frame:
            raise RuntimeError("Failed to read frame")
        frame = np.asanyarray(frame.get_data())
        _, jpeg_frame = cv2.imencode('.jpg', frame)
        return jpeg_frame.tobytes()


def capture_video_cv2(fps: int, duration: float) -> list[bytes]:
    frames = []
    total_frames = int(fps * duration)
    frame_interval = 1.0 / fps

    with video_capture_cv2() as cap:
        start_time = time.time()
        i = 1 # skip first frames
        while len(frames) < total_frames:
            ret, frame = cap.read()
            if not ret:
                raise RuntimeError(f"Failed to read frame")
            current_time = time.time()
            if current_time - start_time >= frame_interval * i:
                _, jpeg_frame = cv2.imencode('.jpg', frame)
                frames.append(jpeg_frame.tobytes())
                i += 1
    return frames


def capture_video_realsense(fps: int, duration: float) -> list[bytes]:
    frames = []
    total_frames = int(fps * duration)
    frame_interval = 1.0 / fps

    with video_capture_realsense() as pipeline:
        start_time = time.time()
        i = 1 # skip first frames
        while len(frames) < total_frames:
            frames_data = pipeline.wait_for_frames()
            frame = frames_data.get_color_frame()
            if not frame:
                raise RuntimeError(f"Failed to read frame")
            current_time = time.time()
            if current_time - start_time >= frame_interval * i:
                frame_array = np.asanyarray(frame.get_data())
                _, jpeg_frame = cv2.imencode('.jpg', frame_array)
                frames.append(jpeg_frame.tobytes())
                i += 1
    return frames


capture_image = capture_image_realsense if USE_REALSENSE else capture_image_cv2
capture_video = capture_video_realsense if USE_REALSENSE else capture_video_cv2
