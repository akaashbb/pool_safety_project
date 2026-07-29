"""
Camera stream reader using OpenCV.
Supports webcam (integer index) and RTSP/HTTP URLs.
"""
import cv2
import logging
from typing import Union, Tuple, Optional

logger = logging.getLogger(__name__)


class CameraStream:
    """
    Thin wrapper around cv2.VideoCapture.
    Handles reconnection state and exposes a clean read interface.
    """

    def __init__(self, source: Union[int, str], camera_id: str = "cam0"):
        self.source = source
        self.camera_id = camera_id
        self.cap: Optional[cv2.VideoCapture] = None
        self._online = False

    def open(self) -> bool:
        """Open the camera stream. Returns True on success."""
        self.cap = cv2.VideoCapture(self.source)
        # For RTSP: reduce internal buffer to avoid stale frames
        if isinstance(self.source, str) and self.source.startswith("rtsp"):
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._online = self.cap.isOpened()
        if self._online:
            w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            logger.info(f"[{self.camera_id}] Opened {self.source} — {w}x{h}")
        else:
            logger.error(f"[{self.camera_id}] Failed to open source: {self.source}")
        return self._online

    @property
    def is_online(self) -> bool:
        return self._online and self.cap is not None and self.cap.isOpened()

    def frame_size(self) -> Tuple[int, int]:
        """Returns (width, height) of the stream."""
        if self.cap is None:
            return 640, 480
        return (
            int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )

    def read(self) -> Tuple[bool, Optional[any]]:
        """Read one frame. Returns (success, frame)."""
        if not self.is_online:
            return False, None
        ret, frame = self.cap.read()
        if not ret:
            self._online = False
            logger.warning(f"[{self.camera_id}] Frame read failed — stream offline")
        return ret, frame

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self._online = False
        logger.info(f"[{self.camera_id}] Released")

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *_):
        self.release()
