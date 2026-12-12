"""
vision/vision_runner.py
Bọc VisualPerception trong một thread riêng chạy liên tục.
"""
from __future__ import annotations

import threading
import time
from typing import Optional, Callable, Any, Tuple

import numpy as np

from vision.visual_perception import VisualPerception


class VisionRunner:
    """
    Chạy camera → perceive → cập nhật state trong thread riêng.

    Quan trọng:
      • KHÔNG tạo VisualPerception khi __init__ (tránh mở camera ẩn).
      • Mỗi start() tạo VisualPerception MỚI → tránh state nhiễm bẩn
        sau release()/reopen().
    """

    def __init__(
        self,
        camera_index: int = 0,
        llm_callback: Optional[Callable[[str, str], None]] = None,
        target_fps: int = 30,
    ):
        self._camera_index = camera_index
        self._llm_callback = llm_callback
        self.target_fps = max(5, min(60, target_fps))
        self._frame_interval = 1.0 / self.target_fps

        self._running = False
        self._thread: Optional[threading.Thread] = None

        # Lazy — chỉ có khi đang chạy
        self.vision: Optional[VisualPerception] = None

        self._latest_frame: Optional[np.ndarray] = None
        self._latest_bbox: Any = None
        self._frame_lock = threading.Lock()

    @property
    def is_running(self) -> bool:
        return self._running

    # ------------------------------------------------------------------
    def start(self) -> bool:
        if self._running:
            return True

        # Tạo VisualPerception MỚI mỗi lần start
        try:
            self.vision = VisualPerception(
                camera_index=self._camera_index,
                llm_callback=self._llm_callback,
            )
        except Exception as e:
            print(f"[VisionRunner] Init VisualPerception error: {e}")
            self.vision = None
            return False

        if not self.vision.open_camera():
            print("[VisionRunner] ❌ Không mở được camera")
            try:
                self.vision.release()
            except Exception:
                pass
            self.vision = None
            return False

        self._running = True
        self._thread = threading.Thread(
            target=self._loop, name="VisionRunner", daemon=True
        )
        self._thread.start()
        print(f"[VisionRunner] ✅ Camera mở, chạy {self.target_fps} FPS")
        return True

    # ------------------------------------------------------------------
    def stop(self) -> None:
        if not self._running and self.vision is None:
            return

        self._running = False

        # Đợi thread dừng hẳn (tối đa 3s — tránh race với release())
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            if self._thread.is_alive():
                print("[VisionRunner] ⚠ Thread chưa dừng kịp — vẫn release")
            self._thread = None

        # Release camera an toàn
        if self.vision is not None:
            try:
                self.vision.release()
            except Exception as e:
                print(f"[VisionRunner] release error: {e}")
            self.vision = None

        # Cho driver camera (đặc biệt USB/Windows) settle trước khi reopen
        time.sleep(0.3)

        with self._frame_lock:
            self._latest_frame = None
            self._latest_bbox = None

        print("[VisionRunner] Stopped")

    # ------------------------------------------------------------------
    def _loop(self) -> None:
        while self._running:
            t0 = time.time()
            try:
                frame = self.vision.read_frame()
                if frame is None:
                    time.sleep(0.05)
                    continue

                result = self.vision.perceive(frame)
                if isinstance(result, tuple) and len(result) == 2:
                    _state, bbox = result
                else:
                    bbox = None

                with self._frame_lock:
                    self._latest_frame = frame
                    self._latest_bbox = bbox
            except Exception as e:
                print(f"[VisionRunner] loop error: {e}")
                time.sleep(0.1)
                continue

            elapsed = time.time() - t0
            if elapsed < self._frame_interval:
                time.sleep(self._frame_interval - elapsed)

    # ------------------------------------------------------------------
    def get_latest_frame(self) -> Tuple[Optional[np.ndarray], Any]:
        with self._frame_lock:
            return self._latest_frame, self._latest_bbox