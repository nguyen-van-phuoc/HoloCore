import cv2
from PyQt6.QtCore import QTimer
from core.app_context import AppContext


class VisionDebugWindow:
    """Cửa sổ nhỏ hiển thị camera + bbox + tên + emotion. Chỉ dùng khi dev."""

    def __init__(self, runner):
        self.runner = runner
        self._timer = QTimer()
        self._timer.timeout.connect(self._tick)
        self._timer.start(33)  # ~30fps

    def _tick(self):
        frame, bbox = self.runner.get_latest_frame()
        if frame is None:
            return
        vision = AppContext.vision
        if vision is not None:
            state = vision.get_current_state()
            frame = vision.draw_debug(frame.copy(), bbox, state)
        cv2.imshow("Vision Debug", frame)
        cv2.waitKey(1)

    def close(self):
        self._timer.stop()
        cv2.destroyAllWindows()