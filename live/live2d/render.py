import json
import ctypes
import platform
import time
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import live2d.v3 as live2d

if platform.system() == "Windows":
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        ctypes.windll.user32.SetProcessDPIAware()

from PyQt6.QtGui import (
    QCursor, QImage, QPixmap, QPainter, QKeySequence, QShortcut,
)
from PyQt6.QtCore import Qt, QTimer, QPoint
from live2d.v3 import StandardParams
from PyQt6.QtWidgets import QApplication, QWidget
from PyQt6.QtOpenGLWidgets import QOpenGLWidget

from live.live2d.lip_sync_state import LipSyncState
from core.app_context import AppContext


# ============================================================
# DEBUG OVERLAY (cửa sổ độc lập, kéo thả, ESC/Q để tắt)
# ============================================================
class VisionDebugOverlay(QWidget):
    def __init__(self, on_close=None):
        super().__init__()
        self._on_close = on_close
        self._pixmap: Optional[QPixmap] = None

        self.setWindowTitle("Vision Debug — User State  (ESC / Q để tắt)")
        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.WindowStaysOnTopHint
        )
        self.setFixedSize(360, 320)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        QShortcut(QKeySequence("Escape"), self).activated.connect(self.close)
        QShortcut(QKeySequence("Q"), self).activated.connect(self.close)

        screen = QApplication.primaryScreen().availableGeometry()
        self.move(screen.left() + 10, screen.top() + 40)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._refresh)
        self._timer.start(80)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Escape, Qt.Key.Key_Q):
            self.close()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event):
        try:
            self._timer.stop()
        except Exception:
            pass
        if self._on_close is not None:
            try:
                self._on_close()
            except Exception:
                pass
        super().closeEvent(event)

    def _refresh(self):
        try:
            vision = AppContext.vision
            if vision is None:
                self._draw_placeholder("Waiting for VisionRunner...")
                return

            frame = getattr(vision, "latest_frame", None)
            if frame is None:
                self._draw_placeholder("Waiting for first camera frame...")
                return

            state = vision.get_current_state()
            vis = frame.copy()

            bbox = getattr(vision, "latest_bbox", None)
            if bbox is not None:
                x, y = int(bbox.origin_x), int(bbox.origin_y)
                w, h = int(bbox.width), int(bbox.height)
                is_known = state.user_name not in ("Stranger", "Unknown")
                color = (0, 255, 0) if is_known else (0, 0, 255)
                cv2.rectangle(vis, (x, y), (x + w, y + h), color, 2)

            texts = [
                f"Present: {state.user_present} | Name: {state.user_name}",
                f"Emotion: {state.emotion} ({state.emotion_conf:.2f})",
                f"X: {state.face_x:+.3f}   Y: {state.face_y:+.3f}",
                f"Pos: {state.user_position} | ID: {state.user_id}",
                "ESC / Q: đóng",
            ]
            for i, t in enumerate(texts):
                cv2.putText(
                    vis, t, (8, 22 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2,
                )

            rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
            h_, w_, ch_ = rgb.shape
            qimg = QImage(
                rgb.data, w_, h_, ch_ * w_, QImage.Format.Format_RGB888
            ).copy()
            self._pixmap = QPixmap.fromImage(qimg).scaled(
                self.width(), self.height(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.update()
        except Exception as e:
            print(f"[Overlay] {e}")

    def _draw_placeholder(self, msg: str):
        img = np.zeros((240, 360, 3), dtype=np.uint8)
        cv2.putText(
            img, msg, (15, 110),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2,
        )
        hint = (
            "AppContext.vision = None"
            if AppContext.vision is None
            else "Vision OK - no frame yet"
        )
        cv2.putText(
            img, hint, (15, 140),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1,
        )
        cv2.putText(
            img, "ESC / Q: dong", (15, 200),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1,
        )
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h_, w_, ch_ = rgb.shape
        qimg = QImage(
            rgb.data, w_, h_, ch_ * w_, QImage.Format.Format_RGB888
        ).copy()
        self._pixmap = QPixmap.fromImage(qimg).scaled(
            self.width(), self.height(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.GlobalColor.black)
        if self._pixmap is None:
            return
        x = (self.width() - self._pixmap.width()) // 2
        y = (self.height() - self._pixmap.height()) // 2
        painter.drawPixmap(x, y, self._pixmap)


# ============================================================
# LIVE2D WIDGET
# ============================================================
class Live2DWidget(QOpenGLWidget):
    """Live2D: mắt + đầu + thân xoay theo user/chuột, mượt toàn phần."""

    def __init__(self, lip_sync: LipSyncState):
        super().__init__()

        self.model = None
        self.path_model = str(
            Path(__file__).resolve().parent.parent
            / "model" / "live2d" / "hiyori_en" / "hiyori_pro"
            / "runtime" / "hiyori_pro_t11.model3.json"
        )

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.resize(220, 640)

        # --- Tracking state (-1..1) ---
        self.smooth_x = 0.0
        self.smooth_y = 0.0

        # Filter nhẹ cho user target (giảm jitter vision)
        # 0..1: cao = pass-through (lag thấp), thấp = smooth hơn
        self._user_target_x = 0.0
        self._user_target_y = 0.0
        self._user_target_filter: float = 0.05

        # --- Smoothing speeds: (base + dist*boost) ---
        # USER — mượt, không giật theo jitter vision
        self.user_follow_speed: float = 0.085
        self.user_distance_boost: float = 0.03

        # MOUSE — mượt (đã ổn, giữ)
        self.mouse_follow_speed: float = 0.03
        self.mouse_distance_boost: float = 0.02

        # CENTER — nhanh nhưng landing mượt (không teleport)
        self.center_return_speed: float = 0.02
        self.center_distance_boost: float = 0.01

        # Master scale nhân vào tất cả
        self.smoothness_scale: float = 1.0

        # --- Inversion flags ---
        # invert_x        : đảo trục X cho CẢ user & mouse
        # invert_mouse_x  : đảo X chỉ cho mouse (fix mismatch toạ độ ảnh↔screen)
        # invert_y        : đảo trục Y cho cả 2
        self.invert_x: bool = False
        self.invert_mouse_x: bool = True
        self.invert_y: bool = False

        # --- Cursor range ---
        self._track_range_x = 500.0
        self._track_range_y = 400.0

        # Motion groups
        self.motion_groups = self.load_motion_groups(self.path_model)

        self.lip_sync = lip_sync
        self.lip_sync_n = 1.15

        # Emotion → motion
        self._last_emotion = "neutral"
        self._emotion_cooldown_until = 0.0
        self._emotion_motion_map = {
            "happy": "Happy",
            "sad": "Sad",
            "angry": "Angry",
            "surprise": "Surprised",
            "fear": "Fear",
            "disgust": "Disgust",
        }

        # Greeting
        self._was_present = False
        self._last_present_time: float = 0.0
        self._greet_cooldown_until: float = 0.0
        self._greet_absent_threshold: float = 3.0  # chỉ greet khi đã vắng ≥3s

        # Flags
        self.track_user_enabled: bool = True
        self.show_debug_overlay: bool = False
        self._debug_overlay: Optional[VisionDebugOverlay] = None

    # ==================================================================
    # Public setters
    # ==================================================================
    def set_track_user(self, enabled: bool) -> None:
        self.track_user_enabled = bool(enabled)
        print(
            f"[Live2D] track_user_enabled = {self.track_user_enabled} "
            f"({'USER' if self.track_user_enabled else 'MOUSE'})"
        )

    def set_debug_overlay(self, visible: bool) -> None:
        visible = bool(visible)
        self.show_debug_overlay = visible

        if visible:
            if self._debug_overlay is None:
                self._debug_overlay = VisionDebugOverlay(
                    on_close=self._on_overlay_closed
                )
                self._debug_overlay.show()
                self._debug_overlay.raise_()
                self._debug_overlay.activateWindow()
                print("[Live2D] Overlay created & shown")
        else:
            if self._debug_overlay is not None:
                ov = self._debug_overlay
                self._debug_overlay = None
                ov.close()
                ov.deleteLater()
                print("[Live2D] Overlay closed")

    def _on_overlay_closed(self) -> None:
        self.show_debug_overlay = False
        self._debug_overlay = None
        print("[Live2D] Overlay closed by user")

    def toggle_track_user(self) -> None:
        self.set_track_user(not self.track_user_enabled)

    def toggle_debug_overlay(self) -> None:
        self.set_debug_overlay(not self.show_debug_overlay)

    def set_smoothness(self, scale: float) -> None:
        """0.1 = rất mượt chậm | 1.0 = mặc định | 3.0 = rất nhanh."""
        self.smoothness_scale = max(0.05, min(5.0, float(scale)))
        print(f"[Live2D] smoothness_scale = {self.smoothness_scale}")

    def set_user_speed(self, base: float, boost: Optional[float] = None) -> None:
        self.user_follow_speed = max(0.01, min(1.0, float(base)))
        if boost is not None:
            self.user_distance_boost = max(0.0, min(2.0, float(boost)))
        print(f"[Live2D] user_speed={self.user_follow_speed} "
              f"boost={self.user_distance_boost}")

    def set_mouse_speed(self, base: float, boost: Optional[float] = None) -> None:
        self.mouse_follow_speed = max(0.01, min(1.0, float(base)))
        if boost is not None:
            self.mouse_distance_boost = max(0.0, min(2.0, float(boost)))
        print(f"[Live2D] mouse_speed={self.mouse_follow_speed} "
              f"boost={self.mouse_distance_boost}")

    def set_center_return_speed(
        self, base: float, boost: Optional[float] = None,
    ) -> None:
        self.center_return_speed = max(0.01, min(1.0, float(base)))
        if boost is not None:
            self.center_distance_boost = max(0.0, min(2.0, float(boost)))
        print(f"[Live2D] center_speed={self.center_return_speed} "
              f"boost={self.center_distance_boost}")

    def set_user_filter(self, value: float) -> None:
        self._user_target_filter = max(0.1, min(1.0, float(value)))
        print(f"[Live2D] user_target_filter = {self._user_target_filter}")

    def set_invert(
        self,
        invert_x: Optional[bool] = None,
        invert_y: Optional[bool] = None,
        invert_mouse_x: Optional[bool] = None,
    ) -> None:
        if invert_x is not None:
            self.invert_x = bool(invert_x)
        if invert_y is not None:
            self.invert_y = bool(invert_y)
        if invert_mouse_x is not None:
            self.invert_mouse_x = bool(invert_mouse_x)
        print(f"[Live2D] invert_x={self.invert_x} "
              f"invert_y={self.invert_y} "
              f"invert_mouse_x={self.invert_mouse_x}")

    # ==================================================================
    # Lifecycle
    # ==================================================================
    def initializeGL(self):
        live2d.glInit()
        live2d.init()
        self.model = live2d.LAppModel()
        self.model.LoadModelJson(self.path_model)
        self.model.Resize(self.width(), self.height())

        print(f"[Live2D] Motion groups: {list(self.motion_groups)}")

        screen = QApplication.primaryScreen().availableGeometry()
        x = screen.right() - self.width() - 20
        y = screen.bottom() - self.height() - 20
        self.move(x, y)

        self.timer = QTimer()
        self.timer.timeout.connect(self.tick)
        self.timer.start(16)

    def closeEvent(self, event):
        if self._debug_overlay is not None:
            try:
                self._debug_overlay.close()
            except Exception:
                pass
            self._debug_overlay = None
        super().closeEvent(event)

    # ==================================================================
    # Tick
    # ==================================================================
    def tick(self):
        try:
            vision = AppContext.vision
            state = None
            if vision is not None:
                try:
                    state = vision.get_current_state()
                except Exception as e:
                    print(f"[Live2D tick] get_current_state error: {e}")
                    state = None

            user_present = bool(state is not None and getattr(state, "user_present", False))

            if self.track_user_enabled:
                if user_present:
                    f = self._user_target_filter
                    self._user_target_x += (state.face_x - self._user_target_x) * f
                    self._user_target_y += (state.face_y - self._user_target_y) * f
                    target_x = max(-1.0, min(1.0, self._user_target_x))
                    target_y = max(-1.0, min(1.0, self._user_target_y))
                    base_speed = self.user_follow_speed
                    boost = self.user_distance_boost
                else:
                    target_x, target_y = 0.0, 0.0
                    base_speed = self.center_return_speed
                    boost = self.center_distance_boost
                    self._user_target_x = 0.0
                    self._user_target_y = 0.0
            else:
                target_x, target_y = self._cursor_to_target()
                base_speed = self.mouse_follow_speed
                boost = self.mouse_distance_boost

            self._ease_toward(target_x, target_y, base_speed, boost)
            self._maybe_trigger_emotion_motion(state)
            self._maybe_trigger_greeting(state)
            self.update()
        except Exception as e:
            print(f"[Live2D tick] {e}")

    def _ease_toward(
        self, target_x: float, target_y: float,
        base_speed: float, boost: float,
    ) -> None:
        dx = target_x - self.smooth_x
        dy = target_y - self.smooth_y
        dist = (dx * dx + dy * dy) ** 0.5

        scale = self.smoothness_scale
        alpha = min(0.95, base_speed * scale + dist * boost * scale)
        alpha = max(0.01, alpha)

        self.smooth_x += dx * alpha
        self.smooth_y += dy * alpha

    def _cursor_to_target(self) -> Tuple[float, float]:
        try:
            screen = QApplication.primaryScreen().availableGeometry()
            self._track_range_x = max(300.0, screen.width() * 0.35)
            self._track_range_y = max(300.0, screen.height() * 0.35)

            center = self.mapToGlobal(
                QPoint(self.width() // 2, self.height() // 2)
            )
            cursor = QCursor.pos()
            dx = float(cursor.x() - center.x())
            dy = float(cursor.y() - center.y())

            # Đảo X để khớp hệ toạ độ ảnh (vision) với màn hình
            if self.invert_mouse_x:
                dx = -dx

            tx = max(-1.0, min(1.0, dx / self._track_range_x))
            ty = max(-1.0, min(1.0, dy / self._track_range_y))
            return tx, ty
        except Exception:
            return 0.0, 0.0

    # ==================================================================
    # Emotion & greeting
    # ==================================================================
    def _maybe_trigger_emotion_motion(self, state):
        if state is None or not state.user_present:
            self._last_emotion = "neutral"
            return

        now = time.time()
        if now < self._emotion_cooldown_until:
            return

        emo = state.emotion
        conf = state.emotion_conf

        if emo == self._last_emotion:
            return
        if emo == "neutral" or conf < 0.45:
            self._last_emotion = emo
            return

        group = self._emotion_motion_map.get(emo)
        self._last_emotion = emo

        if group and group in self.motion_groups:
            self.play_animation(group)
            self._emotion_cooldown_until = now + 2.5
            print(f"[Live2D] Emotion '{emo}' (conf {conf:.2f}) → motion '{group}'")

    def _maybe_trigger_greeting(self, state):
        present = bool(state and state.user_present)
        now = time.time()

        # Greeting chỉ khi: user vừa xuất hiện VÀ đã vắng ≥ threshold
        if present and not self._was_present:
            absent_dur = now - self._last_present_time
            if (
                absent_dur >= self._greet_absent_threshold
                and now >= self._greet_cooldown_until
            ):
                for candidate in ("Greet", "Happy", "Tap@Body", "Tap"):
                    if candidate in self.motion_groups:
                        no = 0 if "Tap" in candidate else None
                        self.play_animation(candidate, no=no)
                        self._greet_cooldown_until = now + 5.0
                        break

        if present:
            self._last_present_time = now

        self._was_present = present

    # ==================================================================
    # Rendering
    # ==================================================================
    def resizeGL(self, w, h):
        if self.model:
            self.model.Resize(w, h)

    def paintGL(self):
        if self.model is None:
            return

        live2d.clearBuffer(0.0, 0.0, 0.0, 0.0)
        self.model.Update()

        rms = self.lip_sync.get_current_rms()
        self.model.SetParameterValue(
            StandardParams.ParamMouthOpenY,
            min(1.0, rms * self.lip_sync_n),
            1.0,
        )

        self._apply_tracking(self.smooth_x, self.smooth_y)
        self.model.Draw()

    def _apply_tracking(self, tx: float, ty: float) -> None:
        """Áp param quay đầu/mắt/thân. Dấu mặc định khớp với vision."""
        try:
            # Mặc định: sx=-1 (dùng -tx*45, giống code gốc đúng cho user)
            # invert_x=True → sx=+1 (flip toàn bộ)
            sx = 1.0 if self.invert_x else -1.0
            # Mặc định: sy=-1 (dùng -ty*35)
            sy = 1.0 if self.invert_y else -1.0

            # Đầu (độ)
            self.model.SetParameterValue(
                StandardParams.ParamAngleX, sx * tx * 45.0, 1.0
            )
            self.model.SetParameterValue(
                StandardParams.ParamAngleY, sy * ty * 35.0, 1.0
            )
            self.model.SetParameterValue(
                StandardParams.ParamAngleZ, sx * tx * 10.0, 1.0
            )

            # Mắt
            self.model.SetParameterValue(
                StandardParams.ParamEyeBallX, sx * tx, 1.0
            )
            self.model.SetParameterValue(
                StandardParams.ParamEyeBallY, sy * ty, 1.0
            )

            # Thân
            self.model.SetParameterValue(
                StandardParams.ParamBodyAngleX, sx * tx * 12.0, 1.0
            )
            self.model.SetParameterValue(
                StandardParams.ParamBodyAngleY, sy * ty * 8.0, 1.0
            )
            self.model.SetParameterValue(
                StandardParams.ParamBodyAngleZ, sx * tx * 4.0, 1.0
            )
        except Exception as e:
            print(f"[Live2D params] {e}")

    # ==================================================================
    # Motion helpers
    # ==================================================================
    def load_motion_groups(
        self, model3_json_path: str,
        idle_priority: int = 1, action_priority: int = 3,
    ) -> dict:
        with open(model3_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        motions = data.get("FileReferences", {}).get("Motions", {})
        return {
            g: (idle_priority if g.lower() == "idle" else action_priority)
            for g in motions
        }

    def play_animation(self, name: str, no: int | None = None) -> bool:
        try:
            if name not in self.motion_groups:
                print(f"[WARN] Group '{name}' not found. Valid: "
                      f"{list(self.motion_groups)}")
                return False
            priority = self.motion_groups[name]
            if no is not None:
                self.model.StartMotion(name, no, priority)
            else:
                self.model.StartRandomMotion(group=name, priority=priority)
            return True
        except Exception as e:
            print(f"[Live2D] play_animation error: {e}")
            return False

    # ==================================================================
    # Mouse
    # ==================================================================
    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return
        pos = event.position()
        if self.model and self.model.HitPart(pos.x(), pos.y()):
            self.play_animation("Tap@Body", no=0)