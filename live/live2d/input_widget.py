import sys
import asyncio
from pathlib import Path

from core.app_context import AppContext
from live.live2d.strands import Strands
from live.live2d.strands import _default_surface_format
from PyQt6.QtWidgets import (
    QApplication, QWidget, QLineEdit, QPushButton, QTextEdit,
    QGraphicsOpacityEffect,
)
from PyQt6.QtGui import (
    QColor, QFont, QPainter, QPainterPath, QRadialGradient, QLinearGradient,
    QPen, QBrush, QSurfaceFormat, QIcon, QPixmap, QTransform, QTextCursor,
    QRegion
)
from PyQt6.QtCore import (
    Qt, QPointF, QEvent, pyqtSignal, QPropertyAnimation, QEasingCurve,
    QVariantAnimation, QTimer, QRectF, QRect, QObject, QThread, QSize,
    QCoreApplication,
)

from stt.manager import STTManager


# ================================================================
# FOCUS LINE EDIT
# ================================================================
class FocusLineEdit(QLineEdit):
    focusChanged = pyqtSignal(bool)

    def focusInEvent(self, event):
        super().focusInEvent(event)
        self.focusChanged.emit(True)

    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        self.focusChanged.emit(False)


# ================================================================
# LIQUID GLASS CARD
# ================================================================
class TrueLiquidGlassCard(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)

        self.setMouseTracking(True)
        self.is_focused = False
        self.is_hovered = False
        self.active_progress = 0.0

        self.target_pos = QPointF(350, 30)
        self.surface_light = QPointF(350, 30)
        self.deep_light = QPointF(350, 30)

        self.anim = QVariantAnimation(self)
        self.anim.setDuration(300)
        self.anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.anim.valueChanged.connect(self._on_anim_step)

        self.render_timer = QTimer(self)
        self.render_timer.timeout.connect(self._liquid_physics)
        self.render_timer.start(16)

    def set_focused(self, focused: bool):
        self.is_focused = focused
        self._update_state()

    def set_hovered(self, hovered: bool):
        self.is_hovered = hovered
        self._update_state()

    def _update_state(self):
        target = 1.0 if (self.is_focused or self.is_hovered) else 0.0
        self.anim.stop()
        self.anim.setStartValue(self.active_progress)
        self.anim.setEndValue(target)
        self.anim.start()

    def _on_anim_step(self, val):
        self.active_progress = val
        self.update()

    def update_light_target(self, pos: QPointF):
        self.target_pos = pos

    def mouseMoveEvent(self, event):
        self.update_light_target(event.position())
        super().mouseMoveEvent(event)

    def _liquid_physics(self):
        dx_surf = self.target_pos.x() - self.surface_light.x()
        dy_surf = self.target_pos.y() - self.surface_light.y()
        dx_deep = self.target_pos.x() - self.deep_light.x()
        dy_deep = self.target_pos.y() - self.deep_light.y()

        if abs(dx_surf) < 0.5 and abs(dy_surf) < 0.5 and abs(dx_deep) < 0.5 and abs(dy_deep) < 0.5:
            return

        self.surface_light.setX(self.surface_light.x() + dx_surf * 0.07)
        self.surface_light.setY(self.surface_light.y() + dy_surf * 0.07)
        self.deep_light.setX(self.deep_light.x() + dx_deep * 0.025)
        self.deep_light.setY(self.deep_light.y() + dy_deep * 0.025)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = self.rect().adjusted(1, 1, -1, -1)
        radius = rect.height() / 2.0

        path = QPainterPath()
        path.addRoundedRect(QRectF(rect), radius, radius)

        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
        base_color = QColor(18, 20, 24, 120)
        painter.fillPath(path, QBrush(base_color))

        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
        painter.setClipPath(path)

        deep_grad = QRadialGradient(self.deep_light, 220.0)
        deep_grad.setColorAt(0.0, QColor(255, 255, 255, 28))
        deep_grad.setColorAt(1.0, QColor(255, 255, 255, 0))
        painter.fillPath(path, QBrush(deep_grad))

        surface_grad = QRadialGradient(self.surface_light, 75.0)
        surface_grad.setColorAt(0.0, QColor(255, 255, 255, 75))
        surface_grad.setColorAt(0.4, QColor(255, 255, 255, 18))
        surface_grad.setColorAt(1.0, QColor(255, 255, 255, 0))
        painter.fillPath(path, QBrush(surface_grad))

        painter.setClipping(False)

        p = self.active_progress
        outer_pen = QPen()
        outer_pen.setWidthF(2.0)
        outer_grad = QLinearGradient(0, rect.top(), 0, rect.bottom())

        r_top, g_top, b_top = int(255 - 10 * p), int(255 - 110 * p), int(255 - 215 * p)
        alpha_top = int(90 * (1 - p) + 255 * p)

        outer_grad.setColorAt(0.0, QColor(r_top, g_top, b_top, alpha_top))
        outer_grad.setColorAt(0.4, QColor(r_top, g_top, b_top, int(alpha_top * 0.15)))
        outer_grad.setColorAt(0.65, QColor(255, 255, 255, 8))
        outer_grad.setColorAt(1.0, QColor(255, 255, 255, 0))

        outer_pen.setBrush(QBrush(outer_grad))
        painter.setPen(outer_pen)
        painter.drawPath(path)

        inner_path = QPainterPath()
        inner_path.addRoundedRect(QRectF(rect).adjusted(1, 1, -1, -1), radius - 1, radius - 1)
        inner_grad = QLinearGradient(0, rect.top(), 0, rect.bottom())
        inner_grad.setColorAt(0.0, QColor(255, 255, 255, int(25 + 45 * p)))
        inner_grad.setColorAt(0.5, QColor(255, 255, 255, 0))

        inner_pen = QPen(QBrush(inner_grad), 1.0)
        painter.setPen(inner_pen)
        painter.drawPath(inner_path)


# ================================================================
# WATER DROP BUTTON (giữ nguyên, có thể dùng sau)
# ================================================================
class WaterDropAmberButton(QPushButton):
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect().adjusted(2, 2, -2, -2)
        radius = rect.height() / 2.0
        path = QPainterPath()
        path.addRoundedRect(QRectF(rect), radius, radius)

        is_pressed = self.isDown()
        base_color = QColor(200, 100, 20, 200) if is_pressed else QColor(220, 130, 40, 220)
        painter.fillPath(path, QBrush(base_color))
        painter.setClipPath(path)

        glow_grad = QRadialGradient(rect.width() / 2.0, rect.height() * 0.9, radius)
        glow_grad.setColorAt(0.0, QColor(255, 220, 150, 255))
        glow_grad.setColorAt(1.0, QColor(255, 180, 80, 0))
        painter.fillPath(path, QBrush(glow_grad))

        hl_rect = QRectF(rect.x() + 5, rect.y() + 2, rect.width() - 10, rect.height() * 0.4)
        hl_path = QPainterPath()
        hl_path.addRoundedRect(hl_rect, hl_rect.height() / 2, hl_rect.height() / 2)

        hl_grad = QLinearGradient(0, hl_rect.top(), 0, hl_rect.bottom())
        hl_grad.setColorAt(0.0, QColor(255, 255, 255, 240))
        hl_grad.setColorAt(1.0, QColor(255, 255, 255, 0))
        painter.fillPath(hl_path, QBrush(hl_grad))
        painter.setClipping(False)

        painter.setPen(QPen(QColor(255, 255, 255, 120) if not is_pressed else QColor(255, 255, 255, 40), 1.0))
        painter.drawPath(path)

        painter.setPen(QColor(40, 15, 0))
        font = QFont("Segoe UI", 16, QFont.Weight.Black)
        painter.setFont(font)
        text_rect = rect.translated(0, 1) if is_pressed else rect
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignCenter, self.text())


# ================================================================
# TEXT DISPLAY PANEL  — bottom-anchored, no reflow
# ================================================================
class TextDisplayPanel(QWidget):
    """
    Panel hiển thị text do LLM sinh ra.

    THIẾT KẾ:
      • Widget panel có height thay đổi (animate 0 ↔ max_height).
      • text_edit bên trong GIỮ NGUYÊN SIZE (width × max_height),
        chỉ đổi vị trí Y để bottom-anchor với panel bottom.
      • Panel tự clip text_edit → phần "vượt" ra ngoài bị cắt.
      • Kết quả: text_edit KHÔNG bao giờ reflow → animation 60fps mượt.
    """

    def __init__(self, parent=None, max_height=220):
        super().__init__(parent)
        self._max_height = max_height
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)

        self.text_edit = QTextEdit(self)
        self.text_edit.setReadOnly(True)
        self.text_edit.setPlaceholderText("Chưa có phản hồi nào từ AI...")
        self.text_edit.setStyleSheet("""
            QTextEdit {
                background: rgba(18, 20, 24, 165);
                border: 1px solid rgba(255, 255, 255, 45);
                border-radius: 18px;
                color: rgba(255, 255, 255, 235);
                padding: 14px 18px;
                font-family: 'Segoe UI';
                font-size: 13px;
                selection-background-color: rgba(100, 125, 255, 90);
            }
            QScrollBar:vertical {
                background: transparent;
                width: 8px;
                margin: 6px 3px;
            }
            QScrollBar::handle:vertical {
                background: rgba(255, 255, 255, 70);
                border-radius: 4px;
                min-height: 24px;
            }
            QScrollBar::handle:vertical:hover {
                background: rgba(255, 255, 255, 120);
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0px;
            }
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
                background: transparent;
            }
        """)

        # Placeholder — resizeEvent sẽ đặt đúng
        self.text_edit.setGeometry(0, -max_height, 0, max_height)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Bottom-anchor text_edit với panel bottom — KHÔNG resize text_edit
        h = self.height()
        self.text_edit.setGeometry(0, h - self._max_height, self.width(), self._max_height)

    def set_text(self, text: str):
        self.text_edit.setPlainText(text)

    def clear(self):
        self.text_edit.clear()


# ================================================================
# MIC WORKER
# ================================================================
class MicWorker(QObject):
    text_received = pyqtSignal(str)
    error = pyqtSignal(str)
    finished = pyqtSignal()

    def __init__(self, stt_manager):
        super().__init__()
        self.stt_manager = stt_manager
        self.is_running = True

    def run(self):
        while self.is_running:
            try:
                text = self.stt_manager.listen()
                if text and self.is_running:
                    self.text_received.emit(text.strip())
            except Exception as e:
                if self.is_running:
                    self.error.emit(str(e))
        self.finished.emit()

    def stop(self):
        self.is_running = False


# ================================================================
# PIPELINE WORKER
# ================================================================
class PipelineWorker(QObject):
    finished = pyqtSignal(object)
    error = pyqtSignal(Exception)

    def __init__(self, pipe_line, user_input):
        super().__init__()
        self.pipe_line = pipe_line
        self.user_input = user_input

    def run(self):
        try:
            result = asyncio.run_coroutine_threadsafe(
                self.pipe_line.main(self.user_input),
                loop=self.pipe_line.loop,
            )
            self.finished.emit(result)
        except Exception as e:
            print("[Worker Error]", repr(e))
            self.error.emit(e)


# ================================================================
# MAIN WIDGET — FIXED-WINDOW ARCHITECTURE
# ================================================================
class TrueLiquidWidget(QWidget):
    CARD_WIDTH = 700
    CARD_HEIGHT = 66
    TEXT_PANEL_HEIGHT = 220
    PANEL_GAP = 10

    # Window LUÔN có size này. Card luôn ở (0, CARD_Y) trong window.
    CARD_Y = TEXT_PANEL_HEIGHT + PANEL_GAP          # 230
    WINDOW_HEIGHT = CARD_Y + CARD_HEIGHT            # 296

    BTN_SIZE = 46
    BTN_GAP = 6
    MENU_W = 46
    INPUT_X = 68

    user_interrupt = pyqtSignal()

    # Streaming signals
    sig_llm_stream_start = pyqtSignal()
    sig_llm_token = pyqtSignal(str)
    sig_llm_stream_end = pyqtSignal()

    def __init__(self, pipeline=None, parent=None):
        super().__init__(parent)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

        # ==== FIXED WINDOW SIZE ====
        self.resize(self.CARD_WIDTH, self.WINDOW_HEIGHT)

        # Vị trí ban đầu: card ở góc dưới-phải màn hình (20px margin)
        screen = QApplication.primaryScreen().availableGeometry()
        card_screen_x = screen.right() - self.CARD_WIDTH - 20
        card_screen_y = screen.bottom() - self.CARD_HEIGHT - 20
        self.move(card_screen_x, card_screen_y - self.CARD_Y)

        # ==== STATE ====
        self.dragging = False
        self.is_expanded = True

        self.is_listening = False
        self.has_text = False
        self.is_camera_active = False

        self.is_buttons_expanded = False
        self.buttons_expand_progress = 0.0

        self.is_text_panel_open = False
        self._current_panel_height = 0.0
        self._last_llm_text = ""
        self._pending_panel_open = False

        self._is_streaming = False
        self._streamed_this_round = False

        # ==== CARD (child — không phải window) ====
        self.card = TrueLiquidGlassCard(self)
        self.card.setGeometry(0, self.CARD_Y, self.CARD_WIDTH, self.CARD_HEIGHT)

        # ==== CARD CHILDREN ====
        self.input = FocusLineEdit(self.card)
        self.input.setPlaceholderText("Hỏi bất kỳ điều gì...")
        font = QFont("Segoe UI", 12)
        font.setLetterSpacing(QFont.SpacingType.PercentageSpacing, 102)
        self.input.setFont(font)
        self.input.setFixedHeight(46)
        self.input.focusChanged.connect(self.card.set_focused)
        self.input.returnPressed.connect(self.on_enter_pressed)
        self.input.textChanged.connect(self.on_text_changed)

        self.path_root = Path(__file__).resolve().parent.parent.parent

        # NÚT CAMERA
        self.camera_button = QPushButton(self.card)
        self.camera_button.setIcon(QIcon(f"{self.path_root}/images/icons8-camera-50.png"))
        self.camera_button.setIconSize(QSize(24, 24))
        self.camera_button.setFixedSize(self.BTN_SIZE, self.BTN_SIZE)
        self.camera_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.camera_button.clicked.connect(self.toggle_camera)

        # NÚT TEXT
        self.text_button = QPushButton("≡", self.card)
        self.text_button.setFixedSize(self.BTN_SIZE, self.BTN_SIZE)
        self.text_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.text_button.setToolTip("Xem phản hồi của AI")
        self.text_button.clicked.connect(self.toggle_text_panel)

        # NÚT VOICE / MIC
        self.voice_button = QPushButton(self.card)
        self.voice_button.setIcon(QIcon(f"{self.path_root}/images/icons8-ai-generated-sound-48-2.png"))
        self.voice_button.setIconSize(QSize(24, 24))
        self.voice_button.setFixedSize(self.BTN_SIZE, self.BTN_SIZE)
        self.voice_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.voice_button.clicked.connect(self.on_voice_button_clicked)

        # NÚT MENU
        self.menu_button = QPushButton("⋯", self.card)
        self.menu_button.setFixedSize(self.MENU_W, self.BTN_SIZE)
        self.menu_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.menu_button.setToolTip("Mở rộng / thu gọn các nút")
        self.menu_button.clicked.connect(self.toggle_buttons_menu)

        self.mic_input = None

        # STRANDS + ADD BUTTON
        self.add_btn_container = QWidget(self.card)
        self.add_btn_container.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.add_btn_container.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self.add_btn_container.setAutoFillBackground(False)
        self.add_btn_container.setStyleSheet("background: transparent; border: none;")
        self.add_btn_container.setFixedSize(54, 54)

        self.add_btn_strands = Strands(
            self.add_btn_container,
            colors=["#00F2FE", "#4FACFE", "#7C3AED", "#FF0844"],
            count=4, speed=0.6, intensity=0.95, opacity=1.0, glow=0.8,
            thickness=1.4, saturation=1.8, glass=True, glass_size=1.0,
            refraction=1.5, dispersion=1.2, corner_radius=23, taper=0.5, scale=1.3,
        )
        self.add_btn_strands.setGeometry(0, 0, 54, 54)
        self.add_btn_container.setAttribute(Qt.WidgetAttribute.WA_AlwaysStackOnTop, True)
        self.add_btn_strands.setAttribute(Qt.WidgetAttribute.WA_AlwaysStackOnTop, True)

        self.effect_opacity = QGraphicsOpacityEffect(self.add_btn_container)
        self.add_btn_strands.opacity = 0.0
        self.add_btn_container.hide()

        self.fade_anim_add_btn = QVariantAnimation(self)
        self.fade_anim_add_btn.setDuration(350)
        self.fade_anim_add_btn.setEasingCurve(QEasingCurve.Type.InOutCubic)
        self.fade_anim_add_btn.valueChanged.connect(self._on_fade_step)

        self.add_button = QPushButton("✕", self.card)
        self.add_button.setFixedSize(self.BTN_SIZE, self.BTN_SIZE)
        self.add_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.add_button.setAttribute(Qt.WidgetAttribute.WA_AlwaysStackOnTop, True)
        self.add_button.raise_()
        self.add_button.clicked.connect(self.toggle_mode)

        self.menu_button.raise_()

        self._layout_inner_widgets(self.CARD_WIDTH)

        # ==== PANEL — fixed geometry slot, height animate ====
        self.text_panel = TextDisplayPanel(self, max_height=self.TEXT_PANEL_HEIGHT)
        self.text_panel.setGeometry(0, self.TEXT_PANEL_HEIGHT, self.CARD_WIDTH, 0)
        self.text_panel.hide()

        # ==== PANEL ANIMATION (chỉ đổi child geometry) ====
        self.panel_anim = QVariantAnimation(self)
        self.panel_anim.setDuration(280)
        self.panel_anim.setEasingCurve(QEasingCurve.Type.OutQuart)
        self.panel_anim.valueChanged.connect(self._on_panel_height_changed)
        self.panel_anim.finished.connect(self._on_panel_anim_finished)

        # ==== CARD EXPAND/COLLAPSE — animate CARD geometry (child) ====
        self.expanded_rect = QRect(0, self.CARD_Y, self.CARD_WIDTH, self.CARD_HEIGHT)
        self.collapsed_rect = QRect(0, self.CARD_Y, self.CARD_HEIGHT, self.CARD_HEIGHT)

        self.card_anim = QPropertyAnimation(self.card, b"geometry")
        self.card_anim.setDuration(450)
        self.card_anim.setEasingCurve(QEasingCurve.Type.InOutExpo)
        self.card_anim.finished.connect(self._on_anim_finished)
        self.card_anim.valueChanged.connect(self._on_anim_step)

        # ==== BUTTONS EXPAND/COLLAPSE ====
        self.buttons_anim = QVariantAnimation(self)
        self.buttons_anim.setDuration(300)
        self.buttons_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.buttons_anim.valueChanged.connect(self._on_buttons_anim_step)

        self.setStyleSheet("""
            QLineEdit {
                background: transparent; border: none; color: #ffffff;
                padding-left: 8px; selection-color: #ffffff;
                selection-background-color: rgba(255, 255, 255, 60);
            }
            QLineEdit::placeholder { color: rgba(255, 255, 255, 130); }
            QPushButton {
                background: transparent; border: none;
                color: rgba(255,255,255,180); font-size: 24px;
                border-radius: 23px; font-weight: bold;
            }
            QPushButton:hover {
                background: rgba(255, 255, 255, 30); color: #ffffff;
            }
        """)

        for widget in (
            self.card, self.input, self.add_btn_container, self.add_button,
            self.camera_button, self.voice_button, self.text_button, self.menu_button,
        ):
            widget.installEventFilter(self)
            self._update_click_mask()

        self._start_entrance_animation()

        # ==== PIPELINE & THREADS ====
        self.pipe_line = pipeline
        self.thread_pipeline = None
        self.worker_pipeline = None
        self.pipeline_future = None

        self.mic_thread = None
        self.mic_worker = None

        # Streaming signals
        self.sig_llm_stream_start.connect(self._on_llm_stream_start)
        self.sig_llm_token.connect(self._on_llm_token)
        self.sig_llm_stream_end.connect(self._on_llm_stream_end)

        self._setup_stream_hooks()

    # ============================================================
    # FADE add_button
    # ============================================================
    def _on_fade_step(self, value):
        self.add_btn_strands.opacity = value
        self.add_btn_strands.update()

    # ============================================================
    # LAYOUT
    # ============================================================
    def _layout_inner_widgets(self, width):
        self.add_button.move(10, 10)
        self.add_btn_container.move(6, 5)
        self._reposition_buttons(width)

    def _update_click_mask(self):
        """
        Giới hạn vùng click/render của window theo trạng thái hiện tại.
        Vùng ngoài mask → click xuyên xuống app bên dưới.

          • Card collapsed          : mask = (0, 230, 66, 66)         — chỉ nút tròn
          • Card expanded, panel off : mask = (0, 230, card_w, 66)    — chỉ thanh input
          • Card expanded, panel on  : mask = (0, panel_y, card_w, card_bottom - panel_y)
                                        với panel_y = TEXT_PANEL_HEIGHT - panel_h
                                        → phủ panel + gap + card, KHÔNG cắt panel
        """
        if not self.is_expanded:
            # Collapsed: chỉ nút tròn
            region = QRegion(0, self.CARD_Y, self.CARD_HEIGHT, self.CARD_HEIGHT)
        else:
            panel_h = int(self._current_panel_height)
            if panel_h < 1:
                # Expanded, panel đóng: chỉ thanh input
                region = QRegion(0, self.CARD_Y, self.card.width(), self.CARD_HEIGHT)
            else:
                # Panel mở: phủ từ panel top → card bottom
                panel_y = self.TEXT_PANEL_HEIGHT - panel_h  # 0 khi full open
                card_bottom = self.CARD_Y + self.CARD_HEIGHT  # 296
                region = QRegion(
                    0,
                    panel_y,
                    self.card.width(),
                    card_bottom - panel_y,
                )
        self.setMask(region)

    def _reposition_buttons(self, width=None):
        if width is None:
            width = self.card.width()
        p = self.buttons_expand_progress

        menu_x = width - self.BTN_SIZE - 10
        self.menu_button.move(menu_x, 10)

        step = self.BTN_SIZE + self.BTN_GAP
        self.voice_button.move(int(menu_x - step * 1 * p), 10)
        self.camera_button.move(int(menu_x - step * 2 * p), 10)
        self.text_button.move(int(menu_x - step * 3 * p), 10)

        wide_w = menu_x - self.INPUT_X - self.BTN_GAP
        narrow_w = (menu_x - step * 3) - self.INPUT_X - self.BTN_GAP
        input_w = max(0, int(wide_w + (narrow_w - wide_w) * p))
        self.input.move(self.INPUT_X, 10)
        self.input.setFixedSize(input_w, 46)

        show = (p > 0.03) and self.is_expanded
        self.voice_button.setVisible(show)
        self.camera_button.setVisible(show)
        self.text_button.setVisible(show)

    def _on_buttons_anim_step(self, val):
        self.buttons_expand_progress = float(val)
        self._reposition_buttons()

    def toggle_buttons_menu(self):
        target = 0.0 if self.is_buttons_expanded else 1.0
        self.is_buttons_expanded = not self.is_buttons_expanded
        self.buttons_anim.stop()
        self.buttons_anim.setStartValue(self.buttons_expand_progress)
        self.buttons_anim.setEndValue(target)
        self.buttons_anim.start()

    def _reset_buttons_state(self):
        self.buttons_anim.stop()
        self.is_buttons_expanded = False
        self.buttons_expand_progress = 0.0
        self._reposition_buttons()

    # ============================================================
    # TEXT PANEL — CHỈ ĐỔI CHILD GEOMETRY, ZERO OS WINDOW OP
    # ============================================================
    def toggle_text_panel(self):
        if self.card_anim.state() == QPropertyAnimation.State.Running:
            return
        if not self.is_expanded:
            self._pending_panel_open = True
            self.toggle_mode()
            return
        if self.is_text_panel_open:
            self._close_text_panel()
        else:
            self._open_text_panel()

    def _open_text_panel(self):
        if self.is_text_panel_open:
            return
        if not self.is_expanded:
            self._pending_panel_open = True
            return
        self.clearMask()
        self.is_text_panel_open = True
        self.text_panel.show()
        self._animate_panel_height(self.TEXT_PANEL_HEIGHT)

    def _close_text_panel(self):
        if not self.is_text_panel_open:
            return
        self.clearMask()
        self.is_text_panel_open = False
        self._animate_panel_height(0)

    def _animate_panel_height(self, target):
        self.panel_anim.stop()
        self.panel_anim.setStartValue(self._current_panel_height)
        self.panel_anim.setEndValue(float(target))
        self.panel_anim.start()

    def _on_panel_height_changed(self, val):
        """
        Panel bottom edge LUÔN ở Y = TEXT_PANEL_HEIGHT (220).
        Panel top edge = TEXT_PANEL_HEIGHT - panel_h.
        → Panel "mọc" lên trên. Zero window op.
        """
        panel_h = int(val)
        if panel_h == int(self._current_panel_height):
            return
        self._current_panel_height = float(panel_h)

        panel_y = self.TEXT_PANEL_HEIGHT - panel_h
        self.text_panel.setGeometry(0, panel_y, self.card.width(), panel_h)

    def _on_panel_anim_finished(self):
        if not self.is_text_panel_open and self._current_panel_height < 1:
            self.text_panel.hide()
            self.text_panel.setGeometry(0, self.TEXT_PANEL_HEIGHT, self.card.width(), 0)
        self._update_click_mask()  # ← THÊM (chạy cả 2 trường hợp)

    def _close_panel_instant(self):
        if not self.is_text_panel_open and self._current_panel_height < 1:
            return
        self.panel_anim.stop()
        self.is_text_panel_open = False
        self._current_panel_height = 0.0
        self.text_panel.hide()
        self.text_panel.setGeometry(0, self.TEXT_PANEL_HEIGHT, self.card.width(), 0)

    # ============================================================
    # CARD EXPAND / COLLAPSE — animate card widget, no window op
    # ============================================================
    def toggle_mode(self):
        if self.is_expanded:
            self._close_panel_instant()
            self.clearMask()
            self.add_button.setText("")
            self.input.hide()

            self.camera_button.hide()
            self.voice_button.hide()
            self.text_button.hide()
            self.menu_button.hide()
            self.add_btn_container.show()
            self.fade_anim_add_btn.stop()
            self.fade_anim_add_btn.setStartValue(self.add_btn_strands.opacity)
            self.fade_anim_add_btn.setEndValue(1.0)
            try:
                self.fade_anim_add_btn.finished.disconnect()
            except TypeError:
                pass
            self.fade_anim_add_btn.start()

            self.card_anim.setStartValue(self.card.geometry())
            self.card_anim.setEndValue(self.collapsed_rect)
            self.card_anim.start()
            self.is_expanded = False
        else:
            self.clearMask()  # ← THÊM
            self.add_button.setText("✕")
            self.fade_anim_add_btn.stop()
            self.fade_anim_add_btn.setStartValue(self.add_btn_strands.opacity)
            self.fade_anim_add_btn.setEndValue(0.0)
            try:
                self.fade_anim_add_btn.finished.disconnect()
            except TypeError:
                pass
            self.fade_anim_add_btn.finished.connect(self._on_fade_out_finished)
            self.fade_anim_add_btn.start()

            self.card_anim.setStartValue(self.card.geometry())
            self.card_anim.setEndValue(self.expanded_rect)
            self.card_anim.start()
            self.is_expanded = True

    def _on_fade_out_finished(self):
        if self.is_expanded and self.add_btn_strands.opacity == 0.0:
            self.add_btn_container.hide()

    def _on_anim_finished(self):
        if self.is_expanded:
            self._reset_buttons_state()
            self.input.show()
            self.menu_button.show()
            self.input.setFocus()
            if self._pending_panel_open:
                self._pending_panel_open = False
                self._open_text_panel()  # tự clearMask + sẽ apply mask khi panel xong
            else:
                self._update_click_mask()  # ← THÊM
        else:
            self.add_btn_container.show()
            self._update_click_mask()  # ← THÊM

    def _on_anim_step(self, rect):
        """rect = card geometry mới. Chỉ update children. KHÔNG chạm window."""
        self._layout_inner_widgets(rect.width())
        # Panel đang đóng trong suốt card animation → không cần sync

    def _start_entrance_animation(self):
        self.setWindowOpacity(0.0)
        self.fade_anim = QPropertyAnimation(self, b"windowOpacity")
        self.fade_anim.setDuration(400)
        self.fade_anim.setStartValue(0.0)
        self.fade_anim.setEndValue(1.0)
        self.fade_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.fade_anim.start()

    # ============================================================
    # EVENT FILTER — drag + hover
    # ============================================================
    def eventFilter(self, obj, event):
        if event.type() in (QEvent.Type.MouseMove, QEvent.Type.HoverMove):
            global_pos = event.globalPosition().toPoint()
            card_pos = self.card.mapFromGlobal(global_pos)
            self.card.update_light_target(QPointF(card_pos))

            is_inside = self.card.rect().contains(card_pos)
            if hasattr(self.card, 'is_hovered') and is_inside != self.card.is_hovered:
                self.card.set_hovered(is_inside)
        elif event.type() == QEvent.Type.Leave and obj == self.card:
            if hasattr(self.card, 'set_hovered'):
                self.card.set_hovered(False)

        if event.type() == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
            local_pos = self.mapFromGlobal(event.globalPosition().toPoint())
            if self.card.geometry().contains(local_pos):
                self.drag_start_position = event.globalPosition().toPoint()
                self.drag_position = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
                self.dragging = False
                return False
        elif event.type() == QEvent.Type.MouseMove and (event.buttons() & Qt.MouseButton.LeftButton):
            current_pos = event.globalPosition().toPoint()
            if not self.dragging and (current_pos - self.drag_start_position).manhattanLength() >= 5:
                self.dragging = True
            if self.dragging:
                self.move(current_pos - self.drag_position)
                return True
        elif event.type() == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
            was_dragging = self.dragging
            self.dragging = False
            return was_dragging
        return super().eventFilter(obj, event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
        painter.fillRect(self.rect(), Qt.GlobalColor.transparent)

    # ============================================================
    # TEXT & BUTTON LOGIC
    # ============================================================
    def on_text_changed(self, text):
        self.has_text = bool(text.strip())
        if self.is_listening:
            return
        if self.has_text:
            pixmap = QPixmap(f"{self.path_root}/images/icons8-next-24.png").transformed(
                QTransform().rotate(-90)
            )
            self.voice_button.setIcon(QIcon(pixmap))
        else:
            self.voice_button.setIcon(QIcon(f"{self.path_root}/images/icons8-ai-generated-sound-48-2.png"))

    def on_enter_pressed(self):
        user_input = self.input.text().strip()
        if user_input:
            self.start_pipeline(user_input)

    def on_voice_button_clicked(self):
        if self.has_text and not self.is_listening:
            user_input = self.input.text().strip()
            self.start_pipeline(user_input)
        else:
            self.toggle_mic()

    # ============================================================
    # CAMERA — delegate hoàn toàn cho pipeline
    # ============================================================
    def toggle_camera(self):
        if self.is_camera_active:
            self._stop_camera()
        else:
            self._start_camera()

    def _start_camera(self):
        if self.pipe_line is None or not hasattr(self.pipe_line, 'start_vision'):
            print("[Camera] Pipeline không hỗ trợ start_vision()")
            return
        if self.pipe_line.start_vision():
            self.is_camera_active = True
            self.update_camera_ui_state()
            print("[Camera] ON — Live2D follow user")
        else:
            print("[Camera] Không thể mở camera")

    def _stop_camera(self):
        if self.pipe_line is not None and hasattr(self.pipe_line, 'stop_vision'):
            self.pipe_line.stop_vision()
        self.is_camera_active = False
        self.update_camera_ui_state()
        print("[Camera] OFF — Live2D follow mouse")

    def update_camera_ui_state(self):
        if self.is_camera_active:
            self.camera_button.setStyleSheet("""
                QPushButton { background: #3d5dff; border: none; border-radius: 23px; }
                QPushButton:hover { background: rgba(100, 125, 255, 80); }
            """)
        else:
            self.camera_button.setStyleSheet("""
                QPushButton { background: transparent; border: none; border-radius: 23px; }
                QPushButton:hover { background: rgba(255, 255, 255, 30); }
            """)

    # ============================================================
    # MIC
    # ============================================================
    def toggle_mic(self):
        if self.is_listening:
            self.stop_mic()
        else:
            self.start_mic()

    def start_mic(self):
        if self.mic_input is None:
            try:
                self.mic_input = STTManager()
                AppContext.tts = self.mic_input
            except NameError:
                print("[WARN] STTManager chưa được định nghĩa hoặc import.")
                return
        self.is_listening = True
        self.update_mic_ui_state()
        self.mic_thread = QThread()
        self.mic_worker = MicWorker(self.mic_input)
        self.mic_worker.moveToThread(self.mic_thread)
        self.mic_thread.started.connect(self.mic_worker.run)
        self.mic_worker.text_received.connect(self.on_mic_text_received)
        self.mic_worker.error.connect(self.on_mic_error)
        self.mic_worker.finished.connect(self.mic_thread.quit)
        self.mic_thread.finished.connect(self.mic_worker.deleteLater)
        self.mic_thread.start()

    def stop_mic(self):
        self.is_listening = False
        if self.mic_worker:
            self.mic_worker.stop()
        self.update_mic_ui_state()
        self.on_text_changed(self.input.text())

    def on_mic_text_received(self, text):
        if text:
            self.start_pipeline(text)

    def on_mic_error(self, error):
        print(f"[Mic Error]: {error}")

    def update_mic_ui_state(self):
        if self.is_listening:
            self.voice_button.setIcon(QIcon(f"{self.path_root}/images/icons8-ai-generated-sound-48-2.png"))
            self.voice_button.setStyleSheet("""
                QPushButton {
                    background: #3d5dff; border: none; color: rgba(255,255,255,180);
                    font-size: 24px; border-radius: 23px; font-weight: bold;
                }
                QPushButton:hover { background: rgba(100, 125, 255, 30); color: #ffffff; }
            """)
            self.input.clear()
            self.input.setPlaceholderText("Đang nghe liên tục... (Nhấn để tắt)")
            self.input.setEnabled(False)
        else:
            self.voice_button.setStyleSheet("""
                QPushButton {
                    background: transparent; border: none; color: rgba(255,255,255,180);
                    font-size: 24px; border-radius: 23px; font-weight: bold;
                }
                QPushButton:hover { background: rgba(255, 255, 255, 30); color: #ffffff; }
            """)
            self.input.setPlaceholderText("Hỏi bất kỳ điều gì...")
            self.input.setEnabled(True)

    # ============================================================
    # STREAMING HOOKS
    # ============================================================
    def _setup_stream_hooks(self):
        try:
            AppContext.llm_token_callback = self.feed_llm_token
            AppContext.llm_stream_start_callback = self.feed_llm_stream_start
            AppContext.llm_stream_end_callback = self.feed_llm_stream_end
        except Exception as e:
            print(f"[Stream] Không set được AppContext.*_callback: {e}")

        if self.pipe_line is None:
            return
        hooked = False
        for attr in ("token_callback", "on_token", "stream_callback", "llm_token_callback"):
            if hasattr(self.pipe_line, attr):
                try:
                    setattr(self.pipe_line, attr, self.feed_llm_token)
                    print(f"[Stream] Hooked pipe_line.{attr}")
                    hooked = True
                except Exception:
                    pass
        if not hooked:
            print("[Stream] Không tìm thấy hook tự động. "
                  "Hãy gọi AppContext.llm_token_callback(token) trong pipeline.")

    def feed_llm_token(self, token: str):
        if token:
            self.sig_llm_token.emit(token)

    def feed_llm_stream_start(self):
        self.sig_llm_stream_start.emit()

    def feed_llm_stream_end(self):
        self.sig_llm_stream_end.emit()

    def _on_llm_stream_start(self):
        self._is_streaming = True
        self._streamed_this_round = True
        self._last_llm_text = ""
        self.text_panel.clear()
        if self.is_expanded and not self.is_text_panel_open:
            self._open_text_panel()

    def _on_llm_token(self, token: str):
        if not token:
            return
        te = self.text_panel.text_edit
        sb = te.verticalScrollBar()
        auto_scroll = sb.value() >= sb.maximum() - 30
        te.moveCursor(QTextCursor.MoveOperation.End)
        te.insertPlainText(token)
        if auto_scroll:
            sb.setValue(sb.maximum())
        self._last_llm_text += token

    def _on_llm_stream_end(self):
        self._is_streaming = False

    # ============================================================
    # PIPELINE
    # ============================================================
    def start_pipeline(self, user_input):
        if not user_input:
            return
        if self.thread_pipeline is not None and self.thread_pipeline.isRunning():
            print("[WARN] Pipeline đang bận xử lý yêu cầu trước, bỏ qua.")
            return
        if self.pipeline_future is not None and not self.pipeline_future.done():
            self.pipeline_future.cancel()
        self.user_interrupt.emit()

        self._streamed_this_round = False

        # Không wrap các special command bằng vision context
        lower = user_input.strip().lower()
        is_special = (
            lower in ("q", "exit", "quit", "h", "help")
            or lower.startswith("/add ")
        )

        final_prompt = user_input
        if (
            not is_special
            and self.is_camera_active
            and AppContext.vision is not None
            and not user_input.startswith("[System Notice")
        ):
            vision_context = AppContext.vision.get_context_prompt()
            final_prompt = f"{user_input}\n[System Notice: Camera is ON. Context: {vision_context}]"

        print(f"[Input Trigger] {final_prompt[:80]}...")

        self.input.clear()
        if self.is_listening:
            self.input.setPlaceholderText("Đang xử lý...")
        else:
            self.input.setEnabled(False)

        self.thread_pipeline = QThread()
        self.worker_pipeline = PipelineWorker(self.pipe_line, final_prompt)
        self.worker_pipeline.moveToThread(self.thread_pipeline)

        self.thread_pipeline.started.connect(self.worker_pipeline.run)
        self.worker_pipeline.finished.connect(self.on_pipeline_finished)
        self.worker_pipeline.error.connect(self.on_pipeline_error)
        self.worker_pipeline.finished.connect(self.thread_pipeline.quit)
        self.worker_pipeline.error.connect(self.thread_pipeline.quit)
        self.thread_pipeline.finished.connect(self.worker_pipeline.deleteLater)
        self.thread_pipeline.finished.connect(self.on_thread_pipeline_finished)
        self.thread_pipeline.start()

    def on_pipeline_finished(self, result):
        self.pipeline_future = result
        if result is not None and hasattr(result, "add_done_callback"):
            result.add_done_callback(self._on_pipeline_future_done)
        if not self.is_listening:
            self.input.setEnabled(True)
            self.input.setFocus()
            self.input.setPlaceholderText("Hỏi bất kỳ điều gì...")
        else:
            self.input.setPlaceholderText("Đang nghe liên tục... (Nhấn để tắt)")

    def _on_pipeline_future_done(self, future):
        try:
            result = future.result()
        except Exception as e:
            print(f"[Pipeline Result Error] {e}")
            return
        text = self._extract_response_text(result)
        if text:
            if not self._streamed_this_round:
                self.sig_llm_token.emit(text)
                QTimer.singleShot(0, lambda t=text: self._ensure_panel_shows(t))

    def _ensure_panel_shows(self, text: str):
        if self._streamed_this_round:
            return
        self._last_llm_text = text
        self.text_panel.set_text(text)

    @staticmethod
    def _extract_response_text(result) -> str:
        if result is None:
            return ""
        if isinstance(result, str):
            return result.strip()
        if isinstance(result, dict):
            for key in ("text", "response", "message", "content", "output", "answer"):
                if key in result and result[key]:
                    return str(result[key]).strip()
            return str(result).strip()
        for attr in ("text", "response", "message", "content", "output"):
            try:
                val = getattr(result, attr, None)
                if val:
                    return str(val).strip()
            except Exception:
                pass
        return str(result).strip()

    def on_pipeline_error(self, error):
        print("[PIP Error]:", repr(error))
        self._is_streaming = False
        if not self.is_listening:
            self.input.setEnabled(True)
            self.input.setFocus()
            self.input.setPlaceholderText("Hỏi bất kỳ điều gì...")

    def on_thread_pipeline_finished(self):
        print("[PIP] Tiến trình xử lý AI kết thúc.")


if __name__ == "__main__":
    fmt = QSurfaceFormat()
    fmt.setAlphaBufferSize(8)
    QSurfaceFormat.setDefaultFormat(fmt)
    QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_UseDesktopOpenGL, True)
    QSurfaceFormat.setDefaultFormat(_default_surface_format())
    app = QApplication(sys.argv)
    window = TrueLiquidWidget()
    window.show()
    sys.exit(app.exec())