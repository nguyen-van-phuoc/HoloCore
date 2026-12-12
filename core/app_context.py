"""
core/app_context.py

Central registry cho toàn bộ module HoloCore.

Thay đổi chính so với bản cũ:
- Vision KHÔNG auto-start camera trong init()
- Cung cấp start_vision() / stop_vision() / is_vision_running()
  cho UI gọi khi user toggle camera
- stop_vision() là SOFT stop (chỉ đóng camera, giữ model loaded)
- shutdown() là HARD stop (đóng camera + release detector + close memory)
"""
import os
import gc
import sys
import time
import threading

import torch

import core.config as config
from ollama import AsyncClient
from mcp import StdioServerParameters
from memory.memory_long import Memory
from llm.auto_response import AutoResponse
from tts.manager_voice import VoiceManager
from memory.momory_short import MemoryShort
from llm.prompt_manager import PromptManager
from memory.memory_rag import MemoryRAGSystem
from tools.mcp_manager import MCPManager
from live.live2d.lip_sync_state import LipSyncState
from vision.visual_perception import VisualPerception


# =====================================================================
# VISION RUNNER — thread đọc camera, có thể start/stop nhiều lần
# =====================================================================
class _VisionRunner:
    """
    Thread nền đọc camera, gọi vision.perceive(frame).
    Có thể start/stop nhiều lần mà không cần tạo lại VisualPerception.

    - start(): mở camera + chạy thread
    - stop(): dừng thread + đóng camera (soft, KHÔNG release detector)
    """

    def __init__(self, vision: VisualPerception, target_fps: int = 30):
        self.vision = vision
        self.target_fps = max(5, min(60, target_fps))
        self._interval = 1.0 / self.target_fps
        self._running = False
        self._thread: threading.Thread | None = None
        self._latest_frame = None
        self._latest_bbox = None
        self._lock = threading.Lock()

    def start(self) -> bool:
        if self._running:
            return True
        if not self.vision.open_camera():
            print("[Vision] ❌ Không mở được camera")
            return False
        self._running = True
        self._thread = threading.Thread(
            target=self._loop, name="VisionRunner", daemon=True
        )
        self._thread.start()
        print(f"[Vision] ✅ Camera mở, chạy {self.target_fps} FPS")
        return True

    def stop(self) -> None:
        """Dừng thread + đóng camera. Giữ instance để start lại nhanh."""
        if not self._running:
            return
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        # Soft close: chỉ đóng camera, reset tracking state
        self.vision.close_camera()
        print("[Vision] Camera stopped (model vẫn loaded)")

    def _loop(self) -> None:
        while self._running:
            t0 = time.time()
            frame = self.vision.read_frame()
            if frame is None:
                time.sleep(0.05)
                continue
            _, bbox = self.vision.perceive(frame)
            with self._lock:
                self._latest_frame = frame
                self._latest_bbox = bbox
            elapsed = time.time() - t0
            if elapsed < self._interval:
                time.sleep(self._interval - elapsed)

    def get_latest_frame(self):
        """Debug: trả về (frame, bbox) mới nhất."""
        with self._lock:
            return self._latest_frame, self._latest_bbox


# =====================================================================
# APP CONTEXT
# =====================================================================
class AppContext:
    # --- Modules ---
    voice = None
    lip_sync_state = None
    tts = None
    stt = None
    vision = None
    vision_runner = None
    memory_long = None
    memory_short = None
    memory_rag = None
    prompt_manager = None
    auto_response = None
    client = None
    params = None
    mcp = None

    # --- Vision event routing ---
    vision_event_handler = None

    _init_lock = threading.Lock()
    _initialized = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    @classmethod
    def init(cls):
        with cls._init_lock:
            if cls._initialized:
                print("[AppContext] Đã khởi tạo rồi — bỏ qua")
                return

            cls.collect()

            # 1. Âm thanh & Lipsync
            cls.voice = VoiceManager()
            cls.lip_sync_state = LipSyncState()

            # 2. Vision — tạo instance (load model MediaPipe + warmup DeepFace)
            #    NHƯNG KHÔNG mở camera. Camera chờ user bấm nút.
            if os.getenv("DISABLE_VISION") == "1":
                print("[AppContext] Vision bị tắt bởi DISABLE_VISION=1")
                cls.vision = None
                cls.vision_runner = None
            else:
                cls.vision = VisualPerception(
                    db_path=f"{config.BASE_DIR}/vision/known_faces",
                    llm_callback=cls.handle_visual_event,
                )
                cls.vision_runner = None  # ← camera CHƯA mở

            # 3. Memory
            cls.memory_long = Memory(
                index_file=config.MEMORY_INDEX,
                data_file=config.MEMORY_JSON,
                model_name=config.EMBED_MODEL_MEMORY,
            )
            cls.memory_short = MemoryShort()
            cls.memory_rag = MemoryRAGSystem(
                embed_model=config.EMBED_MODEL_RAG,
                path=config.PATH_RAG_DB,
            )

            # 4. Prompt & Auto response
            cls.prompt_manager = PromptManager()
            cls.auto_response = AutoResponse()

            # 5. LLM & MCP
            cls.client = AsyncClient(host=config.OLLAMA_BASE_URL)
            env = os.environ.copy()
            env["PYTHONPATH"] = str(config.BASE_DIR)
            env["TF_CPP_MIN_LOG_LEVEL"] = "3"
            env["TF_ENABLE_ONEDNN_OPTS"] = "0"
            env["DEEPFACE_LOG_LEVEL"] = "50"
            cls.params = StdioServerParameters(
                command=sys.executable,
                args=["-m", "tools.server"],
                env=env,
            )
            cls.mcp = MCPManager(cls.params)

            cls._initialized = True
            print("[AppContext] Hệ thống đã sẵn sàng! (camera chưa bật)")

    @classmethod
    def shutdown(cls):
        print("[AppContext] Đang tắt...")
        cls.vision_event_handler = None

        # 1. Stop vision thread + đóng camera (soft)
        if cls.vision_runner is not None:
            cls.vision_runner.stop()
            cls.vision_runner = None

        # 2. Release detector + worker DeepFace (hard)
        if cls.vision is not None:
            try:
                cls.vision.release()
            except Exception as e:
                print(f"[Shutdown] vision: {e}")
            cls.vision = None

        # 3. Memory
        if cls.memory_long is not None:
            try:
                cls.memory_long.close()
            except Exception as e:
                print(f"[Shutdown] memory_long: {e}")
            cls.memory_long = None

        cls.collect()
        cls._initialized = False
        print("[AppContext] Đã tắt")

    # ------------------------------------------------------------------
    # Vision start/stop (do UI gọi)
    # ------------------------------------------------------------------
    @classmethod
    def start_vision(cls, target_fps: int = 30) -> bool:
        """
        Bật camera + vision thread. Gọi khi user bấm nút camera / toggle tracking.
        Trả về True nếu camera mở được.
        """
        if cls.vision is None:
            print("[Vision] Chưa khởi tạo (DISABLE_VISION=1?) — không thể bật")
            return False
        if cls.vision_runner is not None and cls.vision_runner._running:
            return True  # đã chạy
        if cls.vision_runner is None:
            cls.vision_runner = _VisionRunner(cls.vision, target_fps=target_fps)
        return cls.vision_runner.start()

    @classmethod
    def stop_vision(cls) -> None:
        """Tắt camera. Instance vẫn giữ → bật lại < 100ms."""
        if cls.vision_runner is not None:
            cls.vision_runner.stop()
            # Giữ instance để start lại nhanh; chỉ set None khi shutdown()
        print("[Vision] Đã tắt camera")

    @classmethod
    def is_vision_running(cls) -> bool:
        return cls.vision_runner is not None and cls.vision_runner._running

    # ------------------------------------------------------------------
    # Vision events
    # ------------------------------------------------------------------
    @classmethod
    def register_vision_handler(cls, handler):
        """Pipeline gọi hàm này để nhận event vision trên asyncio loop của nó."""
        cls.vision_event_handler = handler
        print("[AppContext] Đã đăng ký vision handler")

    @classmethod
    def handle_visual_event(cls, event_type: str, message: str):
        """Callback được Vision thread gọi. KHÔNG block ở đây."""
        print(f"[Visual Event - {event_type}] {message}")

        if cls.vision_event_handler is not None:
            try:
                cls.vision_event_handler(event_type, message)
                return
            except Exception as e:
                print(f"[Visual Event] Handler error: {e}")

        if cls.auto_response is not None and hasattr(cls.auto_response, "trigger_event"):
            try:
                cls.auto_response.trigger_event(event_type, message)
            except Exception as e:
                print(f"[Visual Event] auto_response: {e}")

    # ------------------------------------------------------------------
    # Memory utilities
    # ------------------------------------------------------------------
    @classmethod
    def collect(cls):
        gc.collect()
        print("[RAM] Cleared")
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
                print("[VRAM] Cleared")
            except Exception as e:
                print(f"[VRAM] Cleanup failed: {e}")