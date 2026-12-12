import os
import contextlib
import io
import logging
import warnings

# QUAN TRỌNG: set trước khi TF/DeepFace được load
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_VLOG_LEVEL", "3")
warnings.filterwarnings("ignore")

import time
import threading
import queue
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Optional, Tuple, Callable, List

from types import SimpleNamespace

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from deepface import DeepFace

# ============================================================
# CONFIG
# ============================================================
EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

EMOTION_WEIGHTS = np.array(
    [1.05, 0.85, 1.05, 1.20, 1.05, 1.10, 0.70], dtype=np.float32
)

EMOTION_CONF_THRESHOLD = 0.40
EVENT_EMOTION_CONF_THRESHOLD = 0.45
IDENTITY_SIM_THRESHOLD = 0.60
TRACK_STABLE_FRAMES = 3
DETECT_MAX_WIDTH = 480
IDENTITY_CACHE_TTL = 60.0
FACE_PAD_EMOTION = 0.15
FACE_PAD_IDENTITY = 0.25

APPEAR_IDENTITY_WINDOW = 1.5
LATE_IDENTITY_WINDOW = 6.0

EMOTION_DURATION_FAST = 5.0
EMOTION_DURATION_SLOW = 8.0

# === MỚI: chỉ coi user "biến mất" sau 30s vắng mặt ===
ABSENT_THRESHOLD = 30.0


# Silence mọi logger ồn ào từ DeepFace/TF
for _lg_name in ("deepface", "tensorflow", "tf_keras", "keras",
                 "absl", "h5py", "matplotlib"):
    logging.getLogger(_lg_name).setLevel(logging.ERROR)


@contextlib.contextmanager
def _silence_deepface():
    root = logging.getLogger()
    old_level = root.level
    root.setLevel(logging.ERROR)
    try:
        with contextlib.redirect_stdout(io.StringIO()), \
             contextlib.redirect_stderr(io.StringIO()):
            yield
    finally:
        root.setLevel(old_level)


def _deepface_represent(img, model_name: str = "Facenet"):
    """Wrapper DeepFace.represent — bỏ silent=, chặn log."""
    with _silence_deepface():
        return DeepFace.represent(
            img_path=img,
            model_name=model_name,
            enforce_detection=False,
            detector_backend="skip",
        )


@dataclass
class VisualState:
    user_present: bool = False
    face_count: int = 0
    user_position: str = "center"
    face_x: float = 0.0
    face_y: float = 0.0
    face_width: float = 0.0
    face_height: float = 0.0
    user_name: str = "Unknown"
    user_id: int = -1
    emotion: str = "neutral"
    emotion_conf: float = 0.0
    identity_conf: float = 0.0


@dataclass
class _IdentityCache:
    names: List[str] = field(default_factory=list)
    embeddings: Optional[np.ndarray] = None
    last_build: float = 0.0
    dir_mtime: float = -1.0


class VisualPerception:
    def __init__(
        self,
        camera_index: int = 0,
        smoothing: float = 0.3,
        db_path: str = "vision/known_faces",
        llm_callback: Optional[Callable[[str, str], None]] = None,
    ):
        self.camera_index = camera_index
        self.smoothing = float(np.clip(smoothing, 0.05, 1.0))
        self.camera: Optional[cv2.VideoCapture] = None

        # --- STATE ---
        self.state = VisualState()
        self._state_lock = threading.Lock()
        self._gen = 0

        # --- DEEPFACE ---
        self.db_path = db_path
        os.makedirs(self.db_path, exist_ok=True)

        self.recognized_name = "Unknown"
        self.current_emotion = "neutral"
        self.current_emotion_conf = 0.0
        self.current_identity_conf = 0.0

        self._analysis_lock = threading.Lock()
        self.is_analyzing = False

        self.last_analysis_time = 0.0
        self.last_identity_time = 0.0
        self.analysis_interval = 0.35
        self.identity_interval = 4.0
        self.min_face_px = 64

        # --- SMOOTHING ---
        self.emotion_probs: Optional[np.ndarray] = None
        self.emotion_alpha = 0.35
        self.switch_margin = 0.12
        self.smooth_x = self.smooth_y = self.smooth_w = self.smooth_h = None

        # --- TRACKING ---
        self._track_bbox: Optional[Tuple[int, int, int, int]] = None
        self._track_miss: int = 0
        self._track_id_counter: int = 0
        self._track_id: int = -1
        self._track_stable: int = 0
        self.lost_grace = 0.8
        self.last_seen_time: Optional[float] = None

        # --- LLM EVENTS ---
        self.llm_callback = llm_callback
        self.last_known_user: Optional[str] = None
        self.tracked_emotion: str = "neutral"
        self.emotion_start_time: float = 0.0
        self.emotion_triggered: bool = False

        # --- APPEARANCE / ABSENCE ---
        self._was_present: bool = False
        self._appear_time: float = 0.0
        self._pending_appear: bool = False
        self._stranger_greeted: bool = False

        # MỚI: grace period 30s cho user_left
        self._absent_since: Optional[float] = None
        self._user_left_fired: bool = False

        # --- DEBUG SNAPSHOT (cho VisionDebugOverlay) ---
        self.latest_frame: Optional[np.ndarray] = None
        self.latest_bbox: Any = None

        # --- IDENTITY CACHE ---
        self._id_cache = _IdentityCache()
        self._id_cache_lock = threading.Lock()

        # --- MEDIAPIPE ---
        self.model_path = "blaze_face_short_range.tflite"
        self._ensure_model_exists()
        base_options = python.BaseOptions(model_asset_path=self.model_path)
        options = vision.FaceDetectorOptions(
            base_options=base_options, min_detection_confidence=0.5
        )
        self.face_detector = vision.FaceDetector.create_from_options(options)

        # --- WORKER THREAD ---
        self._running = True
        self._analysis_queue: "queue.Queue[Optional[tuple]]" = queue.Queue(maxsize=2)
        self._worker = threading.Thread(
            target=self._analysis_worker, daemon=True
        )
        self._worker.start()

        threading.Thread(target=self._warmup, daemon=True).start()

    # =====================================================================
    # PUBLIC API
    # =====================================================================
    def get_live2d_coords(self) -> Tuple[float, float]:
        with self._state_lock:
            if not self.state.user_present:
                return 0.0, 0.0
            return self.state.face_x, self.state.face_y

    def get_context_prompt(self) -> str:
        with self._state_lock:
            if not self.state.user_present:
                return "Hiện tại không có ai trong khung hình."
            name = self.state.user_name
            emo = self.state.emotion
            pos = self.state.user_position
            conf = self.state.emotion_conf

        person_desc = (
            "Một người lạ mặt"
            if name in ("Unknown", "Stranger")
            else f"Người dùng quen thuộc tên là '{name}'"
        )
        pos_vn = {
            "left": "bên trái",
            "right": "bên phải",
            "center": "chính diện",
        }.get(pos, pos)
        conf_note = "" if conf >= EMOTION_CONF_THRESHOLD else " (chưa chắc chắn)"
        return (
            f"{person_desc} đang đứng ở vị trí {pos_vn} trong khung hình, "
            f"với biểu cảm khuôn mặt là '{emo}'{conf_note}."
        )

    def get_current_state(self) -> VisualState:
        with self._state_lock:
            return VisualState(**self.state.__dict__)

    # =====================================================================
    # SETUP / CAMERA
    # =====================================================================
    def _ensure_model_exists(self):
        if not os.path.exists(self.model_path):
            url = (
                "https://storage.googleapis.com/mediapipe-models/face_detector/"
                "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
            )
            urllib.request.urlretrieve(url, self.model_path)

    def _warmup(self):
        try:
            dummy = np.zeros((224, 224, 3), dtype=np.uint8)
            with _silence_deepface():
                DeepFace.analyze(
                    img_path=dummy,
                    actions=["emotion"],
                    detector_backend="skip",
                    enforce_detection=False,
                    silent=True,
                )
        except Exception:
            pass

    def open_camera(self) -> bool:
        if self.camera is not None and self.camera.isOpened():
            return True
        self.camera = cv2.VideoCapture(self.camera_index)
        if self.camera.isOpened():
            self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return self.camera.isOpened()

    def read_frame(self):
        if self.camera is None or not self.camera.isOpened():
            return None
        ok, frame = self.camera.read()
        return frame if ok else None

    # =====================================================================
    # DETECTION + TRACKING
    # =====================================================================
    def _detect_face(self, frame) -> Tuple[Optional[Any], int]:
        h, w = frame.shape[:2]
        scale = 1.0
        if w > DETECT_MAX_WIDTH:
            scale = DETECT_MAX_WIDTH / w
            small = cv2.resize(
                frame,
                (DETECT_MAX_WIDTH, int(h * scale)),
                interpolation=cv2.INTER_AREA,
            )
        else:
            small = frame

        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.face_detector.detect(mp_image)

        if not result.detections:
            return None, 0

        largest = max(
            result.detections,
            key=lambda d: d.bounding_box.width * d.bounding_box.height,
        ).bounding_box

        if scale != 1.0:
            inv = 1.0 / scale
            largest = SimpleNamespace(
                origin_x=int(largest.origin_x * inv),
                origin_y=int(largest.origin_y * inv),
                width=int(largest.width * inv),
                height=int(largest.height * inv),
            )
        return largest, len(result.detections)

    @staticmethod
    def _iou(a, b) -> float:
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        x1 = max(ax, bx); y1 = max(ay, by)
        x2 = min(ax + aw, bx + bw); y2 = min(ay + ah, by + bh)
        iw = max(0, x2 - x1); ih = max(0, y2 - y1)
        inter = iw * ih
        union = aw * ah + bw * bh - inter + 1e-9
        return inter / union

    def _update_tracking(self, bbox) -> None:
        cur = (
            int(bbox.origin_x), int(bbox.origin_y),
            int(bbox.width), int(bbox.height),
        )
        if self._track_bbox is None:
            self._track_bbox = cur
            self._track_miss = 0
            self._track_stable = 1
            return

        iou = self._iou(self._track_bbox, cur)
        if iou > 0.3:
            self._track_bbox = cur
            self._track_miss = 0
            self._track_stable += 1
            if self._track_stable >= TRACK_STABLE_FRAMES and self._track_id < 0:
                self._track_id_counter += 1
                self._track_id = self._track_id_counter
        else:
            self._track_miss += 1
            if self._track_miss >= 5:
                self._track_bbox = cur
                self._track_miss = 0
                self._track_stable = 1
                self._track_id = -1

    @staticmethod
    def _crop(frame, bbox, pad_ratio: float) -> np.ndarray:
        h_frame, w_frame = frame.shape[:2]
        x, y = int(bbox.origin_x), int(bbox.origin_y)
        w, h = int(bbox.width), int(bbox.height)
        pad_w, pad_h = int(w * pad_ratio), int(h * pad_ratio)
        x1, y1 = max(0, x - pad_w), max(0, y - pad_h)
        x2, y2 = min(w_frame, x + w + pad_w), min(h_frame, y + h + pad_h)
        return frame[y1:y2, x1:x2].copy()

    # =====================================================================
    # EMOTION
    # =====================================================================
    def _update_emotion(self, scores: dict, gen: int):
        raw = np.array([scores.get(e, 0.0) for e in EMOTIONS], dtype=np.float32)
        raw = raw / (raw.sum() + 1e-9)
        p = raw * EMOTION_WEIGHTS
        p /= p.sum() + 1e-9

        with self._state_lock:
            if gen != self._gen:
                return
            a = self.emotion_alpha
            self.emotion_probs = (
                p if self.emotion_probs is None
                else (1 - a) * self.emotion_probs + a * p
            )

            top = int(self.emotion_probs.argmax())
            top_conf = float(self.emotion_probs[top])
            cur = (
                EMOTIONS.index(self.current_emotion)
                if self.current_emotion in EMOTIONS
                else None
            )

            if cur is None:
                self.current_emotion = EMOTIONS[top]
                self.current_emotion_conf = top_conf
            elif (
                top != cur
                and self.emotion_probs[top] - self.emotion_probs[cur]
                > self.switch_margin
                and top_conf >= EMOTION_CONF_THRESHOLD
            ):
                self.current_emotion = EMOTIONS[top]
                self.current_emotion_conf = top_conf
            else:
                self.current_emotion_conf = float(
                    self.emotion_probs[EMOTIONS.index(self.current_emotion)]
                )

            self.state.emotion = self.current_emotion
            self.state.emotion_conf = self.current_emotion_conf

    # =====================================================================
    # IDENTITY
    # =====================================================================
    def _dir_mtime(self) -> float:
        try:
            return os.path.getmtime(self.db_path)
        except OSError:
            return 0.0

    def _build_identity_cache_if_needed(self):
        now = time.time()
        current_mtime = self._dir_mtime()

        with self._id_cache_lock:
            fresh = (
                self._id_cache.embeddings is not None
                and self._id_cache.dir_mtime == current_mtime
                and (now - self._id_cache.last_build) < IDENTITY_CACHE_TTL
            )
            if fresh:
                return

            user_embs: dict = {}
            if os.path.isdir(self.db_path):
                for fname in os.listdir(self.db_path):
                    fpath = os.path.join(self.db_path, fname)
                    if not os.path.isfile(fpath):
                        continue
                    try:
                        rep = _deepface_represent(fpath)
                        if not rep:
                            continue
                        emb = np.asarray(rep[0]["embedding"], dtype=np.float32)
                        name = os.path.splitext(fname)[0].split("_")[0]
                        user_embs.setdefault(name, []).append(emb)
                    except Exception:
                        continue

            if user_embs:
                names = list(user_embs.keys())
                embs = np.vstack([np.mean(user_embs[n], axis=0) for n in names])
                embs /= np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9
                self._id_cache.names = names
                self._id_cache.embeddings = embs
            else:
                self._id_cache.names = []
                self._id_cache.embeddings = None

            self._id_cache.last_build = now
            self._id_cache.dir_mtime = current_mtime

    def _identify(self, identity_crop) -> Tuple[str, float]:
        try:
            self._build_identity_cache_if_needed()
            with self._id_cache_lock:
                names = list(self._id_cache.names)
                embs = self._id_cache.embeddings
            if embs is None or not names:
                return "Stranger", 0.0

            rep = _deepface_represent(identity_crop)
            if not rep:
                return "Stranger", 0.0
            q = np.asarray(rep[0]["embedding"], dtype=np.float32)
            q /= np.linalg.norm(q) + 1e-9

            sims = embs @ q
            best = int(np.argmax(sims))
            best_sim = float(sims[best])
            if best_sim >= IDENTITY_SIM_THRESHOLD:
                return names[best], best_sim
        except Exception:
            pass
        return "Stranger", 0.0

    # =====================================================================
    # WORKER
    # =====================================================================
    def _analysis_worker(self):
        while self._running:
            try:
                task = self._analysis_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if task is None:
                break
            emotion_crop, identity_crop, gen = task
            try:
                with _silence_deepface():
                    res = DeepFace.analyze(
                        img_path=emotion_crop,
                        actions=["emotion"],
                        detector_backend="skip",
                        enforce_detection=False,
                        silent=True,
                    )
                scores = (
                    res[0]["emotion"] if isinstance(res, list) else res["emotion"]
                )
                self._update_emotion(scores, gen)

                if identity_crop is not None:
                    name, sim = self._identify(identity_crop)
                    with self._state_lock:
                        if gen != self._gen:
                            continue
                        current = self.recognized_name
                        if (
                            name in ("Unknown", "Stranger")
                            and current not in ("Unknown", "Stranger")
                        ):
                            pass
                        elif name == current:
                            self.current_identity_conf = sim
                        elif sim >= IDENTITY_SIM_THRESHOLD:
                            self.recognized_name = name
                            self.current_identity_conf = sim
            except Exception as e:
                print(f"[Analysis Error] {e}")
            finally:
                with self._analysis_lock:
                    self.is_analyzing = False

    def _maybe_start_analysis(self, frame, bbox, now: float):
        if bbox.width < self.min_face_px:
            return
        with self._analysis_lock:
            if self.is_analyzing:
                return
            if now - self.last_analysis_time < self.analysis_interval:
                return
            self.is_analyzing = True

        emotion_crop = self._crop(frame, bbox, FACE_PAD_EMOTION)
        if emotion_crop.size == 0:
            with self._analysis_lock:
                self.is_analyzing = False
            return

        self.last_analysis_time = now
        identity_crop = None
        if now - self.last_identity_time > self.identity_interval:
            self.last_identity_time = now
            identity_crop = self._crop(frame, bbox, FACE_PAD_IDENTITY)

        try:
            self._analysis_queue.put_nowait(
                (emotion_crop, identity_crop, self._gen)
            )
        except queue.Full:
            with self._analysis_lock:
                self.is_analyzing = False

    # =====================================================================
    # RESET
    # =====================================================================
    def _reset_tracking(self):
        self.smooth_x = self.smooth_y = self.smooth_w = self.smooth_h = None
        self._track_bbox = None
        self._track_miss = 0
        self._track_stable = 0
        self._track_id = -1
        with self._state_lock:
            self._gen += 1
            self.recognized_name = "Unknown"
            self.current_emotion = "neutral"
            self.current_emotion_conf = 0.0
            self.current_identity_conf = 0.0
            self.emotion_probs = None
        self.last_identity_time = 0.0
        self.last_seen_time = None

    # =====================================================================
    # LLM EVENTS
    # =====================================================================
    def _trigger_llm(self, event_type: str, message: str):
        if self.llm_callback is not None:
            threading.Thread(
                target=self.llm_callback,
                args=(event_type, message),
                daemon=True,
            ).start()

    def _check_events(self, now: float):
        with self._state_lock:
            current_user = self.state.user_name
            current_emotion = self.state.emotion
            emo_conf = self.state.emotion_conf
            user_present = self.state.user_present

        is_known_now = (current_user not in ("Unknown", "Stranger")) and user_present
        was_present = self._was_present

        # ============ A. User vừa xuất hiện (False → True) ============
        if user_present and not was_present:
            returning_within_grace = (
                self._absent_since is not None
                and not self._user_left_fired
            )
            if returning_within_grace:
                # Quay lại <30s → KHÔNG chào lại
                self._absent_since = None
                self._pending_appear = False
                self._stranger_greeted = False
                print("[Vision] User returned within grace → skip greeting")
            else:
                # Xuất hiện mới (mở app lần đầu hoặc sau >30s vắng)
                self._absent_since = None
                self._user_left_fired = False
                self._appear_time = now
                self.last_known_user = None
                self._pending_appear = True
                self._stranger_greeted = False

        # ============ B. Pending appearance — chờ identity ============
        if self._pending_appear and user_present:
            if is_known_now:
                self._trigger_llm(
                    "user_entered",
                    f"Người dùng quen tên '{current_user}' vừa vào khung hình.",
                )
                self.last_known_user = current_user
                self._pending_appear = False
            elif now - self._appear_time >= APPEAR_IDENTITY_WINDOW:
                self._trigger_llm(
                    "stranger_entered",
                    "Có một người lạ vừa xuất hiện trong khung hình.",
                )
                self._pending_appear = False
                self._stranger_greeted = True

        # ============ C. Identity resolve muộn ============
        if (
            self._stranger_greeted
            and is_known_now
            and self.last_known_user is None
            and (now - self._appear_time) < LATE_IDENTITY_WINDOW
        ):
            self._trigger_llm(
                "user_identified",
                f"Đã nhận ra người dùng quen tên '{current_user}'.",
            )
            self.last_known_user = current_user

        # ============ D. User vừa mất (True → False) ============
        if not user_present and was_present:
            self._absent_since = now
            self._pending_appear = False
            self._stranger_greeted = False
            # KHÔNG clear last_known_user — chờ 30s

        # ============ E. Vắng ≥30s → fire user_left 1 lần ============
        if not user_present and self._absent_since is not None:
            if (
                (now - self._absent_since) >= ABSENT_THRESHOLD
                and not self._user_left_fired
            ):
                if self.last_known_user:
                    self._trigger_llm(
                        "user_left",
                        f"Người dùng '{self.last_known_user}' đã vắng mặt "
                        f"hơn {int(ABSENT_THRESHOLD)} giây.",
                    )
                self.last_known_user = None
                self._user_left_fired = True

        self._was_present = user_present

        # ============ F. Cảm xúc kéo dài ============
        if (
            current_emotion not in ("neutral", "Unknown")
            and emo_conf >= EVENT_EMOTION_CONF_THRESHOLD
            and user_present
        ):
            if current_emotion != self.tracked_emotion:
                self.tracked_emotion = current_emotion
                self.emotion_start_time = now
                self.emotion_triggered = False
            else:
                duration = now - self.emotion_start_time
                threshold = (
                    EMOTION_DURATION_FAST
                    if current_emotion in ("happy", "sad", "angry")
                    else EMOTION_DURATION_SLOW
                )
                if not self.emotion_triggered and duration >= threshold:
                    user_context = (
                        f"Người dùng '{current_user}'"
                        if is_known_now
                        else "Người dùng"
                    )
                    self._trigger_llm(
                        "emotion_alert",
                        f"{user_context} đang có biểu cảm '{current_emotion}' "
                        f"kéo dài hơn {int(threshold)} giây. "
                        f"Hãy hỏi thăm hoặc phản ứng phù hợp.",
                    )
                    self.emotion_triggered = True
        else:
            self.tracked_emotion = "neutral"
            self.emotion_start_time = now
            self.emotion_triggered = False

    # =====================================================================
    # PERCEIVE
    # =====================================================================
    def perceive(self, frame) -> Tuple[VisualState, Any]:
        if frame is None:
            return self.get_current_state(), None

        now = time.time()
        bbox, face_count = self._detect_face(frame)

        # Snapshot cho debug overlay
        self.latest_frame = frame
        self.latest_bbox = bbox

        if bbox is not None:
            self.last_seen_time = now
            self._update_tracking(bbox)

            h_frame, w_frame = frame.shape[:2]
            rel_xmin = bbox.origin_x / w_frame
            rel_ymin = bbox.origin_y / h_frame
            rel_width = bbox.width / w_frame
            rel_height = bbox.height / h_frame

            norm_x = float(np.clip((rel_xmin + rel_width / 2) * 2 - 1, -1, 1))
            norm_y = float(np.clip((rel_ymin + rel_height / 2) * 2 - 1, -1, 1))

            if self.smooth_x is None:
                self.smooth_x, self.smooth_y = norm_x, norm_y
                self.smooth_w, self.smooth_h = rel_width, rel_height
            else:
                diff = abs(norm_x - self.smooth_x) + abs(norm_y - self.smooth_y)
                alpha = (
                    min(0.85, self.smoothing + diff * 0.8)
                    if diff > 0.08
                    else self.smoothing
                )
                self.smooth_x += (norm_x - self.smooth_x) * alpha
                self.smooth_y += (norm_y - self.smooth_y) * alpha
                self.smooth_w += (rel_width - self.smooth_w) * self.smoothing
                self.smooth_h += (rel_height - self.smooth_h) * self.smoothing

            with self._state_lock:
                self.state.user_present = True
                self.state.face_count = face_count
                self.state.face_x = round(self.smooth_x, 4)
                self.state.face_y = round(self.smooth_y, 4)
                self.state.face_width = round(self.smooth_w, 4)
                self.state.face_height = round(self.smooth_h, 4)
                self.state.user_id = self._track_id

                if self.state.face_x < -0.33:
                    self.state.user_position = "left"
                elif self.state.face_x > 0.33:
                    self.state.user_position = "right"
                else:
                    self.state.user_position = "center"

                self.state.user_name = self.recognized_name
                self.state.emotion = self.current_emotion
                self.state.emotion_conf = self.current_emotion_conf
                self.state.identity_conf = self.current_identity_conf

            self._maybe_start_analysis(frame, bbox, now)

        else:
            in_grace = (
                self.last_seen_time is not None
                and (now - self.last_seen_time) <= self.lost_grace
            )
            if not in_grace:
                self._reset_tracking()
                with self._state_lock:
                    self.state.user_present = False
                    self.state.face_count = 0
                    self.state.user_name = "Unknown"
                    self.state.emotion = "neutral"
                    self.state.emotion_conf = 0.0
                    self.state.identity_conf = 0.0

        self._check_events(now)
        return self.get_current_state(), bbox

    # =====================================================================
    # DEBUG + CLEANUP
    # =====================================================================
    def draw_debug(self, frame, bbox, state: VisualState):
        if bbox is not None:
            x_px, y_px = int(bbox.origin_x), int(bbox.origin_y)
            w_px, h_px = int(bbox.width), int(bbox.height)
            color = (
                (0, 255, 0)
                if state.user_name not in ("Stranger", "Unknown")
                else (0, 0, 255)
            )
            cv2.rectangle(frame, (x_px, y_px),
                          (x_px + w_px, y_px + h_px), color, 2)
            cv2.putText(
                frame,
                f"{state.user_name} [{state.emotion} {state.emotion_conf:.2f}]",
                (x_px, max(20, y_px - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2,
            )
        return frame

    def release(self):
        self._running = False
        try:
            self._analysis_queue.put_nowait(None)
        except queue.Full:
            pass
        if self._worker.is_alive():
            self._worker.join(timeout=2.0)

        if self.camera is not None:
            self.camera.release()
            self.camera = None
        try:
            self.face_detector.close()
        except Exception:
            pass