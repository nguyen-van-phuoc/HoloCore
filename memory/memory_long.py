from __future__ import annotations
import os
import re
import json
import queue
import math
import uuid
import faiss
import threading
import time
import numpy as np
from typing import Literal
from collections import OrderedDict, Counter, defaultdict, deque
from datetime import datetime
from sentence_transformers import SentenceTransformer

"""
Human-like Hybrid Memory System
===============================
Những nâng cấp so với bản gốc:
  • Forgetting curve Ebbinghaus + stability growth (spaced repetition)
  • Working memory (buffer ngắn hạn) + Episodic/Semantic/Reflective memory
  • Salience-based encoding (novelty + emotion)
  • Memory reconsolidation + spreading activation (associations)
  • Conflict resolution cho entity slots
  • Consolidation & Reflection định kỳ
  • Session / Episode tracking
"""

# ══════════════════════════════════════════════════════════════════════════════
# Configuration & Hyperparameters
# ══════════════════════════════════════════════════════════════════════════════

DEFAULT_THRESHOLD = 0.60
DEDUP_THRESHOLD = 0.92
DEFAULT_K = 6
ENTITY_BOOST = 1.20
MAX_MEMORIES = 2000
DEFAULT_TTL_DAYS = 90
BM25_WEIGHT = 0.35
VECTOR_WEIGHT = 0.65
EMBED_CACHE_SIZE = 512
RECENCY_WEIGHT = 0.15

# ── Human-memory inspired hyperparameters ─────────────────────────────────────
WORKING_MEMORY_SIZE = 20            # số turn gần nhất trong buffer ngắn hạn
STABILITY_INIT_DAYS = 1.0           # stability khởi tạo (ngày)
STABILITY_BOOST = 1.6               # hệ số tăng stability mỗi lần recall
STABILITY_MAX_DAYS = 180.0          # trần stability (≈6 tháng)
SALIENCE_NOVELTY_WINDOW = 0.60      # dưới ngưỡng này = info "mới"
SALIENCE_EMOTION_BOOST = 0.30       # trọng số cảm xúc trong salience
SALIENCE_NOVELTY_BOOST = 0.50       # trọng số novelty trong salience
CONSOLIDATION_THRESHOLD = 0.88      # similarity để gộp ký ức
CONSOLIDATION_MIN_CLUSTER = 3       # cần ít nhất N ký ức để gộp
CONSOLIDATION_SIM_CAP = 200         # số candidate tối đa xét khi consolidate
ASSOCIATION_BOOST = 0.20            # hệ số lan truyền liên tưởng
EPISODE_GAP_SECONDS = 1800          # 30 phút gap → episode mới
REFLECTION_EVERY_N_TURNS = 40       # reflection định kỳ
SUPERSEDED_DEMOTE = 0.20            # hệ số hạ bậc ký ức bị supersede

# ══════════════════════════════════════════════════════════════════════════════
# Multilingual Stopwords & Question Signals
# ══════════════════════════════════════════════════════════════════════════════

_STOP_WORDS: set[str] = {
    "đâu", "gì", "ai", "nào", "không", "chưa", "sao", "thế", "vậy",
    "rồi", "được", "có", "là", "ở", "tại", "của", "cho", "với",
    "một", "các", "những", "này", "đó", "kia", "cũng", "đã", "sẽ",
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "what", "who", "where", "when", "why", "how", "which", "whose",
    "yes", "no", "not", "and", "or", "of", "to", "in", "on", "at",
    "for", "with", "from", "by", "this", "that", "these", "those",
    "的", "了", "是", "在", "我", "你", "他", "她", "它", "们",
    "什么", "哪里", "哪儿", "谁", "怎么", "怎样", "为什么", "吗", "呢", "吧",
    "这", "那", "有", "没", "不", "和", "与", "或", "也", "就",
    "の", "は", "が", "を", "に", "で", "と", "も", "から", "まで",
    "です", "ます", "ある", "いる", "なる",
    "何", "どこ", "誰", "いつ", "なぜ", "どう", "どの",
    "これ", "それ", "あれ", "この", "その", "あの",
    "か", "ね", "よ", "な",
    "은", "는", "이", "가", "을", "를", "에", "의", "와", "과",
    "있다", "없다", "하다",
    "무엇", "어디", "누구", "언제", "왜", "어떻게", "어느",
    "이것", "그것", "저것",
    "le", "la", "les", "un", "une", "des", "de", "du",
    "est", "sont", "être", "été",
    "quoi", "qui", "où", "quand", "pourquoi", "comment", "quel", "quelle",
    "oui", "non", "pas", "et", "ou", "ce", "cette", "ces",
    "el", "los", "las", "unos", "unas",
    "es", "son", "ser", "estar",
    "qué", "quien", "quién", "dónde", "cuándo", "cómo",
    "sí", "y", "o", "este", "esta", "estos", "estas",
    "der", "die", "das", "den", "dem", "des", "ein", "eine",
    "ist", "sind", "sein", "war", "waren",
    "was", "wer", "wo", "wann", "warum", "wie", "welche",
    "ja", "nein", "nicht", "und", "oder", "dieser", "diese", "dieses",
    "и", "в", "не", "на", "что", "я", "с", "он", "она", "оно",
    "это", "как", "где", "когда", "почему", "кто", "да", "нет",
    "é", "são", "ser", "estar",
    "quem", "onde", "quando", "como",
    "sim", "não", "e", "ou",
}

_QUESTION_SIGNALS: set[str] = {
    "?", "？",
    "gì", "nào", "đâu", "ai", "chưa", "không", "sao", "thế nào",
    "what", "where", "who", "when", "why", "how", "which",
    "什么", "哪里", "哪儿", "谁", "怎么", "为什么", "吗", "呢",
    "何", "どこ", "誰", "いつ", "なぜ", "どう", "どの",
    "무엇", "어디", "누구", "언제", "왜", "어떻게",
    "quoi", "qui", "où", "quand", "pourquoi", "comment",
    "qué", "dónde", "cuándo", "cómo",
    "was", "wer", "wo", "wann", "warum", "wie",
    "что", "где", "когда", "почему", "кто", "как",
    "onde", "quando", "como",
}

_FILLER_SUFFIX = re.compile(
    r"(?:\s+(?:"
    r"thì|à|ạ|nhé|nha|ha|hả|thôi|vậy|đó|đây|ơi|ừ|uh|uhm"
    r"|please|thanks|thank you|ok|okay"
    r"|吧|呢|啊|呀|哦|嗯"
    r"|ね|よ|な|か"
    r"|요|네"
    r"|s'il vous plaît|merci"
    r"|por favor|gracias"
    r"|bitte|danke"
    r"|пожалуйста|спасибо"
    r"))$",
    re.IGNORECASE,
)

# ══════════════════════════════════════════════════════════════════════════════
# Emotional signal patterns — dùng để tính salience
# ══════════════════════════════════════════════════════════════════════════════

_EMOTION_RE = re.compile(
    r"(!{1,}|\.{3,}|\?{2,})"
    r"|\b(love|hate|angry|happy|sad|furious|amazing|terrible|awful|wow|omg|great|"
    r"yêu|ghét|tức|vui|buồn|tuyệt|tệ|ôi|trời|kinh|sợ|hạnh phúc|đau khổ)\b",
    re.IGNORECASE,
)

# ══════════════════════════════════════════════════════════════════════════════
# Entity Extraction Patterns  (giữ nguyên như bản gốc)
# ══════════════════════════════════════════════════════════════════════════════

_ENTITY_PATTERNS: list[tuple[re.Pattern, str, str]] = [
    # (giữ nguyên toàn bộ pattern như file gốc — rút gọn để tiết kiệm không gian
    #  trong câu trả lời; copy nguyên block này từ file gốc của bạn vào đây)
    # ══ Identity ══
    (re.compile(r"(?:tên (?:của )?(?:tôi|mình|ta) là|tôi tên là|mọi người gọi tôi là) (?!(?:gì|ai|nào))(.+)"),
     "User name: {0}", "identity"),
    (re.compile(r"(?:tôi|mình|ta) (?:năm nay|bây giờ|hiện tại)? ?(\d{1,3}) tuổi"), "Age: {0}", "identity"),
    (re.compile(r"(?:tôi|mình|ta) sinh (?:năm|ngày) (.+)"), "Date of birth: {0}", "identity"),
    (re.compile(r"(?:tôi|mình|ta) (?:là|đang là) (nam|nữ|boy|girl|con trai|con gái)"), "Gender: {0}", "identity"),
    (re.compile(r"(?:my name is|i am called|i'm called|call me|you can call me)\s+(?!(?:what|who|which))(.+)", re.I),
     "User name: {0}", "identity"),
    (re.compile(r"(?:i am|i'm)\s+(\d{1,3})\s+(?:years?\s+old|yo)", re.I), "Age: {0}", "identity"),
    (re.compile(r"(?:my birthday is|i was born (?:on|in))\s+(.+)", re.I), "Date of birth: {0}", "identity"),
    (re.compile(r"(?:i am|i'm)\s+(male|female|a man|a woman|a boy|a girl)", re.I), "Gender: {0}", "identity"),
    (re.compile(r"(?:我叫|我的名字是|我的名字叫)\s*(.+)"), "User name: {0}", "identity"),
    (re.compile(r"我(?:今年)?\s*(\d{1,3})\s*岁"), "Age: {0}", "identity"),
    (re.compile(r"我(?:是)\s*(男|女)(?:生|的)?"), "Gender: {0}", "identity"),
    (re.compile(r"(?:私の名前は|僕の名前は|俺の名前は|名前は)\s*(.+?)(?:です|だ)?$"), "User name: {0}", "identity"),
    (re.compile(r"私(?:は)?\s*(\d{1,3})\s*歳"), "Age: {0}", "identity"),
    (re.compile(r"(?:제 이름은|내 이름은|나의 이름은)\s*(.+?)(?:입니다|이에요|예요|야)?$"), "User name: {0}", "identity"),
    (re.compile(r"(?:저는|나는)\s*(\d{1,3})\s*살"), "Age: {0}", "identity"),
    (re.compile(r"(?:je m'appelle|mon nom est)\s+(.+)", re.I), "User name: {0}", "identity"),
    (re.compile(r"j'ai\s+(\d{1,3})\s+ans", re.I), "Age: {0}", "identity"),
    (re.compile(r"(?:me llamo|mi nombre es)\s+(.+)", re.I), "User name: {0}", "identity"),
    (re.compile(r"tengo\s+(\d{1,3})\s+años", re.I), "Age: {0}", "identity"),
    (re.compile(r"(?:ich heiße|mein name ist)\s+(.+)", re.I), "User name: {0}", "identity"),
    (re.compile(r"ich bin\s+(\d{1,3})\s+jahre alt", re.I), "Age: {0}", "identity"),
    # ══ Location ══
    (re.compile(r"(?:tôi|mình|ta) (?:sống|ở|đang ở|đang sống|sinh sống) (?:tại|ở) (?!(?:đâu|nào))(.+)"),
     "Location: {0}", "location"),
    (re.compile(r"(?:tôi|mình|ta) (?:quê|quê hương|quê ở|người) (?!(?:đâu|nào|gì))(.+)"), "Hometown: {0}", "location"),
    (re.compile(r"i (?:live|am living|stay|am staying|reside)\s+(?:in|at)\s+(.+)", re.I), "Location: {0}", "location"),
    (re.compile(r"i(?:'m| am) from\s+(.+)", re.I), "Hometown: {0}", "location"),
    (re.compile(r"我住在\s*(.+)"), "Location: {0}", "location"),
    (re.compile(r"我来自\s*(.+)"), "Hometown: {0}", "location"),
    (re.compile(r"我是\s*(.+?)人"), "Hometown: {0}", "location"),
    (re.compile(r"私(?:は)?\s*(.+?)(?:に住んでいます|に住む)"), "Location: {0}", "location"),
    (re.compile(r"私(?:は)?\s*(.+?)(?:出身です|の出身)"), "Hometown: {0}", "location"),
    (re.compile(r"(?:저는|나는)\s*(.+?)(?:에 살아요|에 삽니다)"), "Location: {0}", "location"),
    (re.compile(r"(?:저는|나는)\s*(.+?)(?:출신입니다|출신이에요)"), "Hometown: {0}", "location"),
    (re.compile(r"(?:j'habite|je vis)\s+(?:à|en|au|aux)\s+(.+)", re.I), "Location: {0}", "location"),
    (re.compile(r"(?:vivo|resido)\s+en\s+(.+)", re.I), "Location: {0}", "location"),
    (re.compile(r"ich (?:wohne|lebe)\s+in\s+(.+)", re.I), "Location: {0}", "location"),
    # ══ Career / Education ══
    (re.compile(r"(?:tôi|ta|mình) (?:làm nghề|làm công việc|đang làm|làm) (?!(?:gì|ai|nào|người|không))(.+)"),
     "Occupation: {0}", "career"),
    (re.compile(r"(?:tôi|ta|mình) (?:học|đang học) (?:tại|ở|trường|ngành|chuyên ngành) (?!(?:đâu|nào|gì))(.+)"),
     "Education: {0}", "education"),
    (re.compile(r"(?:tôi|mình|ta) (?:tốt nghiệp|ra trường) (?:từ|ở|tại) (?!(?:đâu|nào))(.+)"), "Graduated from: {0}",
     "education"),
    (re.compile(r"i (?:work as|work at|am working as|am a)\s+(?:a |an )?(.+)", re.I), "Occupation: {0}", "career"),
    (re.compile(r"i (?:study|am studying|major in)\s+(?:at |in )?(.+)", re.I), "Education: {0}", "education"),
    (re.compile(r"i graduated from\s+(.+)", re.I), "Graduated from: {0}", "education"),
    (re.compile(r"我(?:在做|工作是|职业是)\s*(.+)"), "Occupation: {0}", "career"),
    (re.compile(r"我在\s*(.+?)(?:上学|学习|读书)"), "Education: {0}", "education"),
    (re.compile(r"私(?:は)?\s*(.+?)(?:として働いています|の仕事をしています)"), "Occupation: {0}", "career"),
    (re.compile(r"私(?:は)?\s*(.+?)(?:を専攻しています|に通っています)"), "Education: {0}", "education"),
    (re.compile(r"je travaille (?:comme|en tant que)\s+(.+)", re.I), "Occupation: {0}", "career"),
    (re.compile(r"j'étudie\s+(?:à |en )?(.+)", re.I), "Education: {0}", "education"),
    (re.compile(r"trabajo (?:como|de)\s+(.+)", re.I), "Occupation: {0}", "career"),
    (re.compile(r"estudio\s+(?:en )?(.+)", re.I), "Education: {0}", "education"),
    (re.compile(r"ich arbeite als\s+(.+)", re.I), "Occupation: {0}", "career"),
    (re.compile(r"ich studiere\s+(.+)", re.I), "Education: {0}", "education"),
    # ══ Preferences ══
    (re.compile(r"(?:tôi|ta|mình) (?:thích|yêu thích|rất thích|mê) (?!(?:gì|ai|nào))(.+)"), "Likes: {0}", "preference"),
    (re.compile(r"(?:tôi|ta|mình) (?:ghét|không thích|không muốn|tránh) (?!(?:gì|ai|nào))(.+)"), "Dislikes: {0}",
     "preference"),
    (re.compile(r"(?:tôi|ta|mình) (?:hay|thường|thường xuyên|thường hay) (.+)"), "Habit: {0}", "habit"),
    (re.compile(r"i (?:like|love|enjoy|prefer|am into)\s+(.+)", re.I), "Likes: {0}", "preference"),
    (re.compile(r"i (?:hate|dislike|don't like|do not like|avoid)\s+(.+)", re.I), "Dislikes: {0}", "preference"),
    (re.compile(r"i (?:usually|often|always|tend to)\s+(.+)", re.I), "Habit: {0}", "habit"),
    (re.compile(r"我(?:喜欢|爱|偏好)\s*(.+)"), "Likes: {0}", "preference"),
    (re.compile(r"我(?:讨厌|不喜欢)\s*(.+)"), "Dislikes: {0}", "preference"),
    (re.compile(r"私(?:は)?\s*(.+?)(?:が好きです|が好き)"), "Likes: {0}", "preference"),
    (re.compile(r"私(?:は)?\s*(.+?)(?:が嫌いです|が嫌い)"), "Dislikes: {0}", "preference"),
    (re.compile(r"(?:저는|나는)\s*(.+?)(?:을 좋아해요|를 좋아해요|좋아합니다)"), "Likes: {0}", "preference"),
    (re.compile(r"(?:저는|나는)\s*(.+?)(?:을 싫어해요|를 싫어해요|싫어합니다)"), "Dislikes: {0}", "preference"),
    (re.compile(r"j'(?:aime|adore|préfère)\s+(.+)", re.I), "Likes: {0}", "preference"),
    (re.compile(r"je (?:déteste|n'aime pas)\s+(.+)", re.I), "Dislikes: {0}", "preference"),
    (re.compile(r"me (?:gusta|encanta|prefiero)\s+(.+)", re.I), "Likes: {0}", "preference"),
    (re.compile(r"(?:odio|no me gusta)\s+(.+)", re.I), "Dislikes: {0}", "preference"),
    (re.compile(r"ich (?:mag|liebe|bevorzuge)\s+(.+)", re.I), "Likes: {0}", "preference"),
    (re.compile(r"ich (?:hasse|mag nicht)\s+(.+)", re.I), "Dislikes: {0}", "preference"),
    # ══ Goals / Issues ══
    (re.compile(r"(?:tôi|ta|mình) (?:muốn|cần|đang cần|đang muốn|đang tìm) (?!(?:gì|nào|ai))(.+)"), "Goal: {0}",
     "goal"),
    (re.compile(r"(?:tôi|ta|mình) (?:đang gặp|gặp phải|bị|đang bị) (?:vấn đề|lỗi|khó khăn|tình trạng) (.+)"),
     "Issue: {0}", "issue"),
    (re.compile(r"i (?:want|need|am looking for|would like|am trying to)\s+(.+)", re.I), "Goal: {0}", "goal"),
    (re.compile(r"i (?:have|am having|am facing)\s+(?:a |an )?(?:problem|issue|trouble|bug)\s+(?:with\s+)?(.+)", re.I),
     "Issue: {0}", "issue"),
    (re.compile(r"我(?:想要|想|需要|正在找)\s*(.+)"), "Goal: {0}", "goal"),
    (re.compile(r"我(?:遇到了|有)\s*(.+?)(?:问题|麻烦)"), "Issue: {0}", "issue"),
    (re.compile(r"私(?:は)?\s*(.+?)(?:が欲しい|が必要|を探しています)"), "Goal: {0}", "goal"),
    (re.compile(r"(?:저는|나는)\s*(.+?)(?:을 원해요|를 원해요|이 필요해요|가 필요해요)"), "Goal: {0}", "goal"),
    (re.compile(r"je (?:veux|voudrais|cherche|ai besoin de)\s+(.+)", re.I), "Goal: {0}", "goal"),
    (re.compile(r"(?:quiero|necesito|busco)\s+(.+)", re.I), "Goal: {0}", "goal"),
    (re.compile(r"ich (?:möchte|will|brauche|suche)\s+(.+)", re.I), "Goal: {0}", "goal"),
    # ══ Relationships ══
    (re.compile(r"(?:vợ|chồng|bạn gái|bạn trai|con|bố|mẹ|anh|chị|em) (?:của tôi|tôi|mình) (?:là|tên là|tên) (.+)"),
     "Relationship: {0}", "relationship"),
    (re.compile(
        r"my (?:wife|husband|girlfriend|boyfriend|son|daughter|father|mother|brother|sister)(?:'s name)? is\s+(.+)",
        re.I), "Relationship: {0}", "relationship"),
    (re.compile(r"我的(?:妻子|丈夫|女朋友|男朋友|儿子|女儿|爸爸|妈妈|哥哥|姐姐|弟弟|妹妹)(?:叫|是)\s*(.+)"),
     "Relationship: {0}", "relationship"),
    (re.compile(r"私の(?:妻|夫|彼女|彼氏|息子|娘|父|母|兄|姉|弟|妹)(?:の名前)?は\s*(.+?)(?:です)?$"),
     "Relationship: {0}", "relationship"),
]


# ══════════════════════════════════════════════════════════════════════════════
# Core helper functions
# ══════════════════════════════════════════════════════════════════════════════

def _extract_entities(text: str) -> list[tuple[str, str]]:
    lower = text.lower().strip().rstrip("?？").strip()
    if not lower:
        return []
    out: list[tuple[str, str]] = []
    for pattern, template, etype in _ENTITY_PATTERNS:
        m = pattern.search(lower)
        if not m:
            continue
        val = m.groups()[-1].strip()
        if len(val) < 2 or val in _STOP_WORDS or re.fullmatch(r"[\d\W]+", val):
            continue
        val = _FILLER_SUFFIX.sub("", val).strip()
        if len(val) < 2:
            continue
        out.append((template.format(val), etype))
    return out


def _is_question(text: str) -> bool:
    if "?" in text or "？" in text:
        return True
    lower = text.lower()
    return any(s in lower for s in _QUESTION_SIGNALS)


def _extract_slot(text: str) -> str | None:
    """Trích xuất 'slot' của entity: 'Age: 25' → 'Age'."""
    if ":" in text:
        return text.split(":", 1)[0].strip()
    return None


def _emotional_salience(text: str) -> float:
    """Tính mức độ cảm xúc của câu (0..1)."""
    score = 0.0
    if _EMOTION_RE.search(text):
        score += 0.5
    if re.search(r"[!！]{1,}|\.{3,}", text):
        score += 0.3
    return min(score, 1.0)


def _novelty_from_sim(max_sim: float) -> float:
    """Chuyển similarity cực đại → novelty score (0..1)."""
    if max_sim < SALIENCE_NOVELTY_WINDOW:
        return 1.0
    return max(0.0, 1.0 - (max_sim - SALIENCE_NOVELTY_WINDOW) / (1.0 - SALIENCE_NOVELTY_WINDOW))


# ══════════════════════════════════════════════════════════════════════════════
# BM25 Lite
# ══════════════════════════════════════════════════════════════════════════════

_TOKEN_RE = re.compile(
    r"[\u4e00-\u9fff\u3400-\u4dbf"
    r"\u3040-\u309f\u30a0-\u30ff"
    r"\uac00-\ud7af\u1100-\u11ff"
    r"\u0e00-\u0e7f"
    r"]"
    r"|[^\W\d_\u4e00-\u9fff\u3400-\u4dbf\u3040-\u309f\u30a0-\u30ff"
    r"\uac00-\ud7af\u1100-\u11ff\u0e00-\u0e7f]+",
    re.UNICODE,
)


class _BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._N = 0
        self._total_len = 0
        self._df: dict[str, int] = {}
        self._postings: dict[str, dict[int, int]] = {}
        self._doc_len: list[int] = []

    @staticmethod
    def _tok(text: str) -> list[str]:
        return _TOKEN_RE.findall(text.lower())

    @property
    def N(self) -> int:
        return self._N

    @property
    def _avgdl(self) -> float:
        return self._total_len / self._N if self._N else 1.0

    def fit(self, texts: list[str]):
        self._N = 0
        self._total_len = 0
        self._df = {}
        self._postings = {}
        self._doc_len = []
        for t in texts:
            self.add(t)

    def add(self, text: str):
        toks = self._tok(text)
        doc_id = self._N
        self._N += 1
        dl = len(toks)
        self._doc_len.append(dl)
        self._total_len += dl
        if dl == 0:
            return
        for tok, c in Counter(toks).items():
            self._df[tok] = self._df.get(tok, 0) + 1
            post = self._postings.get(tok)
            if post is None:
                self._postings[tok] = {doc_id: c}
            else:
                post[doc_id] = c

    def score(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        if self._N == 0:
            return []
        q_toks = set(self._tok(query))
        if not q_toks:
            return []
        N, k1, b = self._N, self.k1, self.b
        avgdl = self._avgdl
        scores: dict[int, float] = {}
        for tok in q_toks:
            postings = self._postings.get(tok)
            if not postings:
                continue
            df = self._df[tok]
            idf = float(np.log((N - df + 0.5) / (df + 0.5) + 1.0))
            for doc_id, tf in postings.items():
                dl = self._doc_len[doc_id]
                numer = tf * (k1 + 1.0)
                denom = tf + k1 * (1.0 - b + b * dl / avgdl)
                scores[doc_id] = scores.get(doc_id, 0.0) + idf * (numer / denom)
        if not scores:
            return []
        items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return items[:top_k] if len(items) > top_k else items


# ══════════════════════════════════════════════════════════════════════════════
# LRU Embedding Cache
# ══════════════════════════════════════════════════════════════════════════════

class _EmbedCache:
    def __init__(self, maxsize: int = EMBED_CACHE_SIZE):
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._max = maxsize

    def get(self, key: str) -> np.ndarray | None:
        if key not in self._cache:
            return None
        self._cache.move_to_end(key)
        return self._cache[key]

    def put(self, key: str, val: np.ndarray):
        if key in self._cache:
            self._cache.move_to_end(key)
        else:
            if len(self._cache) >= self._max:
                self._cache.popitem(last=False)
            self._cache[key] = val

    def __len__(self) -> int:
        return len(self._cache)


# ══════════════════════════════════════════════════════════════════════════════
# Timestamp / Entry helpers
# ══════════════════════════════════════════════════════════════════════════════

def _to_timestamp(val) -> float | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    try:
        return datetime.fromisoformat(val).timestamp()
    except Exception:
        return 0.0


def _to_iso(ts: float | None) -> str | None:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts).isoformat(timespec="seconds")


def _normalize_entry(e: dict) -> dict:
    """Đảm bảo entry có đầy đủ field mới (backward-compatible với file cũ)."""
    e.setdefault("stability", STABILITY_INIT_DAYS)
    e.setdefault("confidence", 1.0)
    e.setdefault("is_superseded", False)
    e.setdefault("superseded_by", None)
    e.setdefault("salience", 1.0)
    e.setdefault("session_id", None)
    e.setdefault("episode_id", None)
    return e


def _make_entry(
        text: str,
        etype: Literal["entity", "raw", "semantic", "episodic", "reflective"] = "raw",
        subtype: str = "",
        importance: float = 1.0,
        ttl_days: int | None = DEFAULT_TTL_DAYS,
        *,
        salience: float = 1.0,
        session_id: str | None = None,
        episode_id: str | None = None,
        stability: float = STABILITY_INIT_DAYS,
) -> dict:
    now_ts = time.time()
    expire_at = None
    # Chỉ raw/episodic có TTL; entity/semantic/reflective tồn tại lâu dài
    if ttl_days is not None and etype in ("raw", "episodic"):
        expire_at = now_ts + (ttl_days * 86400.0)
    return {
        "text": text,
        "timestamp": now_ts,
        "last_accessed": now_ts,
        "access_count": 0,
        "type": etype,
        "subtype": subtype,
        "importance": round(importance, 4),
        "expire_at": expire_at,
        "stability": stability,
        "confidence": 1.0,
        "salience": round(salience, 4),
        "session_id": session_id,
        "episode_id": episode_id,
        "is_superseded": False,
        "superseded_by": None,
    }


def _decay_score(entry: dict, now_ts: float) -> float:
    """
    Đường cong quên lãng Ebbinghaus: R = exp(-t / S)
      - S (stability) tăng mỗi lần recall → spaced repetition effect
      - access_boost (log) mô phỏng "rehearsal effect"
    """
    last_access = entry.get("last_accessed", now_ts)
    days = max(0.0, (now_ts - last_access) / 86400.0)
    stability = max(entry.get("stability", STABILITY_INIT_DAYS), 0.1)
    retention = math.exp(-days / stability)
    base_importance = entry.get("importance", 1.0)
    access_boost = 1.0 + 0.15 * math.log1p(entry.get("access_count", 0))
    return base_importance * retention * access_boost


def _convert_for_save(texts: list[dict]) -> list[dict]:
    out = []
    for t in texts:
        new_t = t.copy()
        new_t["timestamp"] = _to_iso(new_t.get("timestamp"))
        new_t["last_accessed"] = _to_iso(new_t.get("last_accessed"))
        new_t["expire_at"] = _to_iso(new_t.get("expire_at"))
        out.append(new_t)
    return out


# ══════════════════════════════════════════════════════════════════════════════
# Async Save Worker
# ══════════════════════════════════════════════════════════════════════════════

class _SaveWorker(threading.Thread):
    def __init__(self, index_file: str, data_file: str):
        super().__init__(daemon=True, name="MemorySaveWorker")
        self.index_file = index_file
        self.data_file = data_file
        self._q: queue.Queue = queue.Queue(maxsize=1)
        self.start()

    def enqueue(self, index: faiss.Index, texts: list[dict]):
        try:
            self._q.get_nowait()
        except queue.Empty:
            pass
        self._q.put((index, list(texts)))

    def run(self):
        while True:
            item = self._q.get()
            if item is None:
                break
            index, texts = item
            try:
                faiss.write_index(index, self.index_file)
                save_texts = _convert_for_save(texts)
                with open(self.data_file, "w", encoding="utf-8") as f:
                    json.dump(save_texts, f, ensure_ascii=False, indent=2)
            except Exception as e:
                print(f"[MEM][SaveWorker] {e}")

    def stop(self):
        self._q.put(None)


# ══════════════════════════════════════════════════════════════════════════════
# Main Memory Engine
# ══════════════════════════════════════════════════════════════════════════════

class Memory:
    """
    Long-term memory "human-like":
      • Working memory  → buffer ngắn hạn (deque)
      • Episodic memory → raw turns theo session
      • Semantic memory → entity facts (slot-based, conflict-resolved)
      • Reflective memory → insight do consolidation / reflection sinh ra
    """

    def __init__(
            self,
            index_file: str = "memory.index",
            data_file: str = "memory.json",
            model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
            dimension: int = 384,
            auto_save: bool = True,
            ttl_days: int = DEFAULT_TTL_DAYS,
    ):
        self.index_file = index_file
        self.data_file = data_file
        self.dimension = dimension
        self.auto_save = auto_save
        self.ttl_days = ttl_days

        self._lock = threading.RLock()
        self._cache = _EmbedCache(EMBED_CACHE_SIZE)
        self._bm25 = _BM25()

        # ── Human-memory state ────────────────────────────────────────────
        self._working_memory: deque[dict] = deque(maxlen=WORKING_MEMORY_SIZE)
        self._associations: dict[str, Counter[str]] = defaultdict(Counter)
        self._session_id: str = uuid.uuid4().hex[:8]
        self._current_episode_id: str | None = None
        self._last_turn_ts: float = 0.0
        self._turn_count: int = 0
        self._turns_since_reflection: int = 0

        device = "cpu"
        print(f"[MEM] Loading '{model_name}' on {device} ...")
        self.model = SentenceTransformer(model_name, device=device)

        self.memory_texts: list[dict] = []
        self.index = faiss.IndexFlatIP(self.dimension)
        self._text_set: set[str] = set()
        self._text_to_idx: dict[str, int] = {}

        self._load()
        self._worker = _SaveWorker(index_file, data_file) if auto_save else None

    # ── Storage ───────────────────────────────────────────────────────────────

    def _load(self):
        if not (os.path.exists(self.index_file) and os.path.exists(self.data_file)):
            print("[MEM] Fresh start.")
            return
        try:
            self.index = faiss.read_index(self.index_file)
            with open(self.data_file, "r", encoding="utf-8") as f:
                raw = json.load(f)

            self.memory_texts = []
            for m in raw:
                if isinstance(m, dict):
                    m["timestamp"] = _to_timestamp(m.get("timestamp"))
                    m["last_accessed"] = _to_timestamp(m.get("last_accessed"))
                    m["expire_at"] = _to_timestamp(m.get("expire_at"))
                    self.memory_texts.append(_normalize_entry(m))
                else:
                    self.memory_texts.append(_make_entry(m))

            self._text_set = {e["text"] for e in self.memory_texts}
            self._text_to_idx = {e["text"]: i for i, e in enumerate(self.memory_texts)}
            self._prune_expired(silent=True)
            self._bm25.fit([e["text"] for e in self.memory_texts])
            print(f"[MEM] Loaded {len(self.memory_texts)} memories.")
        except Exception as e:
            print(f"[MEM] Load error ({e}), starting fresh.")
            self.index = faiss.IndexFlatIP(self.dimension)
            self.memory_texts = []
            self._text_set = set()
            self._text_to_idx = {}

    def save(self):
        with self._lock:
            try:
                faiss.write_index(self.index, self.index_file)
                save_texts = _convert_for_save(self.memory_texts)
                with open(self.data_file, "w", encoding="utf-8") as f:
                    json.dump(save_texts, f, ensure_ascii=False, indent=2)
            except Exception as e:
                print(f"[MEM] Save error: {e}")

    def _save_async(self):
        if self._worker:
            with self._lock:
                self._worker.enqueue(self.index, self.memory_texts)

    def close(self):
        self.save()
        if self._worker:
            self._worker.stop()

    # ── Embedding ─────────────────────────────────────────────────────────────

    def _encode(self, text: str) -> np.ndarray:
        hit = self._cache.get(text)
        if hit is not None:
            return hit
        vec = self.model.encode([text], normalize_embeddings=True)
        arr = np.array(vec, dtype="float32")
        self._cache.put(text, arr)
        return arr

    def _encode_batch_cached(self, texts: list[str]) -> np.ndarray:
        n = len(texts)
        if n == 0:
            return np.zeros((0, self.dimension), dtype="float32")
        result = np.zeros((n, self.dimension), dtype="float32")
        miss_idx, miss_txt = [], []
        for i, t in enumerate(texts):
            hit = self._cache.get(t)
            if hit is not None:
                result[i] = hit[0]
            else:
                miss_idx.append(i)
                miss_txt.append(t)
        if miss_txt:
            vecs = self.model.encode(miss_txt, normalize_embeddings=True,
                                     batch_size=64, show_progress_bar=False)
            vecs = np.asarray(vecs, dtype="float32")
            for j, i in enumerate(miss_idx):
                result[i] = vecs[j]
                self._cache.put(miss_txt[j], vecs[j:j + 1].copy())
        return result

    # ── Maintenance ───────────────────────────────────────────────────────────

    def _rebuild_index(self):
        self.index = faiss.IndexFlatIP(self.dimension)
        self._text_set = {e["text"] for e in self.memory_texts}
        self._text_to_idx = {e["text"]: i for i, e in enumerate(self.memory_texts)}
        if self.memory_texts:
            vecs = self._encode_batch_cached([e["text"] for e in self.memory_texts])
            self.index.add(vecs)
        self._bm25 = _BM25()
        for e in self.memory_texts:
            self._bm25.add(e["text"])

    def _prune_expired(self, silent: bool = False):
        now_ts = time.time()
        prev = len(self.memory_texts)
        self.memory_texts = [
            e for e in self.memory_texts
            if not (e["type"] in ("raw", "episodic")
                    and e.get("expire_at") and e["expire_at"] < now_ts)
        ]
        n = prev - len(self.memory_texts)
        if n > 0:
            self._rebuild_index()
            if not silent:
                print(f"[MEM] Pruned {n} expired entries.")

    def _prune_to_cap(self):
        if len(self.memory_texts) <= MAX_MEMORIES:
            return
        now_ts = time.time()

        def _priority(e: dict) -> float:
            s = _decay_score(e, now_ts)
            if e["type"] in ("entity", "semantic", "reflective"):
                s *= 2.0
            if e.get("is_superseded"):
                s *= 0.2
            return s

        self.memory_texts.sort(key=_priority, reverse=True)
        removed = len(self.memory_texts) - MAX_MEMORIES
        self.memory_texts = self.memory_texts[:MAX_MEMORIES]
        self._rebuild_index()
        print(f"[MEM] Cap: pruned {removed} entries, kept {len(self.memory_texts)}.")

    def _is_duplicate(self, vec: np.ndarray) -> bool:
        if self.index.ntotal == 0:
            return False
        D, _ = self.index.search(vec, min(3, self.index.ntotal))
        return bool(D[0].max() > DEDUP_THRESHOLD)

    def _novelty_score(self, vec: np.ndarray) -> float:
        if self.index.ntotal == 0:
            return 1.0
        D, _ = self.index.search(vec, min(3, self.index.ntotal))
        return _novelty_from_sim(float(D[0].max()))

    # ── Core: add memory ──────────────────────────────────────────────────────

    def _add(
            self,
            text: str,
            etype: Literal["entity", "raw", "semantic", "episodic", "reflective"] = "raw",
            subtype: str = "",
            importance: float = 1.0,
            *,
            salience: float | None = None,
    ):
        with self._lock:
            if etype in ("entity", "semantic"):
                val = text.split(": ", 1)[-1].strip()
                if len(val) < 2 or val in _STOP_WORDS:
                    return

            # Nếu đã tồn tại → "rehearsal": tăng importance + stability
            if text in self._text_set:
                idx = self._text_to_idx.get(text)
                if idx is not None:
                    e = self.memory_texts[idx]
                    e["importance"] = round(min(e["importance"] + 0.10, 5.0), 4)
                    e["stability"] = min(e.get("stability", STABILITY_INIT_DAYS) * 1.2,
                                         STABILITY_MAX_DAYS)
                return

            vec = self._encode(text)
            if self._is_duplicate(vec):
                return

            # ── Salience encoding ──────────────────────────────────────
            if salience is None:
                novelty = self._novelty_score(vec)
                emotion = _emotional_salience(text)
                salience = 1.0 + SALIENCE_NOVELTY_BOOST * novelty + SALIENCE_EMOTION_BOOST * emotion
            final_importance = importance * salience

            # ── Conflict resolution (entity slots) ─────────────────────
            if etype in ("entity", "semantic"):
                slot = _extract_slot(text)
                if slot:
                    for existing in self.memory_texts:
                        if (existing["type"] in ("entity", "semantic")
                                and not existing.get("is_superseded")
                                and _extract_slot(existing["text"]) == slot):
                            existing["is_superseded"] = True
                            existing["superseded_by"] = text
                            existing["importance"] = round(
                                existing["importance"] * SUPERSEDED_DEMOTE, 4)

            ttl = self.ttl_days if etype in ("raw", "episodic") else None
            entry = _make_entry(
                text, etype, subtype, final_importance, ttl,
                salience=salience,
                session_id=self._session_id,
                episode_id=self._current_episode_id,
            )
            idx = len(self.memory_texts)
            self.index.add(vec)
            self.memory_texts.append(entry)
            self._text_set.add(text)
            self._text_to_idx[text] = idx
            self._bm25.add(text)

    # ── Session / Episode tracking ────────────────────────────────────────────

    def _ensure_episode(self):
        now = time.time()
        if (self._current_episode_id is None
                or (now - self._last_turn_ts) > EPISODE_GAP_SECONDS):
            self._current_episode_id = f"ep_{uuid.uuid4().hex[:8]}"
        self._last_turn_ts = now

    # ── Public API: ingest turns ──────────────────────────────────────────────

    def add_user_turn(self, user_text: str):
        with self._lock:
            self._ensure_episode()
            self._turn_count += 1
            self._turns_since_reflection += 1

            # Working memory luôn nhận — kể cả câu hỏi
            self._working_memory.append({
                "role": "user",
                "text": user_text,
                "ts": time.time(),
                "session": self._session_id,
                "episode": self._current_episode_id,
            })

            entities = _extract_entities(user_text)
            for formatted, subtype in entities:
                self._add(formatted, etype="entity", subtype=subtype, importance=2.0)

            if not _is_question(user_text) and len(user_text.split()) >= 3:
                self._add(
                    f"User nói: {user_text}",
                    etype="episodic",
                    subtype="turn",
                    importance=1.5 if entities else 1.0,
                )

            self._prune_to_cap()
            self._save_async()

            # Reflection định kỳ
            if self._turns_since_reflection >= REFLECTION_EVERY_N_TURNS:
                self.reflect()
                self._turns_since_reflection = 0

    def add_assistant_turn(self, response_text: str):
        with self._lock:
            self._ensure_episode()
            self._turn_count += 1

            self._working_memory.append({
                "role": "assistant",
                "text": response_text,
                "ts": time.time(),
                "session": self._session_id,
                "episode": self._current_episode_id,
            })

            if len(response_text.split()) >= 5:
                self._add(
                    f"Holo đã nói: {response_text[:300]}",
                    etype="episodic",
                    subtype="turn",
                    importance=0.8,
                )
            self._save_async()

    # ── Public API: search ────────────────────────────────────────────────────

    def search(
            self,
            query: str,
            k: int = DEFAULT_K,
            threshold: float = DEFAULT_THRESHOLD,
            use_hybrid: bool = True,
    ) -> list[str]:
        with self._lock:
            if not self.memory_texts:
                return []

            n = len(self.memory_texts)
            k_fetch = min(max(k * 4, 16), n)
            now_ts = time.time()

            vec = self._encode(query)
            D, I = self.index.search(vec, k_fetch)
            vec_scores: dict[int, float] = {
                int(idx): float(sim)
                for sim, idx in zip(D[0], I[0]) if idx >= 0
            }

            bm25_scores: dict[int, float] = {}
            if use_hybrid and self._bm25.N == n:
                raw_bm25 = self._bm25.score(query, top_k=k_fetch)
                if raw_bm25:
                    max_b = max(s for _, s in raw_bm25) or 1.0
                    bm25_scores = {idx: s / max_b for idx, s in raw_bm25}

            # ── Fused scores ─────────────────────────────────────────────
            candidates = set(vec_scores.keys()) | set(bm25_scores.keys())
            base_scores: dict[int, float] = {}

            for idx in candidates:
                e = self.memory_texts[idx]
                if e.get("expire_at") and e["expire_at"] < now_ts:
                    continue

                vs = max(0.0, vec_scores.get(idx, 0.0))
                bs = bm25_scores.get(idx, 0.0)
                fused = VECTOR_WEIGHT * vs + BM25_WEIGHT * bs

                if e["type"] in ("entity", "semantic"):
                    fused *= ENTITY_BOOST
                if e.get("is_superseded"):
                    fused *= SUPERSEDED_DEMOTE

                # Ebbinghaus decay làm modulation (giữ nguyên threshold ý nghĩa)
                days = max(0.0, (now_ts - e.get("last_accessed", now_ts)) / 86400.0)
                stability = max(e.get("stability", STABILITY_INIT_DAYS), 0.1)
                retention = math.exp(-days / stability)
                fused *= 1.0 + RECENCY_WEIGHT * (retention - 1.0)

                base_scores[idx] = fused

            # ── Spreading activation ─────────────────────────────────────
            final_scores = dict(base_scores)
            for idx, score in base_scores.items():
                src_text = self.memory_texts[idx]["text"]
                assoc = self._associations.get(src_text)
                if not assoc:
                    continue
                for neighbor_text, count in assoc.items():
                    nidx = self._text_to_idx.get(neighbor_text)
                    if nidx is None or nidx in final_scores:
                        continue
                    neighbor_score = score * ASSOCIATION_BOOST * min(count, 3)
                    if neighbor_score > final_scores.get(nidx, 0.0):
                        final_scores[nidx] = neighbor_score

            scored = [(idx, s, vec_scores.get(idx, 0.0))
                      for idx, s in final_scores.items()]
            scored.sort(key=lambda x: x[1], reverse=True)

            results: list[str] = []
            seen: set[str] = set()
            top_indices: list[int] = []

            for idx, fused, cos in scored:
                if len(results) >= k:
                    break
                e = self.memory_texts[idx]
                thr = threshold * 0.85 if e["type"] in ("entity", "semantic", "reflective") else threshold
                if cos < thr and fused < 0.45:
                    continue

                raw_text = e["text"]
                if raw_text in seen:
                    continue
                seen.add(raw_text)

                display = raw_text
                for prefix in ("Holo đã nói: ", "User nói: ", "User hỏi: ", "Insight: "):
                    if display.startswith(prefix):
                        display = display[len(prefix):]
                        break

                results.append(display)
                top_indices.append(idx)

                # ── Reconsolidation ────────────────────────────────────
                e["last_accessed"] = now_ts
                e["access_count"] = e.get("access_count", 0) + 1
                e["stability"] = min(
                    e.get("stability", STABILITY_INIT_DAYS) * STABILITY_BOOST,
                    STABILITY_MAX_DAYS,
                )

            # ── Cập nhật associations giữa các memory được recall cùng ──
            if len(top_indices) >= 2:
                for i, a in enumerate(top_indices):
                    ta = self.memory_texts[a]["text"]
                    for b in top_indices[i + 1:]:
                        tb = self.memory_texts[b]["text"]
                        self._associations[ta][tb] += 1
                        self._associations[tb][ta] += 1

            return results

    # ── Public API: working memory ────────────────────────────────────────────

    def working_context(self, n: int | None = None) -> list[dict]:
        """Trả buffer ngắn hạn (các turn gần nhất)."""
        with self._lock:
            items = list(self._working_memory)
            return items[-n:] if n else items

    # ── Public API: consolidation ─────────────────────────────────────────────

    def consolidate(
            self,
            threshold: float = CONSOLIDATION_THRESHOLD,
            min_cluster: int = CONSOLIDATION_MIN_CLUSTER,
    ) -> int:
        """
        Gộp các episodic memory giống nhau thành 1 reflective memory "chủ đề".
        Trả về số entry gốc đã được gộp (đánh dấu superseded).
        """
        with self._lock:
            candidates = [
                (i, e) for i, e in enumerate(self.memory_texts)
                if e["type"] == "episodic" and not e.get("is_superseded")
            ]
            if len(candidates) < min_cluster:
                return 0

            # Giới hạn số candidate để tránh O(n²) quá lớn
            if len(candidates) > CONSOLIDATION_SIM_CAP:
                candidates = sorted(
                    candidates,
                    key=lambda x: x[1].get("access_count", 0) + x[1].get("importance", 0),
                    reverse=True,
                )[:CONSOLIDATION_SIM_CAP]

            vecs = self._encode_batch_cached([e["text"] for _, e in candidates])
            consumed: set[int] = set()
            merged_total = 0

            for i, (idx_i, _) in enumerate(candidates):
                if idx_i in consumed:
                    continue
                cluster = [idx_i]
                vi = vecs[i]
                for j in range(i + 1, len(candidates)):
                    idx_j = candidates[j][0]
                    if idx_j in consumed:
                        continue
                    sim = float(np.dot(vi, vecs[j]))
                    if sim > threshold:
                        cluster.append(idx_j)

                if len(cluster) >= min_cluster:
                    texts = [self.memory_texts[idx]["text"] for idx in cluster]
                    summary = "Chủ đề lặp lại: " + " | ".join(
                        t[:80] for t in texts[:3])
                    self._add(summary, etype="reflective",
                              subtype="consolidation", importance=2.0)
                    for idx in cluster:
                        self.memory_texts[idx]["is_superseded"] = True
                        self.memory_texts[idx]["superseded_by"] = summary
                        consumed.add(idx)
                    merged_total += len(cluster)

            if merged_total > 0:
                self._save_async()
            return merged_total

    # ── Public API: reflection ────────────────────────────────────────────────

    def reflect(self) -> list[str]:
        """
        Sinh insight tổng quát dựa trên pattern dữ liệu.
        Đây là "self-reflection" — không cần LLM, chỉ thống kê.
        """
        with self._lock:
            insights: list[str] = []

            # 1. Entity subtypes phổ biến
            subtype_counter = Counter(
                e["subtype"] for e in self.memory_texts
                if e["type"] in ("entity", "semantic") and e["subtype"]
                and not e.get("is_superseded")
            )
            for subtype, count in subtype_counter.most_common(2):
                if count >= 2:
                    insights.append(f"User đã chia sẻ {count} thông tin về {subtype}.")

            # 2. Ký ức được recall nhiều nhất
            if self.memory_texts:
                top_mem = max(self.memory_texts, key=lambda e: e.get("access_count", 0))
                if top_mem.get("access_count", 0) >= 3:
                    snippet = top_mem["text"][:60]
                    insights.append(
                        f"Chủ đề lặp lại: '{snippet}' (recall {top_mem['access_count']} lần)."
                    )

            # 3. Session hiện tại
            if self._turn_count > 0:
                session_memories = [
                    e for e in self.memory_texts
                    if e.get("session_id") == self._session_id
                ]
                insights.append(
                    f"Phiên hiện tại: {self._turn_count} turns, "
                    f"{len(session_memories)} ký ức mới."
                )

            for insight in insights:
                self._add(f"Insight: {insight}", etype="reflective",
                          subtype="reflection", importance=2.5)

            if insights:
                self._save_async()
            return insights

    # ── Public API: end session (finalize episode) ────────────────────────────

    def end_session(self) -> dict:
        """
        Kết thúc phiên hiện tại: consolidate, reflect, và reset session state.
        Gọi khi user kết thúc hội thoại hoặc chuyển sang chủ đề mới hoàn toàn.
        """
        with self._lock:
            n_merged = self.consolidate()
            insights = self.reflect()
            self._session_id = uuid.uuid4().hex[:8]
            self._current_episode_id = None
            self._turn_count = 0
            self._turns_since_reflection = 0
            self._save_async()
            return {"consolidated": n_merged, "insights": insights}

    # ── Utilities & Debugging ─────────────────────────────────────────────────

    def forget(self, keyword: str) -> int:
        with self._lock:
            kw = keyword.lower()
            prev = len(self.memory_texts)
            self.memory_texts = [
                e for e in self.memory_texts if kw not in e["text"].lower()
            ]
            n_del = prev - len(self.memory_texts)
            if n_del > 0:
                self._rebuild_index()
                self._save_async()
                print(f"[MEM] Forgot {n_del} entries matching '{keyword}'.")
            return n_del

    def boost_importance(self, keyword: str, delta: float = 0.5):
        with self._lock:
            kw = keyword.lower()
            for e in self.memory_texts:
                if kw in e["text"].lower():
                    e["importance"] = round(
                        min(e.get("importance", 1.0) + delta, 5.0), 4)

    def stats(self) -> dict:
        with self._lock:
            now_ts = time.time()
            entities = [e for e in self.memory_texts if e["type"] in ("entity", "semantic")]
            episodic = [e for e in self.memory_texts if e["type"] in ("raw", "episodic")]
            reflective = [e for e in self.memory_texts if e["type"] == "reflective"]
            expired = sum(
                1 for e in self.memory_texts
                if e["type"] in ("raw", "episodic")
                and e.get("expire_at") and e["expire_at"] < now_ts
            )
            superseded = sum(1 for e in self.memory_texts if e.get("is_superseded"))
            subtypes: dict[str, int] = {}
            for e in entities:
                st = e.get("subtype", "")
                if st:
                    subtypes[st] = subtypes.get(st, 0) + 1
            avg_stability = (
                sum(e.get("stability", 1.0) for e in self.memory_texts)
                / max(len(self.memory_texts), 1)
            )
            return {
                "total": len(self.memory_texts),
                "entity": len(entities),
                "episodic": len(episodic),
                "reflective": len(reflective),
                "expired": expired,
                "superseded": superseded,
                "entity_types": subtypes,
                "avg_stability_days": round(avg_stability, 3),
                "embed_cache": len(self._cache),
                "faiss_total": self.index.ntotal,
                "session_id": self._session_id,
                "episode_id": self._current_episode_id,
                "turn_count": self._turn_count,
                "working_memory_size": len(self._working_memory),
                "associations": len(self._associations),
            }

    def debug_search(self, query: str, k: int = DEFAULT_K) -> list[dict]:
        with self._lock:
            if not self.memory_texts:
                return []
            n = len(self.memory_texts)
            k_fetch = min(max(k * 4, 16), n)
            vec = self._encode(query)
            D, I = self.index.search(vec, k_fetch)
            bm25 = dict(self._bm25.score(query, top_k=k_fetch))
            out = []
            now_ts = time.time()
            for cos, idx in zip(D[0], I[0]):
                if idx < 0:
                    continue
                e = self.memory_texts[idx]
                out.append({
                    "text": e["text"],
                    "type": e["type"],
                    "subtype": e.get("subtype", ""),
                    "cosine": round(float(cos), 4),
                    "bm25": round(bm25.get(int(idx), 0.0), 4),
                    "importance": e.get("importance", 1.0),
                    "decay": round(_decay_score(e, now_ts), 4),
                    "stability": round(e.get("stability", 1.0), 3),
                    "salience": e.get("salience", 1.0),
                    "accesses": e.get("access_count", 0),
                    "superseded": bool(e.get("is_superseded")),
                })
            return out[:k]

    def clear(self):
        with self._lock:
            self.index = faiss.IndexFlatIP(self.dimension)
            self.memory_texts = []
            self._text_set = set()
            self._text_to_idx = {}
            self._bm25 = _BM25()
            self._cache = _EmbedCache(EMBED_CACHE_SIZE)
            self._associations.clear()
            self._working_memory.clear()
            self.save()
            print("[MEM] Cleared.")