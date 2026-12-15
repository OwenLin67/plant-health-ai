import io
import json
import os
import random
import re
import tempfile
import time
import uuid
from datetime import date

import joblib
import pandas as pd
import streamlit as st
from google import genai
from google.genai import types
from PIL import Image, ImageOps
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# ==========================================
# 1. 基本設定、資料隔離與本機檔案讀寫
# ==========================================
DATA_DIR = "data"
IMAGE_DIR = os.path.join(DATA_DIR, "images")
FEEDBACK_FILE = os.path.join(DATA_DIR, "feedback.json")
RISK_DATASET_FILE = os.path.join(DATA_DIR, "env_risk_dataset.csv")
RISK_MODEL_FILE = os.path.join(DATA_DIR, "env_risk_model.joblib")
LEAF_CLS_MODEL_FILE = os.path.join(DATA_DIR, "leaf_mobilenetv2.pth")
LEAF_YOLO_MODEL_FILE = os.path.join(DATA_DIR, "leaf_yolo_best.pt")
os.makedirs(IMAGE_DIR, exist_ok=True)

# 病況自評對應數值（供折線圖繪製使用）
STATUS_SCORE_MAP = {
    "惡化": 1,
    "初次診斷": 2,
    "持平": 2,
    "好轉": 3,
    "健康": 4,
}

# 環境問卷選項（供 UI 與 scikit-learn 模型共用）
ENV_OPTIONS = [
    "室外陽台／庭院",
    "室內窗邊（有散射光）",
    "室內無自然光（靠植物燈）",
    "溫室／網室",
    "戶外直射(遮蔽少或無遮蔽)",
    "戶外散射(林下)",
    "其他",
]
SUNLIGHT_OPTIONS = [
    "全日照（6小時以上直射）",
    "半日照（2～5小時）",
    "散射光／陰涼處",
    "光線偏弱",
]
WATERING_OPTIONS = [
    "每天澆水",
    "每 2～3 天一次",
    "每週一次",
    "土乾才澆",
    "不固定／常忘記",
]
RECENT_EVENT_OPTIONS = [
    "最近常下雨／濕度高",
    "最近有施肥",
    "剛換盆或換土",
    "剛移動擺放位置",
    "環境通風較差",
    "曾看到小蟲或白色粉狀物",
]

RISK_CAT_FEATURES = ["environment", "sunlight", "watering"]
RISK_BIN_FEATURES = [
    "rain_humid",
    "fertilized",
    "repotted",
    "moved",
    "poor_ventilation",
    "saw_pests",
]

# 精簡後的 Gemini 模型選單（底層會自動支援備援切換與 503 等待重試）
GEMINI_MODEL_OPTIONS = {
    "快速模式（gemini-flash-lite-latest）": "gemini-flash-lite-latest",
    "標準模式（gemini-3.8-flash）": "gemini-3.8-flash",
    "進階模式（gemini-3.8-pro）": "gemini-3.8-pro",
}

FALLBACK_MODELS = [
    "gemini-flash-lite-latest",
    "gemini-3.5-flash-lite",
    "gemini-flash-latest",
    "gemini-3.8-flash",
]


def as_dict(value) -> dict:
    """確保回傳值為 dict，避免 AI 回傳 null 或非物件時觸發 AttributeError"""
    return value if isinstance(value, dict) else {}


def parse_bool(value, default: bool = False) -> bool:
    """安全解析布林值（防範模型回傳 'false' 字串被誤判為 True）"""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("true", "1", "yes", "是"):
            return True
        if text in ("false", "0", "no", "否", ""):
            return False
    return default if value is None else bool(value)


def parse_confidence(value) -> int:
    """從數值或文字中安全擷取 0～100 的辨識信心百分比"""
    match = re.search(r"\d+(?:\.\d+)?", str(value or ""))
    if not match:
        return 0
    return max(0, min(100, int(float(match.group(0)))))


def sanitize_filename(name: str) -> str:
    """清理下載檔名中的非法字元"""
    cleaned = re.sub(r'[\\/:*?"<>|\s]+', "_", str(name or "")).strip("_")
    return cleaned or "plant"


def atomic_write_json(filepath: str, data) -> None:
    """使用原子寫入存回 JSON，避免多人同時寫入或中斷導致檔案損毀"""
    target_dir = os.path.dirname(filepath) or "."
    os.makedirs(target_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=target_dir, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, filepath)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def get_diary_file(user_space: str) -> tuple[str, bool]:
    """
    依使用者空間代號回傳 (日記檔路徑, 是否因純非法符號而退回預設空間)。
    留白則沿用原本的 data/diary.json。
    """
    raw = user_space.strip()
    if not raw:
        return os.path.join(DATA_DIR, "diary.json"), False
    clean_id = re.sub(r"[^\w\u4e00-\u9fff-]", "", raw)
    if not clean_id:
        return os.path.join(DATA_DIR, "diary.json"), True
    return os.path.join(DATA_DIR, f"diary_{clean_id}.json"), False


def load_diary(diary_file: str) -> tuple[dict, str | None]:
    """從 JSON 檔案讀取植物日記資料（含檔案損毀防呆）"""
    if not os.path.exists(diary_file):
        return {}, None
    try:
        with open(diary_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {}, f"日記檔 `{os.path.basename(diary_file)}` 格式不是 JSON 物件，請檢查後再操作。"
        return data, None
    except (json.JSONDecodeError, OSError) as e:
        return {}, f"讀取 `{os.path.basename(diary_file)}` 失敗（檔案可能已損毀）：{e}"


def save_diary(diary_file: str, data: dict) -> None:
    """使用原子寫入存回植物日記 JSON"""
    atomic_write_json(diary_file, data)


# --- AI 回饋與糾錯經驗庫（Human-in-the-Loop） ---
def load_feedback() -> list[dict]:
    """讀取歷史使用者回饋與糾錯紀錄（含檔案損毀防呆）"""
    if not os.path.exists(FEEDBACK_FILE):
        return []
    try:
        with open(FEEDBACK_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def save_feedback(records: list[dict]) -> None:
    """使用原子寫入儲存回饋紀錄到 data/feedback.json"""
    atomic_write_json(FEEDBACK_FILE, records)


def build_feedback_context(max_items: int = 8) -> str:
    """將最近幾筆使用者糾錯與經驗整理成文字，供 AI 分析前參考"""
    records = load_feedback()
    if not records:
        return "目前尚無歷史糾錯紀錄。"

    lines = []
    for i, rec in enumerate(records[-max_items:], 1):
        lines.append(
            f"{i}. 日期：{rec.get('date', '未知')}｜"
            f"原先 AI 判讀：{rec.get('ai_guess', '未知')}｜"
            f"使用者評分：{rec.get('rating', '未評分')}｜"
            f"正確資訊／經驗補充：{rec.get('correction', '無')}"
        )
    return "\n".join(lines)


def save_image_bytes(image_bytes: bytes) -> str:
    """自動修正手機 EXIF 旋轉方向後轉存為 JPG，並回傳檔案路徑"""
    filename = f"{date.today().isoformat()}_{uuid.uuid4().hex[:8]}.jpg"
    filepath = os.path.join(IMAGE_DIR, filename)
    with Image.open(io.BytesIO(image_bytes)) as img:
        transposed = ImageOps.exif_transpose(img)
        transposed.convert("RGB").save(filepath, format="JPEG", quality=85)
    return filepath


def remove_image_safely(img_path: str | None) -> None:
    """安全移除單張本機照片"""
    if img_path and os.path.exists(img_path):
        try:
            os.remove(img_path)
        except OSError:
            pass


def get_entry_images(entry: dict) -> list[str]:
    """取得單筆日記所有存在的照片路徑（相容舊版 image_path 與新版 image_paths）"""
    paths = []
    for p in entry.get("image_paths") or []:
        if p and os.path.exists(p) and p not in paths:
            paths.append(p)
    single_p = entry.get("image_path")
    if single_p and os.path.exists(single_p) and single_p not in paths:
        paths.insert(0, single_p)
    return paths


def remove_entry_images(entry: dict) -> None:
    """刪除單筆日記關聯的所有本機照片"""
    paths = set(entry.get("image_paths") or [])
    if entry.get("image_path"):
        paths.add(entry["image_path"])
    for p in paths:
        remove_image_safely(p)


def prepare_image_for_ai(image_source, max_size: int = 1024) -> Image.Image:
    """修正 EXIF 方向並縮放圖片（1024px 兼顧速度與細小蟲害辨識）"""
    with Image.open(image_source) as img:
        transposed = ImageOps.exif_transpose(img)
        pil_img = transposed.convert("RGB")
        pil_img.thumbnail((max_size, max_size))
        return pil_img


def parse_json_safely(raw_text: str | None) -> dict:
    """安全解析 AI 回傳的 JSON 文字（防範空值、Markdown 標記與非物件型別）"""
    if not raw_text or not str(raw_text).strip():
        raise json.JSONDecodeError("AI 回傳內容為空", "", 0)
    cleaned = str(raw_text).strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            raise
        parsed = json.loads(match.group(0))

    if not isinstance(parsed, dict):
        raise json.JSONDecodeError("AI 回傳的不是 JSON 物件", cleaned, 0)
    return parsed


# ==========================================
# 2. 本機 scikit-learn 風險預測模型（免 API、.joblib）
# ==========================================
def build_default_risk_model() -> dict:
    """若尚未執行 train_risk_model.py 或選項已更新，自動建立 300 筆資料並訓練存成 .joblib"""
    rng = random.Random(42)
    env_weights = {
        "室外陽台／庭院": 14,
        "室內窗邊（有散射光）": 8,
        "室內無自然光（靠植物燈）": 20,
        "溫室／網室": 16,
        "戶外直射(遮蔽少或無遮蔽)": 15,
        "戶外散射(林下)": 11,
        "其他": 12,
    }
    sun_weights = {
        "全日照（6小時以上直射）": 6,
        "半日照（2～5小時）": 8,
        "散射光／陰涼處": 14,
        "光線偏弱": 22,
    }
    water_weights = {
        "每天澆水": 20,
        "每 2～3 天一次": 10,
        "每週一次": 6,
        "土乾才澆": 4,
        "不固定／常忘記": 15,
    }

    rows = []
    for _ in range(300):
        env = rng.choice(ENV_OPTIONS)
        sun = rng.choice(SUNLIGHT_OPTIONS)
        water = rng.choice(WATERING_OPTIONS)
        rain_humid = 1 if rng.random() < 0.35 else 0
        fertilized = 1 if rng.random() < 0.25 else 0
        repotted = 1 if rng.random() < 0.20 else 0
        moved = 1 if rng.random() < 0.25 else 0
        poor_ventilation = 1 if rng.random() < 0.35 else 0
        saw_pests = 1 if rng.random() < 0.25 else 0

        score = (
            env_weights.get(env, 12)
            + sun_weights[sun]
            + water_weights[water]
            + rain_humid * 14
            + fertilized * 4
            + repotted * 7
            + moved * 5
            + poor_ventilation * 18
            + saw_pests * 24
            + rng.gauss(0, 3.5)
        )
        rows.append(
            {
                "environment": env,
                "sunlight": sun,
                "watering": water,
                "rain_humid": rain_humid,
                "fertilized": fertilized,
                "repotted": repotted,
                "moved": moved,
                "poor_ventilation": poor_ventilation,
                "saw_pests": saw_pests,
                "risk_score": round(max(5.0, min(98.0, score)), 1),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(RISK_DATASET_FILE, index=False, encoding="utf-8-sig")

    X = df[RISK_CAT_FEATURES + RISK_BIN_FEATURES]
    y = df["risk_score"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), RISK_CAT_FEATURES),
            ("bin", "passthrough", RISK_BIN_FEATURES),
        ]
    )
    pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    artifact = {
        "model": pipeline,
        "env_options": ENV_OPTIONS,
        "mse": round(float(mean_squared_error(y_test, y_pred)), 2),
        "r2": round(float(r2_score(y_test, y_pred)), 4),
        "sample_count": len(df),
        "train_size": len(X_train),
        "test_size": len(X_test),
    }
    joblib.dump(artifact, RISK_MODEL_FILE)
    return artifact


@st.cache_resource
def load_risk_model() -> dict:
    """載入 .joblib 模型檔；若檔案不存在、選項已更新或版本不相容則自動重新訓練建立"""
    if os.path.exists(RISK_MODEL_FILE):
        try:
            artifact = joblib.load(RISK_MODEL_FILE)
            if (
                isinstance(artifact, dict)
                and "model" in artifact
                and artifact.get("env_options") == ENV_OPTIONS
            ):
                return artifact
        except Exception:
            pass
    return build_default_risk_model()


def predict_env_disease_risk(
    artifact: dict,
    env_choice: str,
    sunlight_choice: str,
    watering_choice: str,
    recent_events: list[str],
) -> tuple[float, str, str]:
    """透過已載入的 scikit-learn 模型即時預測環境染病風險（0～100 分）"""
    input_df = pd.DataFrame(
        [
            {
                "environment": env_choice,
                "sunlight": sunlight_choice,
                "watering": watering_choice,
                "rain_humid": 1 if "最近常下雨／濕度高" in recent_events else 0,
                "fertilized": 1 if "最近有施肥" in recent_events else 0,
                "repotted": 1 if "剛換盆或換土" in recent_events else 0,
                "moved": 1 if "剛移動擺放位置" in recent_events else 0,
                "poor_ventilation": 1 if "環境通風較差" in recent_events else 0,
                "saw_pests": 1 if "曾看到小蟲或白色粉狀物" in recent_events else 0,
            }
        ]
    )
    raw_score = float(artifact["model"].predict(input_df)[0])
    score = round(max(0.0, min(100.0, raw_score)), 1)

    if score >= 65:
        return score, "高風險", "環境偏悶濕或已有病蟲徵兆，建議優先加強通風、減少積水並拍照深度掃描。"
    if score >= 40:
        return score, "中風險", "部分環境條件容易誘發葉斑或根部不適，建議留意盆土乾濕並定期觀察葉背。"
    return score, "低風險", "目前種植與澆水條件整體穩定，持續維持通風與適度日照即可。"


# ==========================================
# 2.5 本機深度學習影像模型（路線 B：MobileNetV2 ＋ 路線 C：YOLOv8）
# ==========================================
@st.cache_resource
def load_leaf_classifier():
    """載入路線 B：MobileNetV2 病葉分類模型（若無檔案或未裝 torch 則安全略過）"""
    if not os.path.exists(LEAF_CLS_MODEL_FILE):
        return None
    try:
        import torch
        import torch.nn as nn
        from torchvision import models, transforms

        ckpt = torch.load(LEAF_CLS_MODEL_FILE, map_location="cpu", weights_only=False)
        class_names = ckpt["class_names"]
        model = models.mobilenet_v2(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(class_names))
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        return {
            "model": model,
            "class_names": class_names,
            "val_acc": ckpt.get("val_acc", "-"),
            "transform": tf,
        }
    except Exception:
        return None


def predict_leaf_classifier(cls_bundle: dict, image_bytes: bytes, top_k: int = 3) -> list[tuple[str, float]]:
    """執行 MobileNetV2 推論，回傳前 3 高機率病害類別"""
    import torch

    pil_img = prepare_image_for_ai(io.BytesIO(image_bytes), max_size=512)
    tensor = cls_bundle["transform"](pil_img).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(cls_bundle["model"](tensor), dim=1)[0]
    top_probs, top_idxs = torch.topk(probs, k=min(top_k, len(cls_bundle["class_names"])))
    return [
        (cls_bundle["class_names"][int(i)].replace("___", "｜").replace("_", " "), round(float(p) * 100, 1))
        for p, i in zip(top_probs, top_idxs)
    ]


@st.cache_resource
def load_leaf_yolo():
    """載入路線 C：YOLOv8 病葉框選偵測模型"""
    if not os.path.exists(LEAF_YOLO_MODEL_FILE):
        return None
    try:
        from ultralytics import YOLO

        return YOLO(LEAF_YOLO_MODEL_FILE)
    except Exception:
        return None


def predict_leaf_yolo(yolo_model, image_bytes: bytes, conf_thres: float = 0.25):
    """執行 YOLOv8 偵測，回傳 (畫好偵測框的 RGB 影像, 偵測清單)"""
    pil_img = prepare_image_for_ai(io.BytesIO(image_bytes), max_size=800)
    results = yolo_model.predict(pil_img, conf=conf_thres, verbose=False)
    res0 = results[0]
    plotted_rgb = res0.plot()[:, :, ::-1]  # BGR 轉 RGB 直接給 st.image 顯示

    detections = []
    if res0.boxes is not None and len(res0.boxes) > 0:
        for box in res0.boxes:
            cls_id = int(box.cls[0])
            conf = round(float(box.conf[0]) * 100, 1)
            label = str(res0.names.get(cls_id, cls_id)).replace("___", "｜").replace("_", " ")
            detections.append((label, conf))
    return plotted_rgb, detections


# ==========================================
# 3. Gemini API 呼叫層（含 503 自動等待重試＋備援切換）
# ==========================================
def call_gemini_with_fallback(
    api_key: str,
    model_name: str,
    contents: list,
    expect_json: bool = False,
    max_rounds: int = 2,
):
    """
    呼叫 Google Gemini：
    - 遇到 503／UNAVAILABLE：短暫等待（time.sleep）後切換備援模型，並支援多輪重試
    - 遇到 429／RESOURCE_EXHAUSTED：自動切換至其他備援模型
    - 遇到 404／NOT_FOUND：略過該不可用模型，下一輪不再重試
    """
    client = genai.Client(api_key=api_key.strip())
    candidate_models = list(dict.fromkeys([model_name, *FALLBACK_MODELS]))
    config = (
        types.GenerateContentConfig(response_mime_type="application/json")
        if expect_json
        else None
    )

    last_error = None
    active_models = list(candidate_models)

    for round_idx in range(max_rounds):
        next_round_models = []
        had_503 = False

        for current_model in active_models:
            try:
                response = client.models.generate_content(
                    model=current_model,
                    contents=contents,
                    config=config,
                )
                if not response.text:
                    raise json.JSONDecodeError("Gemini 回傳空內容", "", 0)
                if expect_json:
                    return parse_json_safely(response.text), current_model
                return response.text, current_model
            except json.JSONDecodeError as e:
                last_error = e
                next_round_models.append(current_model)
                continue
            except Exception as e:
                last_error = e
                err_msg = str(e)
                if "404" in err_msg or "NOT_FOUND" in err_msg:
                    continue
                if "503" in err_msg or "UNAVAILABLE" in err_msg:
                    had_503 = True
                    next_round_models.append(current_model)
                    time.sleep(2)
                    continue
                if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg:
                    next_round_models.append(current_model)
                    time.sleep(1)
                    continue
                raise e

        active_models = next_round_models
        if not active_models:
            break
        if round_idx < max_rounds - 1:
            time.sleep(3 if had_503 else 1.5)

    raise RuntimeError(
        f"Google AI 伺服器目前連線人數過多或免費額度已滿，已自動重試 {max_rounds} 輪仍無法連線，請稍等 15 秒後再試。（最後錯誤：{last_error}）"
    )


# ==========================================
# 4. 業務邏輯核心函式（多角度全面分析 / 跨日比對）
# ==========================================
def analyze_plant_comprehensive(
    api_key: str,
    model_name: str,
    image_bytes_list: list[bytes],
    care_feedback: dict,
) -> tuple[dict, str]:
    """傳送 1～3 張不同角度照片、環境回饋與歷史糾錯經驗給 Gemini，產出三模組 JSON"""
    pil_images = [
        prepare_image_for_ai(io.BytesIO(img_b), max_size=1024)
        for img_b in image_bytes_list
    ]

    recent_events = (
        "、".join(care_feedback["recent_events"])
        if care_feedback["recent_events"]
        else "無特別變化"
    )
    feedback_context = build_feedback_context(max_items=8)

    photo_count = len(pil_images)
    angle_hint = (
        f"本次共提供同一株植物的 {photo_count} 張不同角度照片，請交叉綜合觀察所有照片的整體株型、葉面、葉背與局部病徵。"
        if photo_count > 1
        else "請仔細觀察這張植物照片。"
    )

    dl_hint_line = (
        f"- 本機深度學習病葉模型初篩參考（僅供參考；若你判斷照片植物並非該模型訓練之作物，請直接忽略此項並以照片實際植物與病徵為準）：{care_feedback['dl_hint']}\n"
        if care_feedback.get("dl_hint")
        else ""
    )

    prompt = f"""
你是一位專業的植物分類學家、園藝照護師與植物病理顧問。
{angle_hint}
請結合使用者提供的環境與日常照護回饋，並參考過往歷史糾錯經驗，以簡潔精準的繁體中文（每個文字欄位控制在 15～50 字內）回傳「嚴格符合以下結構的純 JSON 物件」，不要加上 Markdown 標記或任何額外說明文字。

【使用者環境與日常照護回饋】
- 種植環境：{care_feedback['environment']}
- 每日日照狀況：{care_feedback['sunlight']}
- 平常澆水頻率：{care_feedback['watering']}
- 近期環境變化或照護動作：{recent_events}
- 本機機器學習環境風險預估：{care_feedback.get('ml_risk_summary', '未評估')}
{dl_hint_line}- 使用者補充說明：{care_feedback['extra_note'] or '無'}

【過往歷史回饋與糾錯經驗（請優先參考，避免重複誤判）】
{feedback_context}

【請嚴格依照此 JSON 欄位回傳】
{{
  "is_plant": true,
  "warning_message": "若照片不是植物或過於模糊，請填寫提醒重拍訊息；正常則留空字串",
  "basic_info": {{
    "common_name": "植物常見中文名稱（盡量精準到具體植物或品種）",
    "scientific_name": "拉丁學名",
    "classification": "植物分類（科、屬與類型，例如：天南星科 / 龜背芋屬 / 多年生草本）",
    "confidence_percent": 88,
    "confidence_reason": "簡述依照片哪些特徵（含多角度線索）估算出此辨識準確率百分比",
    "overview": "植物基本資訊與簡介（原產地、習性與用途等，約 2～3 句）",
    "leaf_flower_features": "樹葉與花朵的外貌特徵描述（葉形、葉脈、顏色、花序特色）",
    "stem_size": "該植物一般成株的莖幹高度、粗細與株型範圍"
  }},
  "daily_care": {{
    "current_light_status": "結合照片與回饋判斷目前光照是否充足及依據",
    "current_water_status": "結合照片與回饋判斷目前水分是否充足、缺水或過濕",
    "current_space_status": "從照片評估目前盆器或生長空間是否足夠",
    "watering_advice": "建議澆水頻率與給水方式",
    "fertilizing_advice": "是否需要施肥、建議肥料類型與頻率",
    "pruning_advice": "是否需要修剪與修剪建議",
    "soil_type": "適合的土質與介質配方",
    "temperature_range": "最適生長溫度範圍（例如 18°C～28°C）",
    "extra_care_tips": "其他該植物額外資訊（如濕度需求、通風、換盆時機、毒性或季節提醒）"
  }},
  "health": {{
    "is_healthy": false,
    "disease_name": "病害或蟲害名稱（若健康請填「健康，無明顯病蟲害」）",
    "severity": "無／輕微／中度／嚴重",
    "pathogen_type": "造成此病害的病原類型與名稱（如真菌／細菌／病毒／蟲害／生理性障礙；若健康請填「無」）",
    "symptoms_observed": "從照片觀察到的具體病徵或異常外觀（若有多張照片可註明第幾張看到的特徵）",
    "pathogen_hosts": "該病原通常多感染哪些植物（若健康請填「目前無感染病原」）",
    "pathogen_mortality": "感染後的死亡率或對植株危害程度評估（若健康請填「無風險」）",
    "pathogen_environment": "最適合該病原生長與擴散的環境條件（若健康請填「無」）",
    "cause_analysis": "結合照片症狀、種植環境與使用者日常照護回饋，進一步分析最可能的致病原因",
    "improvement_steps": [
      "具體改善與處理步驟 1（優先處理）",
      "具體改善與處理步驟 2",
      "具體改善與處理步驟 3"
    ],
    "follow_up_interval": "建議隔幾天記錄植物日記以及觀察好轉／惡化重點"
  }}
}}
"""
    contents: list[object] = [prompt]
    for idx, pil_img in enumerate(pil_images, 1):
        contents.append(f"【照片角度 {idx}】")
        contents.append(pil_img)

    return call_gemini_with_fallback(
        api_key=api_key,
        model_name=model_name,
        contents=contents,
        expect_json=True,
    )


def format_analysis_markdown(result: dict) -> str:
    """將三模組 JSON 轉為完整 Markdown 報告，供寫入日記與下載存檔"""
    basic = as_dict(result.get("basic_info"))
    care = as_dict(result.get("daily_care"))
    health = as_dict(result.get("health"))
    steps = health.get("improvement_steps") or []
    if isinstance(steps, str):
        steps = [steps]
    elif not isinstance(steps, list):
        steps = [str(steps)]
    steps_md = "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1)) or "無特別處置"
    conf_val = parse_confidence(basic.get("confidence_percent"))

    return f"""# 🌿 AI 植物全面分析報告

## 🌱 一、基本辨識
- **名稱與學名**：{basic.get('common_name', '未知')}（*{basic.get('scientific_name', '未知')}*）
- **植物分類**：{basic.get('classification', '未知')}
- **辨識準確率（AI 信心值）**：{conf_val}%（{basic.get('confidence_reason', '依影像特徵估算')}）
- **植物概述**：{basic.get('overview', '無')}
- **樹葉與花朵外貌**：{basic.get('leaf_flower_features', '無')}
- **莖幹高粗與株型**：{basic.get('stem_size', '無')}

## 💧 二、日常照護
- **目前生長狀況**：
  - 光照：{care.get('current_light_status', '無')}
  - 水分：{care.get('current_water_status', '無')}
  - 空間：{care.get('current_space_status', '無')}
- **照護建議**：
  - 澆水頻率：{care.get('watering_advice', '無')}
  - 是否施肥：{care.get('fertilizing_advice', '無')}
  - 修剪建議：{care.get('pruning_advice', '無')}
- **額外生長資訊**：
  - 適合土質：{care.get('soil_type', '無')}
  - 生長溫度：{care.get('temperature_range', '無')}
  - 額外提醒：{care.get('extra_care_tips', '無')}

## 🩺 三、健康與病害掃描
- **病害判定**：{health.get('disease_name', '無')}（嚴重程度：{health.get('severity', '無')}）
- **造成病原**：{health.get('pathogen_type', '無')}
- **觀察徵狀**：{health.get('symptoms_observed', '無')}
- **病源相關資訊**：
  - 多感染何種植物：{health.get('pathogen_hosts', '無')}
  - 感染死亡率／危害風險：{health.get('pathogen_mortality', '無')}
  - 適合病原生長環境：{health.get('pathogen_environment', '無')}
- **環境與日常照護致病分析**：{health.get('cause_analysis', '無')}
- **改善方式**：
{steps_md}
- **建議追蹤週期**：{health.get('follow_up_interval', '無')}
"""


def analyze_recovery_trend(
    api_key: str, model_name: str, plant_data: dict
) -> tuple[str, str]:
    """讀取初始診斷與最近 5 筆依日期排序的日記（含照片），讓 Gemini 分析復原趨勢"""
    entries = plant_data.get("entries") or []
    sorted_entries = sorted(entries, key=lambda e: e.get("date", ""))
    recent_entries = sorted_entries[-5:]

    intro_prompt = f"""
你是一位追蹤植物康復進度的專業園藝顧問。
植物名稱：{plant_data.get('name', '未命名植物')}
初始 AI 完整分析紀錄：
{plant_data.get('initial_diagnosis', '無初始診斷紀錄')}

以下是這株植物最近 {len(recent_entries)} 筆依時間順序排列的觀察日記與照片，請綜合比對文字與圖片變化，並用繁體中文回答：
1. **整體復原趨勢評估**（明顯改善／緩慢好轉／持平／疑似惡化）與具體觀察理由
2. **目前處置方式檢討**：使用者執行的照護動作是否有效？
3. **未來 3 天調整建議**：接下來應該維持、增加或停止哪些動作？
"""
    contents: list[object] = [intro_prompt]

    for idx, entry in enumerate(recent_entries, 1):
        actions_list = entry.get("actions") or []
        actions_str = "、".join(actions_list) if actions_list else "無特別處置"
        entry_text = (
            f"\n--- 第 {idx} 筆日記（日期：{entry.get('date', '未知')}）---\n"
            f"病況自評：{entry.get('status', '持平')}\n"
            f"當日處置：{actions_str}\n"
            f"觀察筆記：{entry.get('note') or '無'}\n"
        )
        contents.append(entry_text)

        for img_path in get_entry_images(entry)[:2]:
            contents.append(prepare_image_for_ai(img_path, max_size=640))

    return call_gemini_with_fallback(
        api_key=api_key,
        model_name=model_name,
        contents=contents,
        expect_json=False,
    )


# ==========================================
# 5. Streamlit 網頁介面設定
# ==========================================
st.set_page_config(page_title="AI 植物辨識、照護與健康診斷", page_icon="🌿", layout="wide")
# --- 森林系美編 CSS 與頂部橫幅 ---
st.markdown(
    """
    <style>
    /* 隱藏底部預設浮水印（保留頂部列，確保手機版左上角 >> 側邊欄按鈕可正常點開） */
    footer {visibility: hidden;}

    /* 主容器上方留白微調 */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* 頂部漸層主視覺橫幅 */
    .plant-hero {
        background: linear-gradient(135deg, #1B5E20 0%, #2E7D32 55%, #558B2F 100%);
        padding: 1.8rem 2rem;
        border-radius: 18px;
        color: #FFFFFF;
        box-shadow: 0 8px 24px rgba(27, 94, 32, 0.16);
        margin-bottom: 1.4rem;
    }
    .plant-hero h1 {
        color: #FFFFFF !important;
        font-size: 1.9rem !important;
        font-weight: 700 !important;
        margin: 0 0 0.45rem 0 !important;
        letter-spacing: 0.5px;
    }
    .plant-hero p {
        color: #E8F5E9 !important;
        font-size: 0.98rem !important;
        margin: 0 0 0.9rem 0 !important;
    }
    .hero-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .hero-badge {
        background: rgba(255, 255, 255, 0.18);
        border: 1px solid rgba(255, 255, 255, 0.3);
        color: #FFFFFF;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 500;
    }

    /* 卡片容器圓角與微陰影 */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF;
        border-radius: 14px !important;
        border: 1px solid #DCE8DF !important;
        box-shadow: 0 2px 10px rgba(27, 59, 43, 0.05);
        padding: 0.3rem;
    }

    /* 數據指標卡（st.metric）美化 */
    [data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #DCE8DF;
        border-left: 5px solid #2E7D32;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        box-shadow: 0 2px 8px rgba(27, 59, 43, 0.04);
    }

    /* 主分頁與子分頁標籤美化 */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #EBF3ED;
        padding: 6px;
        border-radius: 12px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 16px;
        font-weight: 600;
        color: #2C4A3B;
    }
    .stTabs [aria-selected="true"] {
        background-color: #FFFFFF !important;
        color: #1B5E20 !important;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.08);
    }

    /* 主要操作按鈕圓角與懸停微浮起 */
    .stButton > button[kind="primary"],
    .stFormSubmitButton > button[kind="primary"] {
        border-radius: 10px;
        font-weight: 600;
        box-shadow: 0 4px 12px rgba(46, 125, 50, 0.22);
        transition: all 0.2s ease;
    }
    .stButton > button[kind="primary"]:hover,
    .stFormSubmitButton > button[kind="primary"]:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 16px rgba(46, 125, 50, 0.3);
    }

    /* 側邊欄右邊界柔和分隔 */
    [data-testid="stSidebar"] {
        border-right: 1px solid #DCE8DF;
    }
    </style>

    <div class="plant-hero">
        <h1>🌿 AI 植物辨識、日常照護與健康診斷系統</h1>
        <p>結合本機環境風險預測、深度學習病葉快篩與雲端多模態 AI，打造你的專屬智慧植栽病歷</p>
        <div class="hero-badges">
            <span class="hero-badge">📸 多角度辨識</span>
            <span class="hero-badge">📊 環境染病風險模型</span>
            <span class="hero-badge">🔬 本機深度學習快篩</span>
            <span class="hero-badge">📔 跨日復原追蹤日記</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if "last_analysis" not in st.session_state:
    st.session_state.last_analysis = None
if "last_model_used" not in st.session_state:
    st.session_state.last_model_used = ""
if "last_image_bytes_list" not in st.session_state:
    st.session_state.last_image_bytes_list = []
if "last_feedback_note" not in st.session_state:
    st.session_state.last_feedback_note = ""
if "analysis_id" not in st.session_state:
    st.session_state.analysis_id = ""
if "feedback_saved_aid" not in st.session_state:
    st.session_state.feedback_saved_aid = ""

# 載入本機機器學習與深度學習模型（免 API）
risk_artifact = load_risk_model()
leaf_cls_bundle = load_leaf_classifier()
leaf_yolo_model = load_leaf_yolo()

# --- 左側邊欄：Gemini 設定 ＋ 本機模型狀態 ＋ 個人空間代號 ＋ AI 經驗庫 ---
with st.sidebar:
    st.header("⚙️ Gemini API 設定")
    api_key = st.text_input(
        "Google AI Studio API Key",
        type="password",
        value=os.getenv("GEMINI_API_KEY", ""),
        help="請至 aistudio.google.com 取得 API Key 並貼上（僅暫存於本次連線，不會存檔）",
    )
    selected_model_label = st.selectbox(
        "選擇分析模式",
        options=list(GEMINI_MODEL_OPTIONS.keys()),
        index=0,
        help="預設使用速度最快的輕量模型；若遇 503 尖峰塞車會自動等待重試並切換備援模型",
    )
    model_name = GEMINI_MODEL_OPTIONS[selected_model_label]

    st.caption("🔒 你的 API Key 僅暫存於本次瀏覽器連線，不會存檔也不會與他人共享。")
    st.divider()

    st.header("🧠 本機自訓模型狀態")
    cls_status = (
        f"`✅ 已載入（{len(leaf_cls_bundle['class_names'])} 類）`"
        if leaf_cls_bundle
        else "`⚪ 未啟用`"
    )
    st.caption(
        f"• 環境風險回歸：`✅ 已載入`\n"
        f"• MobileNetV2 分類：{cls_status}\n"
        f"• YOLOv8 病葉偵測：{'`✅ 已載入`' if leaf_yolo_model else '`⚪ 未啟用`'}"
    )
    st.divider()

    st.header("👤 植物日記空間")
    user_space = st.text_input(
        "個人空間代號（選填）",
        placeholder="留白使用預設空間；可輸入暱稱隔離日記",
        help="多人共用時，輸入專屬代號即可建立獨立的植物日記檔案（限中英文、數字、底線與連字號）",
    )
    diary_file, invalid_space = get_diary_file(user_space)
    if invalid_space:
        st.warning("空間代號僅支援中英文、數字、底線與連字號，已暫時切換回預設空間。")

    diary_data, load_error = load_diary(diary_file)
    if load_error:
        st.error(load_error)
        st.stop()

    feedback_records = load_feedback()

    m_col1, m_col2 = st.columns(2)
    with m_col1:
        st.metric("已追蹤植物", f"{len(diary_data)} 株")
    with m_col2:
        st.metric("AI 優化經驗", f"{len(feedback_records)} 筆")
    st.caption(f"目前讀取檔案：`{os.path.basename(diary_file)}`")

    if feedback_records:
        with st.expander(f"🧠 檢視最近 AI 糾錯經驗（{len(feedback_records)} 筆）"):
            for i, rec in enumerate(reversed(feedback_records[-5:]), 1):
                st.caption(
                    f"{i}. [{rec.get('date', '')}] {rec.get('ai_guess', '未知')} → "
                    f"**{rec.get('rating', '')}**：{rec.get('correction', '')}"
                )
            if st.button("🗑️ 清空經驗庫", key="clear_feedback_btn"):
                save_feedback([])
                st.rerun()

# --- 主畫面分頁 ---
tab1, tab2 = st.tabs(["📸 植物全面分析（辨識・照護・健康）", "📔 每日植物日記與復原追蹤"])

# ==========================================
# 分頁 1：多角度拍照／上傳 + 本機深度學習快篩 + 環境回饋 + 三大模組結果
# ==========================================
with tab1:
    st.subheader("步驟 1：拍攝或上傳植物照片（支援多角度綜合判讀）")
    input_mode = st.radio(
        "選擇照片來源", ["上傳照片（支援多張角度）", "開啟相機拍照"], horizontal=True
    )

    current_image_bytes_list: list[bytes] = []
    if input_mode == "上傳照片（支援多張角度）":
        uploaded_files = st.file_uploader(
            "請選擇 1～3 張植物照片（建議搭配：全株外觀＋葉面特寫＋葉背／病斑）",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
        )
        if uploaded_files:
            if len(uploaded_files) > 3:
                st.warning("為維持分析速度與準確度，單次最多分析 3 張照片，已自動選取前 3 張。")
                uploaded_files = uploaded_files[:3]
            current_image_bytes_list = [f.getvalue() for f in uploaded_files]
    else:
        camera_file = st.camera_input("請將鏡頭對準植物拍照（建議拍到葉片、莖部或異常部位）")
        if camera_file is not None:
            current_image_bytes_list = [camera_file.getvalue()]

    dl_hints: list[str] = []
    if current_image_bytes_list:
        st.caption(f"已載入 {len(current_image_bytes_list)} 張照片準備進行綜合分析：")
        preview_cols = st.columns(min(len(current_image_bytes_list), 3))
        for idx, (col, img_b) in enumerate(zip(preview_cols, current_image_bytes_list), 1):
            with col:
                st.image(img_b, caption=f"角度照片 {idx}", use_container_width=True)

        # --- 本機深度學習模型即時初篩（路線 B：MobileNetV2 ＋ 路線 C：YOLOv8，免 API） ---
        if leaf_cls_bundle or leaf_yolo_model:
            with st.container(border=True):
                st.markdown("#### 🔬 本機深度學習病葉即時快篩（Kaggle 自訓模型・免 API）")
                use_local_dl = st.checkbox(
                    "啟用本機農作物病葉快篩（若拍攝觀葉植物、花卉或非訓練作物，可取消勾選避免誤判）",
                    value=True,
                )
                if use_local_dl:
                    dl_col1, dl_col2 = st.columns(2)

                    with dl_col1:
                        if leaf_cls_bundle:
                            top_preds = predict_leaf_classifier(leaf_cls_bundle, current_image_bytes_list[0])
                            best_name, best_conf = top_preds[0]
                            dl_hints.append(f"MobileNetV2分類 Top-1：{best_name}（{best_conf}%）")
                            st.metric("🍃 MobileNetV2 病葉分類（Top-1）", best_name, delta=f"信心值 {best_conf}%")
                            st.caption(
                                f"支援類別：{len(leaf_cls_bundle['class_names'])} 類｜"
                                f"Kaggle 驗證集準確率：{leaf_cls_bundle['val_acc']}%｜候選排名："
                            )
                            for rank, (cname, cprob) in enumerate(top_preds, 1):
                                st.progress(int(round(cprob)), text=f"#{rank} {cname}（{cprob}%）")
                        else:
                            st.info("未偵測到 `data/leaf_mobilenetv2.pth`（路線 B 模型）")

                    with dl_col2:
                        if leaf_yolo_model:
                            plotted_img, dets = predict_leaf_yolo(leaf_yolo_model, current_image_bytes_list[0])
                            st.markdown("**🎯 YOLOv8 病葉定位框選結果**")
                            st.image(plotted_img, use_container_width=True)
                            if dets:
                                det_text = "、".join(f"{lb} ({cf}%)" for lb, cf in dets[:5])
                                dl_hints.append(f"YOLOv8偵測：{det_text}")
                                st.caption(f"偵測目標：{det_text}")
                            else:
                                st.caption("未框選出明顯病葉目標（可嘗試靠近葉片單拍）")
                        else:
                            st.info("未偵測到 `data/leaf_yolo_best.pt`（路線 C 模型）")

    st.subheader("步驟 2：填寫環境與日常照護回饋（協助判斷生長現況與致病原因）")
    fb_c1, fb_c2, fb_c3 = st.columns(3)
    with fb_c1:
        env_choice = st.selectbox("種植環境", ENV_OPTIONS)
    with fb_c2:
        sunlight_choice = st.selectbox("每日日照狀況", SUNLIGHT_OPTIONS)
    with fb_c3:
        watering_choice = st.selectbox("平常澆水頻率", WATERING_OPTIONS)

    recent_events = st.multiselect(
        "近期環境變化或照護紀錄（可複選）",
        RECENT_EVENT_OPTIONS,
    )
    extra_note = st.text_input(
        "其他補充說明（選填）",
        placeholder="例如：陽台種的小番茄，這兩天剛下過雨，葉背有白點...",
    )

    # --- 免 API：本機 scikit-learn 環境染病風險即時評分 ---
    risk_score, risk_level, risk_hint = predict_env_disease_risk(
        risk_artifact, env_choice, sunlight_choice, watering_choice, recent_events
    )
    with st.container(border=True):
        rk_c1, rk_c2 = st.columns([1, 3])
        with rk_c1:
            level_icon = "🔴" if risk_level == "高風險" else ("🟡" if risk_level == "中風險" else "🟢")
            st.metric(
                "🧪 本機 ML 環境染病風險（免 API）",
                f"{risk_score} / 100",
                delta=f"{level_icon} {risk_level}",
                delta_color="inverse" if risk_level == "高風險" else "off",
            )
        with rk_c2:
            st.progress(
                int(round(risk_score)),
                text=f"即時風險預測：{risk_score} 分（{risk_level}）— 更改上方環境選項會即時重算，不消耗 API 額度",
            )
            st.caption(f"💡 建議：{risk_hint}")
            with st.expander("查看本機機器學習模型資訊（scikit-learn + joblib）"):
                st.markdown(
                    f"- **模型演算法**：`OneHotEncoder` ＋ `LinearRegression`（線性回歸）\n"
                    f"- **資料集切分**：共 {risk_artifact.get('sample_count', 300)} 筆（訓練集 70%：{risk_artifact.get('train_size', 210)} 筆／測試集 30%：{risk_artifact.get('test_size', 90)} 筆）\n"
                    f"- **測試集評估指標**：MSE = `{risk_artifact.get('mse', '-')}` ｜ R² = `{risk_artifact.get('r2', '-')}`\n"
                    f"- **載入模型檔案**：`{RISK_MODEL_FILE}`"
                )

    if current_image_bytes_list:
        btn_label = (
            f"🔍 開始全面 AI 分析（綜合 {len(current_image_bytes_list)} 張角度照片）"
            if len(current_image_bytes_list) > 1
            else "🔍 開始全面 AI 分析（辨識＋照護＋健康）"
        )
        if st.button(btn_label, type="primary"):
            if not api_key.strip():
                st.warning("請先在左側邊欄輸入 Google AI Studio API Key。")
            else:
                care_feedback = {
                    "environment": env_choice,
                    "sunlight": sunlight_choice,
                    "watering": watering_choice,
                    "recent_events": recent_events,
                    "extra_note": extra_note,
                    "ml_risk_summary": f"{risk_score} 分（{risk_level}）",
                    "dl_hint": "；".join(dl_hints),
                }
                with st.spinner(
                    f"正在呼叫 Gemini（{model_name}）分析 {len(current_image_bytes_list)} 張照片（若遇忙碌將自動等待重試與切換備援）..."
                ):
                    try:
                        analysis, used_model = analyze_plant_comprehensive(
                            api_key, model_name, current_image_bytes_list, care_feedback
                        )
                        st.session_state.last_analysis = analysis
                        st.session_state.last_model_used = used_model
                        st.session_state.last_image_bytes_list = current_image_bytes_list
                        st.session_state.last_feedback_note = (
                            f"環境：{env_choice}｜日照：{sunlight_choice}｜澆水：{watering_choice}｜ML風險：{risk_score}分（{risk_level}）"
                            + (f"｜補充：{extra_note}" if extra_note else "")
                        )
                        st.session_state.analysis_id = uuid.uuid4().hex[:6]
                        st.session_state.feedback_saved_aid = ""
                    except json.JSONDecodeError:
                        st.error("AI 回傳的內容未完整符合 JSON 格式，建議重試一次或切換分析模式。")
                    except Exception as e:
                        st.error(f"呼叫 API 發生錯誤：{e}")

    # --- 顯示三大模組分析結果 ---
    if isinstance(st.session_state.last_analysis, dict):
        res = st.session_state.last_analysis
        st.divider()

        if not parse_bool(res.get("is_plant"), default=True):
            st.warning(res.get("warning_message") or "照片似乎不是植物或過於模糊，請重新對焦拍攝。")
        else:
            if res.get("warning_message"):
                st.info(res["warning_message"])

            basic = as_dict(res.get("basic_info"))
            care = as_dict(res.get("daily_care"))
            health = as_dict(res.get("health"))
            is_healthy = parse_bool(health.get("is_healthy"), default=False)
            aid = st.session_state.analysis_id

            header_col1, header_col2 = st.columns([3, 1])
            with header_col1:
                st.subheader("步驟 3：AI 綜合分析報告")
                if st.session_state.last_model_used:
                    photo_cnt = len(st.session_state.last_image_bytes_list)
                    st.caption(
                        f"本次分析使用：`{st.session_state.last_model_used}` ｜ 綜合分析照片數：{photo_cnt} 張 ｜ 已載入歷史優化經驗：{len(feedback_records)} 筆"
                    )
            with header_col2:
                report_md = format_analysis_markdown(res)
                safe_name = sanitize_filename(basic.get("common_name", "plant"))
                st.download_button(
                    label="📥 下載完整分析報告",
                    data=report_md,
                    file_name=f"{safe_name}_分析報告.md",
                    mime="text/markdown",
                )

            sub_tab1, sub_tab2, sub_tab3 = st.tabs(
                ["🌱 基本辨識", "💧 日常照護", "🩺 健康與病害掃描"]
            )

            # ---- 子分頁 1：基本辨識 ----
            with sub_tab1:
                conf_val = parse_confidence(basic.get("confidence_percent"))

                m1, m2, m3 = st.columns([2, 2, 1])
                with m1:
                    st.metric("辨識植物名稱", basic.get("common_name", "無法判定"))
                with m2:
                    st.metric("拉丁學名", basic.get("scientific_name", "未知"))
                with m3:
                    st.metric("辨識準確率", f"{conf_val}%")

                st.progress(
                    conf_val,
                    text=f"AI 辨識信心值：{conf_val}%（{basic.get('confidence_reason', '依影像特徵估算')}）",
                )

                with st.container(border=True):
                    st.markdown(f"**📚 植物分類：** {basic.get('classification', '無資料')}")
                    st.markdown(f"**📝 植物概述：** {basic.get('overview', '無資料')}")

                f1, f2 = st.columns(2)
                with f1:
                    with st.container(border=True):
                        st.markdown("#### 🍃 樹葉與花朵外貌")
                        st.write(basic.get("leaf_flower_features", "無資料"))
                with f2:
                    with st.container(border=True):
                        st.markdown("#### 📏 莖幹高度與粗細")
                        st.write(basic.get("stem_size", "無資料"))

            # ---- 子分頁 2：日常照護 ----
            with sub_tab2:
                st.markdown("#### 🔎 目前生長狀況辨識")
                s1, s2, s3 = st.columns(3)
                with s1:
                    with st.container(border=True):
                        st.markdown("**☀️ 光照狀況**")
                        st.write(care.get("current_light_status", "無資料"))
                with s2:
                    with st.container(border=True):
                        st.markdown("**💧 水分狀況**")
                        st.write(care.get("current_water_status", "無資料"))
                with s3:
                    with st.container(border=True):
                        st.markdown("**🪴 生長空間**")
                        st.write(care.get("current_space_status", "無資料"))

                st.markdown("#### 🛠️ 日常照護建議")
                a1, a2, a3 = st.columns(3)
                with a1:
                    with st.container(border=True):
                        st.markdown("**🚿 澆水頻率**")
                        st.write(care.get("watering_advice", "無資料"))
                with a2:
                    with st.container(border=True):
                        st.markdown("**🧪 是否施肥**")
                        st.write(care.get("fertilizing_advice", "無資料"))
                with a3:
                    with st.container(border=True):
                        st.markdown("**✂️ 修剪意見**")
                        st.write(care.get("pruning_advice", "無資料"))

                st.markdown("#### 🌍 其他該植物額外資訊")
                with st.container(border=True):
                    st.markdown(f"- **適合土質與介質：** {care.get('soil_type', '無資料')}")
                    st.markdown(f"- **適合生長溫度：** {care.get('temperature_range', '無資料')}")
                    st.markdown(f"- **其他照護重點：** {care.get('extra_care_tips', '無資料')}")

            # ---- 子分頁 3：健康與病害掃描 ----
            with sub_tab3:
                if is_healthy:
                    st.success(f"健康狀態：{health.get('disease_name', '健康，無明顯病蟲害')}")
                else:
                    st.error(
                        f"病害掃描結果：{health.get('disease_name', '疑似異常')}｜嚴重程度：{health.get('severity', '待確認')}"
                    )

                h1, h2 = st.columns(2)
                with h1:
                    with st.container(border=True):
                        st.markdown("#### 🦠 病害與病原判定")
                        st.markdown(f"- **造成病原：** {health.get('pathogen_type', '無資料')}")
                        st.markdown(f"- **觀察到的病徵：** {health.get('symptoms_observed', '無資料')}")
                with h2:
                    with st.container(border=True):
                        st.markdown("#### 📖 病源相關資訊")
                        st.markdown(f"- **多感染何種植物：** {health.get('pathogen_hosts', '無資料')}")
                        st.markdown(f"- **感染死亡率／風險：** {health.get('pathogen_mortality', '無資料')}")
                        st.markdown(f"- **適合病原生長環境：** {health.get('pathogen_environment', '無資料')}")

                with st.container(border=True):
                    st.markdown("#### 🧠 結合環境與日常照護回饋之致病原因分析")
                    st.write(health.get("cause_analysis", "無資料"))

                with st.container(border=True):
                    st.markdown("#### 💊 改善方式")
                    steps = health.get("improvement_steps") or []
                    if isinstance(steps, str):
                        steps = [steps]
                    elif not isinstance(steps, list):
                        steps = [str(steps)]
                    if steps:
                        for idx, step in enumerate(steps, 1):
                            st.markdown(f"{idx}. {step}")
                    else:
                        st.write("無特別處置")
                    st.caption(f"⏱️ 建議觀察週期：{health.get('follow_up_interval', '每 2～3 天記錄一次')}")

            # --- AI 診斷回饋與自我優化經驗庫（Human-in-the-Loop） ---
            st.divider()
            st.subheader("🧠 優化 AI：這份分析準確嗎？（存入經驗庫，下次自動參考）")
            if st.session_state.feedback_saved_aid == aid:
                st.success("✅ 已寫入 `data/feedback.json` 經驗庫！下次執行 AI 分析時將會自動參考這筆紀錄。")

            with st.form(f"feedback_form_{aid}"):
                fb_rating = st.radio(
                    "本次辨識與診斷滿意度",
                    ["準確無誤", "部分偏差（需要微調）", "明顯誤判（需要糾正）"],
                    horizontal=True,
                )
                fb_correction = st.text_input(
                    "補充正確植物名、實際病害，或日後分析該注意的經驗",
                    placeholder="例如：這其實是豬籠草不是瓶子草，葉緣焦枯是因為空氣太乾而非病菌。",
                )
                if st.form_submit_button("💾 儲存至 AI 優化經驗庫"):
                    if not fb_correction.strip() and fb_rating != "準確無誤":
                        st.warning("若有偏差或誤判，請簡短填寫正確資訊讓 AI 學習。")
                    else:
                        records = load_feedback()
                        records.append(
                            {
                                "date": date.today().isoformat(),
                                "ai_guess": f"{basic.get('common_name', '未知')} / {health.get('disease_name', '未知')}",
                                "rating": fb_rating,
                                "correction": fb_correction.strip() or "辨識結果正確，可維持此判斷標準",
                            }
                        )
                        save_feedback(records)
                        st.session_state.feedback_saved_aid = aid
                        st.rerun()

            # --- 步驟 4：一鍵加入植物日記 ---
            st.divider()
            st.subheader("步驟 4：將這株植物加入每日日記追蹤")
            default_name = basic.get("common_name", "")

            with st.form(f"add_from_diagnosis_{aid}"):
                plant_name = st.text_input(
                    "幫這株植物取個名字（已自動帶入辨識結果，可自行修改）",
                    value=default_name,
                    placeholder="例如：陽台 1 號玫瑰",
                )
                initial_note = st.text_input(
                    "初始備註（選填）",
                    value=st.session_state.last_feedback_note,
                )
                submitted = st.form_submit_button("💾 建立植物檔案並寫入第一筆日記")

                if submitted:
                    if not plant_name.strip():
                        st.warning("請輸入植物名稱。")
                    else:
                        plant_id = uuid.uuid4().hex[:8]
                        saved_paths = [
                            save_image_bytes(b)
                            for b in st.session_state.last_image_bytes_list
                        ]
                        diary_data[plant_id] = {
                            "name": plant_name.strip(),
                            "created_at": date.today().isoformat(),
                            "initial_diagnosis": format_analysis_markdown(res),
                            "entries": [
                                {
                                    "date": date.today().isoformat(),
                                    "status": "健康" if is_healthy else "初次診斷",
                                    "actions": [],
                                    "note": initial_note or "初次拍照建立完整分析紀錄",
                                    "image_path": saved_paths[0] if saved_paths else None,
                                    "image_paths": saved_paths,
                                }
                            ],
                        }
                        save_diary(diary_file, diary_data)
                        st.success(f"已建立「{plant_name}」！請切換到「每日植物日記」分頁查看。")
                        st.session_state.last_analysis = None
                        st.session_state.last_image_bytes_list = []
                        st.rerun()

# ==========================================
# 分頁 2：每日植物日記、趨勢折線圖、前後對比與 AI 跨日追蹤
# ==========================================
with tab2:
    with st.expander("➕ 手動新增一株植物（無需先做分析）"):
        with st.form("manual_add_plant"):
            new_plant_name = st.text_input("植物名稱", placeholder="例如：書桌上的多肉植物")
            if st.form_submit_button("建立植物"):
                if new_plant_name.strip():
                    pid = uuid.uuid4().hex[:8]
                    diary_data[pid] = {
                        "name": new_plant_name.strip(),
                        "created_at": date.today().isoformat(),
                        "initial_diagnosis": "手動建立，尚無初始 AI 分析。",
                        "entries": [],
                    }
                    save_diary(diary_file, diary_data)
                    st.success(f"已新增「{new_plant_name}」！")
                    st.rerun()

    if not diary_data:
        st.info("目前空間還沒有任何植物紀錄，請先到「植物全面分析」儲存結果，或由上方手動新增。")
    else:
        plant_ids = list(diary_data.keys())
        sel_col, del_col = st.columns([4, 1])
        with sel_col:
            selected_pid = st.selectbox(
                "請選擇要追蹤的植物",
                options=plant_ids,
                format_func=lambda pid: (
                    f"{diary_data[pid].get('name', '未命名植物')}"
                    f"（建立於 {diary_data[pid].get('created_at', '未知')}｜#{pid[:4]}）"
                ),
            )
        plant = diary_data[selected_pid]
        if not isinstance(plant.get("entries"), list):
            plant["entries"] = []

        with del_col:
            st.write("")
            confirm_del = st.checkbox("確認刪除", key=f"confirm_del_{selected_pid}")
            if st.button(
                "🗑️ 刪除此植物",
                disabled=not confirm_del,
                help="請先勾選上方「確認刪除」再點擊",
            ):
                for e in plant["entries"]:
                    remove_entry_images(e)
                del diary_data[selected_pid]
                save_diary(diary_file, diary_data)
                st.rerun()

        with st.expander("📋 查看此植物的初始 AI 完整分析報告"):
            st.markdown(plant.get("initial_diagnosis", "無資料"))

        # --- 新增今日日記表單 ---
        st.subheader(f"✏️ 新增「{plant.get('name', '未命名植物')}」的今日觀察")
        daily_img_mode = st.radio(
            "今日照片來源",
            ["上傳照片（可選 1～3 張）", "開啟相機拍照"],
            horizontal=True,
            key="daily_img_mode",
        )
        with st.form("add_daily_entry", clear_on_submit=True):
            col1, col2 = st.columns(2)
            with col1:
                entry_date = st.date_input("觀察日期", value=date.today())
                status = st.radio("病況自評", ["健康", "好轉", "持平", "惡化"], index=1, horizontal=True)
            with col2:
                actions = st.multiselect(
                    "今日已執行的處理動作",
                    ["澆水", "修剪病葉", "噴灑防治藥劑／有機液", "隔離病株", "改善通風或日照", "施肥"],
                )

            daily_imgs_raw = []
            if daily_img_mode == "上傳照片（可選 1～3 張）":
                daily_files = st.file_uploader(
                    "上傳今日照片（選填，最多 3 張）",
                    type=["jpg", "jpeg", "png"],
                    accept_multiple_files=True,
                )
                if daily_files:
                    daily_imgs_raw = [f.getvalue() for f in daily_files[:3]]
            else:
                cam_img = st.camera_input("拍攝今日植物照片（選填）")
                if cam_img is not None:
                    daily_imgs_raw = [cam_img.getvalue()]

            note = st.text_area(
                "觀察筆記",
                placeholder="例如：昨天剪掉發黃的葉子後，今天沒有看到新的斑點擴散。",
            )

            if st.form_submit_button("📌 儲存今日日記", type="primary"):
                saved_daily_paths = [save_image_bytes(b) for b in daily_imgs_raw]
                plant["entries"].append(
                    {
                        "date": entry_date.isoformat(),
                        "status": status,
                        "actions": actions,
                        "note": note,
                        "image_path": saved_daily_paths[0] if saved_daily_paths else None,
                        "image_paths": saved_daily_paths,
                    }
                )
                plant["entries"].sort(key=lambda e: e.get("date", ""))
                save_diary(diary_file, diary_data)
                st.success("今日觀察已儲存！")
                st.rerun()

        st.divider()

        # 統一依日期排序（保留原索引，確保時間軸順序與刪除對應完全一致）
        indexed_entries = sorted(
            enumerate(plant["entries"]),
            key=lambda item: item[1].get("date", ""),
        )
        sorted_entries = [e for _, e in indexed_entries]

        # --- 病況變化折線圖 ＋ 前後照片並排對比 ---
        st.subheader("📊 病況變化趨勢與前後照片對比")

        if not sorted_entries:
            st.info("新增觀察紀錄後，這裡會自動繪製病況趨勢折線圖與前後對比照片。")
        else:
            chart_rows = []
            for idx, entry in enumerate(sorted_entries, 1):
                st_text = entry.get("status", "持平")
                score = STATUS_SCORE_MAP.get(st_text, 2)
                chart_rows.append(
                    {
                        "紀錄時間點": f"{idx:02d}｜{entry.get('date', '未知')}",
                        "健康指數": score,
                        "病況": st_text,
                    }
                )

            first_score = chart_rows[0]["健康指數"]
            latest_score = chart_rows[-1]["健康指數"]
            score_diff = latest_score - first_score

            k1, k2, k3 = st.columns(3)
            with k1:
                st.metric("累計觀察紀錄", f"{len(sorted_entries)} 筆")
            with k2:
                st.metric("最新病況自評", chart_rows[-1]["病況"])
            with k3:
                delta_text = (
                    f"+{score_diff}（趨勢好轉）"
                    if score_diff > 0
                    else (f"{score_diff}（需留意惡化）" if score_diff < 0 else "0（維持平穩）")
                )
                st.metric("目前健康指數（滿分 4）", f"{latest_score} / 4", delta=delta_text)

            df_trend = pd.DataFrame(chart_rows).set_index("紀錄時間點")
            st.line_chart(df_trend[["健康指數"]], height=240)
            st.caption("指數對照：1＝惡化 ｜ 2＝初次診斷／持平 ｜ 3＝好轉 ｜ 4＝健康")

            if len(sorted_entries) == 1:
                st.info("目前僅有 1 筆紀錄，再新增 1 筆觀察後即可看見完整變化曲線。")

            st.markdown("#### 🖼️ 前後照片並排對比")
            photo_records = [
                (idx, e, get_entry_images(e))
                for idx, e in enumerate(sorted_entries, 1)
                if get_entry_images(e)
            ]

            if len(photo_records) >= 2:
                compare_labels = [
                    f"第 {idx} 筆｜{e.get('date', '未知')}（{e.get('status', '持平')}）"
                    for idx, e, _ in photo_records
                ]
                pick_c1, pick_c2 = st.columns(2)
                with pick_c1:
                    before_pos = st.selectbox(
                        "選擇「對比前」紀錄（預設為初期首張）",
                        options=range(len(compare_labels)),
                        index=0,
                        format_func=lambda i: compare_labels[i],
                        key=f"cmp_before_{selected_pid}",
                    )
                with pick_c2:
                    after_pos = st.selectbox(
                        "選擇「對比後」紀錄（預設為最新紀錄）",
                        options=range(len(compare_labels)),
                        index=len(compare_labels) - 1,
                        format_func=lambda i: compare_labels[i],
                        key=f"cmp_after_{selected_pid}",
                    )

                _, before_entry, before_imgs = photo_records[before_pos]
                _, after_entry, after_imgs = photo_records[after_pos]

                img_c1, img_c2 = st.columns(2)
                with img_c1:
                    with st.container(border=True):
                        st.markdown(
                            f"**⏪ 對比前：{before_entry.get('date', '未知')}** ｜ 狀態：**{before_entry.get('status', '持平')}**"
                        )
                        st.image(before_imgs[0], use_container_width=True)
                        st.caption(f"筆記：{before_entry.get('note') or '無'}")
                with img_c2:
                    with st.container(border=True):
                        st.markdown(
                            f"**⏩ 對比後：{after_entry.get('date', '未知')}** ｜ 狀態：**{after_entry.get('status', '持平')}**"
                        )
                        st.image(after_imgs[0], use_container_width=True)
                        st.caption(f"筆記：{after_entry.get('note') or '無'}")
            elif len(photo_records) == 1:
                _, only_entry, only_imgs = photo_records[0]
                one_c1, one_c2 = st.columns(2)
                with one_c1:
                    with st.container(border=True):
                        st.markdown(
                            f"**📌 初始紀錄：{only_entry.get('date', '未知')}** ｜ 狀態：**{only_entry.get('status', '持平')}**"
                        )
                        st.image(only_imgs[0], use_container_width=True)
                with one_c2:
                    st.info("目前僅有 1 筆附照片的紀錄，再新增 1 筆含照片的每日觀察，就能在這裡進行左右並排對比！")
            else:
                st.caption("目前尚無附照片的觀察紀錄，上傳照片後將自動顯示前後對比。")

        st.divider()

        # --- AI 跨日復原追蹤分析 ---
        st.subheader("🤖 AI 跨日復原進度分析")
        st.caption("系統會自動整理這株植物的初始報告與最近 5 筆日記（含照片），由 Gemini 判斷照護是否見效。")
        if st.button("📈 開始分析復原趨勢"):
            if not api_key.strip():
                st.warning("請先在左側邊欄輸入 Google AI Studio API Key。")
            elif not plant["entries"]:
                st.warning("至少需要 1 筆觀察日記才能進行分析。")
            else:
                with st.spinner(f"正在呼叫 Gemini（{model_name}）比對歷次照片與紀錄..."):
                    try:
                        trend_report, used_model = analyze_recovery_trend(
                            api_key, model_name, plant
                        )
                        st.caption(f"本次分析使用：`{used_model}`")
                        st.markdown(trend_report)
                    except Exception as e:
                        st.error(f"分析失敗：{e}")

        st.divider()

        # --- 歷史觀察時間軸 ---
        st.subheader("📅 歷史觀察時間軸")
        if not indexed_entries:
            st.write("尚無每日觀察紀錄。")
        else:
            for real_idx, entry in reversed(indexed_entries):
                entry_imgs = get_entry_images(entry)
                with st.container(border=True):
                    c1, c2 = st.columns([1, 2])
                    with c1:
                        if entry_imgs:
                            st.image(entry_imgs[0], use_container_width=True)
                            if len(entry_imgs) > 1:
                                extra_cols = st.columns(len(entry_imgs) - 1)
                                for e_col, extra_p in zip(extra_cols, entry_imgs[1:]):
                                    with e_col:
                                        st.image(extra_p, use_container_width=True)
                        else:
                            st.caption("（此筆紀錄未附照片）")
                    with c2:
                        top_left, top_right = st.columns([4, 1])
                        with top_left:
                            st.markdown(
                                f"**日期：{entry.get('date', '未知')}** ｜ 狀態：**{entry.get('status', '持平')}**"
                            )
                        with top_right:
                            if st.button(
                                "刪除",
                                key=f"del_entry_{selected_pid}_{real_idx}",
                                help="刪除這筆觀察日記",
                            ):
                                removed = plant["entries"].pop(real_idx)
                                remove_entry_images(removed)
                                save_diary(diary_file, diary_data)
                                st.rerun()
                        actions_text = "、".join(entry.get("actions") or []) or "無"
                        st.markdown(f"**當日處置：** {actions_text}")
                        st.markdown(f"**觀察筆記：** {entry.get('note') or '無'}")