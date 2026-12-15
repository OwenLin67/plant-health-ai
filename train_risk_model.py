import os
import random

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

DATASET_FILE = os.path.join(DATA_DIR, "env_risk_dataset.csv")
MODEL_FILE = os.path.join(DATA_DIR, "env_risk_model.joblib")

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

CAT_FEATURES = ["environment", "sunlight", "watering"]
BIN_FEATURES = [
    "rain_humid",
    "fertilized",
    "repotted",
    "moved",
    "poor_ventilation",
    "saw_pests",
]


def generate_env_risk_dataset(n_samples: int = 300, seed: int = 42) -> pd.DataFrame:
    """建立植物環境染病風險資料集（模擬 300 筆不同種植環境與風險評分）"""
    rng = random.Random(seed)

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
    for _ in range(n_samples):
        env = rng.choice(ENV_OPTIONS)
        sun = rng.choice(SUNLIGHT_OPTIONS)
        water = rng.choice(WATERING_OPTIONS)

        rain_humid = 1 if rng.random() < 0.35 else 0
        fertilized = 1 if rng.random() < 0.25 else 0
        repotted = 1 if rng.random() < 0.20 else 0
        moved = 1 if rng.random() < 0.25 else 0
        poor_ventilation = 1 if rng.random() < 0.35 else 0
        saw_pests = 1 if rng.random() < 0.25 else 0

        # 依園藝病理經驗規則加上隨機雜訊，產生 5～98 分的連續風險分數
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
        risk_score = round(max(5.0, min(98.0, score)), 1)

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
                "risk_score": risk_score,
            }
        )

    return pd.DataFrame(rows)


def train_and_save_model() -> dict:
    """切分 70% 訓練集／30% 測試集、訓練線性回歸模型、評估 MSE 並存成 .joblib"""
    df = generate_env_risk_dataset(n_samples=300, seed=42)
    df.to_csv(DATASET_FILE, index=False, encoding="utf-8-sig")

    X = df[CAT_FEATURES + BIN_FEATURES]
    y = df["risk_score"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
            ("bin", "passthrough", BIN_FEATURES),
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
    mse = float(mean_squared_error(y_test, y_pred))
    r2 = float(r2_score(y_test, y_pred))

    artifact = {
        "model": pipeline,
        "env_options": ENV_OPTIONS,
        "mse": round(mse, 2),
        "r2": round(r2, 4),
        "sample_count": len(df),
        "train_size": len(X_train),
        "test_size": len(X_test),
    }
    joblib.dump(artifact, MODEL_FILE)
    return artifact


if __name__ == "__main__":
    result = train_and_save_model()
    print(f"資料集已儲存至：{DATASET_FILE}（共 {result['sample_count']} 筆）")
    print(f"切分比例：訓練集 {result['train_size']} 筆（70%）／測試集 {result['test_size']} 筆（30%）")
    print(f"測試集評估：MSE = {result['mse']} ｜ R² = {result['r2']}")
    print(f"模型檔已儲存至：{MODEL_FILE}")