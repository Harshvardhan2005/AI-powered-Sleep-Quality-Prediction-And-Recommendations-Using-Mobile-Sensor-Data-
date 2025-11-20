# from flask import Flask, request, jsonify
# from flask_cors import CORS
# import pandas as pd
# import numpy as np
# import joblib
# import lightgbm as lgb

# app = Flask(__name__)
# CORS(app)

# # ✅ Load model and label encoder
# model = joblib.load("lightgbm_sleep_stage_model.pkl")
# le = joblib.load("sleep_stage_label_encoder.pkl")

# SENSORS = ['BVP', 'ACC_X', 'ACC_Y', 'ACC_Z', 'TEMP', 'EDA', 'HR', 'IBI']
# EVENTS  = ['Obstructive_Apnea', 'Central_Apnea', 'Hypopnea', 'Multiple_Events']
# WIN = 60
# STEP = 60


# # ✅ Helper: make statistical windowed features
# def make_window_features(df):
#     X_rows, y_rows = [], []
#     n = len(df)
#     values = df[SENSORS + [c for c in EVENTS if c in df.columns]].to_numpy()

#     for start in range(0, n - WIN + 1, STEP):
#         end = start + WIN
#         seg = values[start:end, :]
#         feat = {}
#         for i, col in enumerate(SENSORS):
#             x = seg[:, i]
#             feat[f'{col}_mean'] = np.nanmean(x)
#             feat[f'{col}_std'] = np.nanstd(x)
#             feat[f'{col}_min'] = np.nanmin(x)
#             feat[f'{col}_max'] = np.nanmax(x)
#             feat[f'{col}_median'] = np.nanmedian(x)
#             feat[f'{col}_range'] = np.nanmax(x) - np.nanmin(x)
#         for j, col in enumerate(EVENTS):
#             if col in df.columns:
#                 feat[f'{col}_sum'] = np.nansum(seg[:, len(SENSORS)+j])
#         X_rows.append(feat)
#     return pd.DataFrame(X_rows)


# # ✅ Helper: summarize stages
# def summarize(stages):
#     s = pd.Series(stages)
#     counts = s.value_counts().to_dict()
#     majority = s.mode()[0]
#     return {"counts": counts, "majority": majority}


# # ✅ Helper: generate recommendations based on patterns
# def quality_and_recos(df_raw, feats, stages):
#     recs = []
#     quality = "Good"

#     # === Helper: store (priority, text)
#     suggestions = []

#     # 1️⃣ Movement (restlessness)
#     if 'ACC_X_std' in feats:
#         acc_std = feats['ACC_X_std'].mean()
#         if acc_std > 0.8:
#             suggestions.append((3, "Severe restlessness detected — try a weighted blanket or softer bedding."))
#             quality = "Poor"
#         elif acc_std > 0.5:
#             suggestions.append((2, "Detected high movement — try using a weighted blanket or optimize mattress comfort."))
#             quality = "Moderate"

#     # 2️⃣ Light exposure
#     if "LIGHT" in df_raw.columns:
#         avg_light = df_raw["LIGHT"].mean()
#         if avg_light > 150:
#             suggestions.append((2, "Room is too bright — try blackout curtains or an eye mask."))
#         elif avg_light > 100:
#             suggestions.append((1, "Mild light detected — dim lights before bedtime."))

#     # 3️⃣ Temperature
#     if "TEMP" in df_raw.columns:
#         avg_temp = df_raw["TEMP"].mean()
#         if avg_temp > 30:
#             suggestions.append((3, "Room temperature seems high — consider cooling the room."))
#             quality = "Moderate"
#         elif avg_temp < 18:
#             suggestions.append((2, "Room temperature seems low — consider a warmer blanket or clothing."))

#     # 4️⃣ Heart rate
#     if "HR" in df_raw.columns:
#         avg_hr = df_raw["HR"].mean()
#         hr_std = df_raw["HR"].std()
#         if avg_hr > 90:
#             suggestions.append((3, "Elevated heart rate — try relaxation or meditation before bed."))
#             quality = "Poor"
#         elif hr_std > 10:
#             suggestions.append((2, "Heart rate variation is high — avoid caffeine or stress before sleep."))

#     # 5️⃣ EDA (sweat/stress)
#     if "EDA" in df_raw.columns:
#         avg_eda = df_raw["EDA"].mean()
#         if avg_eda > 0.5:
#             suggestions.append((3, "High skin conductance — environment might be warm or stressful."))
#             quality = "Poor"

#     # 6️⃣ Apnea events
#     apnea_cols = [c for c in ['Obstructive_Apnea', 'Central_Apnea', 'Hypopnea', 'Multiple_Events'] if c in df_raw.columns]
#     if apnea_cols:
#         apnea_sum = df_raw[apnea_cols].sum().sum()
#         if apnea_sum > 5:
#             suggestions.append((3, "Frequent apnea events — consider consulting a sleep specialist."))
#             quality = "Poor"

#     # 7️⃣ REM & Deep sleep balance
#     from collections import Counter
#     if len(stages) > 0:
#         counts = Counter(stages)
#         total = sum(counts.values())
#         rem_ratio = counts.get("REM", 0) / total
#         deep_ratio = counts.get("N3", 0) / total
#         if rem_ratio < 0.1:
#             suggestions.append((2, "Low REM sleep detected — reduce screen time before bed."))
#         if deep_ratio < 0.1:
#             suggestions.append((2, "Low deep sleep detected — try maintaining consistent sleep schedule."))

#     # === Sort and keep only top 3 suggestions by priority
#     suggestions = sorted(suggestions, key=lambda x: x[0], reverse=True)
#     top_recs = [text for _, text in suggestions[:3]]

#     # === If none triggered
#     if not top_recs:
#         top_recs = ["Sleep quality seems good. Maintain consistent bedtime and calm environment."]

#     return quality, top_recs




# @app.route('/health')
# def health():
#     return jsonify({"status": "ok"})


# @app.route('/predict', methods=['POST'])
# def predict():
#     try:
#         file = request.files['file']
#         df = pd.read_csv(file)

#         # Select only numeric features (to match model input)
#         X = df.select_dtypes(include=[np.number])

#         # If fewer columns than expected, pad with zeros (safe fallback)
#         expected_features = model.booster_.num_feature()
#         if X.shape[1] < expected_features:
#             missing = expected_features - X.shape[1]
#             print(f"⚠️ Warning: Missing {missing} features — padding with zeros.")
#             for i in range(missing):
#                 X[f"extra_{i}"] = 0

#         # Make predictions
#         y_pred = model.predict(X)
#         preds = le.inverse_transform(y_pred)

#         # Compute predominant (most common) sleep stage
#         majority = pd.Series(preds).mode()[0] if len(preds) > 0 else "Unknown"

#         # Build simple stage timeline for charts
#         times = (
#             pd.to_datetime(df['TIMESTAMP'], errors='coerce').dt.strftime("%H:%M").fillna("00:00").tolist()
#             if 'TIMESTAMP' in df.columns
#             else [f"{i:02d}:00" for i in range(len(preds))]
#         )

#         stages_over_time = [{"time": times[i], "stage": str(preds[i])} for i in range(len(preds))]

#         # Generate simple recommendations
#         rec = []
#         if "HR" in df.columns and df["HR"].mean() > 90:
#             rec.append("Your heart rate is slightly high — try relaxation before bed.")
#         if "TEMP" in df.columns and df["TEMP"].mean() > 35:
#             rec.append("Room temperature seems high — try lowering it for better deep sleep.")
#         if "EDA" in df.columns and df["EDA"].mean() > 0.5:
#             rec.append("High EDA indicates stress — try meditation or light stretching.")
#         if not rec:
#             rec.append("Maintain a consistent sleep schedule for improved rest.")

#         # Determine sleep quality
#         if majority in ["N2", "N3", "REM"]:
#             sleep_quality = "Good"
#         elif majority == "N1":
#             sleep_quality = "Moderate"
#         else:
#             sleep_quality = "Poor"

#         # Return full structured response
#         return jsonify({
#             "predicted_stage": majority,
#             "sleep_quality": sleep_quality,
#             "recommendations": rec[:3],
#             "stages_over_time": stages_over_time[:50],
#         })

#     except Exception as e:
#         print(f"❌ Error during prediction: {e}")
#         return jsonify({"error": str(e)}), 500


# if __name__ == "__main__":
#     app.run(debug=True)


from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib
import lightgbm as lgb
from collections import Counter

# ==============================
# ✅ Initialize Flask App
# ==============================
app = Flask(__name__)
CORS(app)

# ==============================
# ✅ Load Model and Label Encoder
# ==============================
try:
    model = joblib.load("lightgbm_sleep_stage_model.pkl")
    le = joblib.load("sleep_stage_label_encoder.pkl")
    print("✅ Model and label encoder loaded successfully.")
except Exception as e:
    print(f"❌ Error loading model or encoder: {e}")

# ==============================
# ✅ Constants
# ==============================
SENSORS = ['BVP', 'ACC_X', 'ACC_Y', 'ACC_Z', 'TEMP', 'EDA', 'HR', 'IBI']
EVENTS = ['Obstructive_Apnea', 'Central_Apnea', 'Hypopnea', 'Multiple_Events']
WIN = 60
STEP = 60

# ==============================
# ✅ Create Windowed Features
# ==============================
def make_window_features(df):
    X_rows = []
    n = len(df)
    cols_available = [c for c in SENSORS if c in df.columns] + [c for c in EVENTS if c in df.columns]

    if not cols_available:
        raise ValueError("❌ No expected sensor columns found in uploaded CSV.")

    values = df[cols_available].to_numpy()

    for start in range(0, n - WIN + 1, STEP):
        end = start + WIN
        seg = values[start:end, :]
        feat = {}
        for i, col in enumerate([c for c in SENSORS if c in df.columns]):
            x = seg[:, i]
            feat[f'{col}_mean'] = np.nanmean(x)
            feat[f'{col}_std'] = np.nanstd(x)
            feat[f'{col}_min'] = np.nanmin(x)
            feat[f'{col}_max'] = np.nanmax(x)
            feat[f'{col}_median'] = np.nanmedian(x)
            feat[f'{col}_range'] = np.nanmax(x) - np.nanmin(x)
        for j, col in enumerate([c for c in EVENTS if c in df.columns]):
            feat[f'{col}_sum'] = np.nansum(seg[:, len(SENSORS)+j])
        X_rows.append(feat)

    print(f"✅ Generated {len(X_rows)} feature windows.")
    return pd.DataFrame(X_rows)

# ==============================
# ✅ Summarize Sleep Stages
# ==============================
def summarize(stages):
    s = pd.Series(stages)
    counts = s.value_counts().to_dict()
    majority = s.mode()[0]
    return {"counts": counts, "majority": majority}

# ==============================
# ✅ Recommendations Logic
# ==============================
def quality_and_recos(df_raw, feats, stages):
    suggestions = []
    quality = "Good"

    # 1️⃣ Movement (restlessness)
    if 'ACC_X_std' in feats.columns:
        acc_std = feats['ACC_X_std'].mean()
        if acc_std > 0.8:
            suggestions.append((3, "Severe restlessness detected — try a weighted blanket or softer bedding."))
            quality = "Poor"
        elif acc_std > 0.5:
            suggestions.append((2, "Detected high movement — consider optimizing mattress comfort."))
            quality = "Moderate"

    # 2️⃣ Light exposure
    if "LIGHT" in df_raw.columns:
        avg_light = df_raw["LIGHT"].mean()
        if avg_light > 150:
            suggestions.append((2, "Room is too bright — try blackout curtains or an eye mask."))
        elif avg_light > 100:
            suggestions.append((1, "Mild light detected — dim lights before bedtime."))

    # 3️⃣ Temperature
    if "TEMP" in df_raw.columns:
        avg_temp = df_raw["TEMP"].mean()
        if avg_temp > 30:
            suggestions.append((3, "Room temperature seems high — consider cooling the room."))
            quality = "Moderate"
        elif avg_temp < 18:
            suggestions.append((2, "Room temperature seems low — consider a warmer blanket or clothing."))

    # 4️⃣ Heart rate
    if "HR" in df_raw.columns:
        avg_hr = df_raw["HR"].mean()
        hr_std = df_raw["HR"].std()
        if avg_hr > 90:
            suggestions.append((3, "Elevated heart rate — try relaxation or meditation before bed."))
            quality = "Poor"
        elif hr_std > 10:
            suggestions.append((2, "Heart rate variation is high — avoid caffeine or stress before sleep."))

    # 5️⃣ EDA (stress)
    if "EDA" in df_raw.columns:
        avg_eda = df_raw["EDA"].mean()
        if avg_eda > 0.5:
            suggestions.append((3, "High skin conductance — environment might be warm or stressful."))
            quality = "Poor"

    # 6️⃣ Apnea events
    apnea_cols = [c for c in EVENTS if c in df_raw.columns]
    if apnea_cols:
        apnea_sum = df_raw[apnea_cols].sum().sum()
        if apnea_sum > 5:
            suggestions.append((3, "Frequent apnea events — consider consulting a sleep specialist."))
            quality = "Poor"

    # 7️⃣ REM & Deep sleep balance
    if len(stages) > 0:
        counts = Counter(stages)
        total = sum(counts.values())
        rem_ratio = counts.get("REM", 0) / total
        deep_ratio = counts.get("N3", 0) / total
        if rem_ratio < 0.1:
            suggestions.append((2, "Low REM sleep detected — reduce screen time before bed."))
        if deep_ratio < 0.1:
            suggestions.append((2, "Low deep sleep detected — maintain a consistent sleep schedule."))

    suggestions = sorted(suggestions, key=lambda x: x[0], reverse=True)
    top_recs = [text for _, text in suggestions[:3]]

    if not top_recs:
        top_recs = ["Sleep quality seems good. Maintain consistent bedtime and calm environment."]

    return quality, top_recs

# ==============================
# ✅ Health Check Route
# ==============================
@app.route('/health')
def health():
    return jsonify({"status": "ok"})

# ==============================
# ✅ Prediction Route
# ==============================
@app.route('/predict', methods=['POST'])
def predict():
    try:
        file = request.files['file']
        df = pd.read_csv(file)

        if df.empty:
            return jsonify({"error": "Uploaded file is empty."}), 400

        # ✅ Create window features
        feats = make_window_features(df)

        # ✅ Align feature count with trained model
        expected_features = model.booster_.num_feature()
        actual_features = feats.shape[1]

        if actual_features < expected_features:
            missing = expected_features - actual_features
            print(f"⚠️ Warning: Missing {missing} features — padding with zeros.")
            for i in range(missing):
                feats[f"extra_{i}"] = 0
        elif actual_features > expected_features:
            print(f"⚠️ Warning: Too many features ({actual_features}) — truncating to {expected_features}.")
            feats = feats.iloc[:, :expected_features]

        # ✅ Predict sleep stages
        y_pred = model.predict(feats)
        preds = le.inverse_transform(y_pred)

        # ✅ Summarize results
        summary = summarize(preds)
        majority = summary["majority"]

        # ✅ Recommendations
        sleep_quality, recs = quality_and_recos(df, feats, preds)

        # ✅ Stage timeline
        if 'TIMESTAMP' in df.columns:
            times = pd.to_datetime(df['TIMESTAMP'], errors='coerce').dt.strftime("%H:%M").fillna("00:00").tolist()
        else:
            times = [f"{i:02d}:00" for i in range(len(preds))]

        stages_over_time = [{"time": times[i], "stage": str(preds[i])} for i in range(len(preds))]

        # ✅ Send full response
        return jsonify({
            "predicted_stage": majority,
            "sleep_quality": sleep_quality,
            "recommendations": recs,
            "stage_summary": summary["counts"],
            "stages_over_time": stages_over_time[:50],
        })

    except Exception as e:
        print(f"❌ Error during prediction: {e}")
        return jsonify({"error": str(e)}), 500

# ==============================
# ✅ Run Flask Server
# ==============================
if __name__ == "__main__":
    app.run(debug=True)


