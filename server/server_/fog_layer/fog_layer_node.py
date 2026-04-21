import numpy as np
import torch
import os
import sys
import pandas as pd # <--- NEW
from stable_baselines3 import DQN
from sklearn.isotonic import IsotonicRegression

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)
CLOUD_LAYER_DIR = os.path.abspath(os.path.join(ROOT_DIR, "cloud_layer"))
if CLOUD_LAYER_DIR not in sys.path:
    sys.path.append(CLOUD_LAYER_DIR)

from shared.data_loader import FEATURE_COLS, load_sdp_dataset, get_balanced_sample # <--- NEW
from ids_environment import IDSEnvironment # <--- NEW
from mobile_attack_adapter import convert_mobile_attack_to_legacy_flow

MODEL_PATH = os.path.join(BASE_DIR, "../models/fog_layer_dqn")
SCALER_PATH = os.path.join(BASE_DIR, "../models/fog_scaler.npz")
CALIBRATION_PATH = os.path.join(BASE_DIR, "../models/fog_confidence_calibration.npz")

CONFIDENCE_THRESHOLD = 0.70
CALIBRATION_MAX_SAMPLES = 12000
OOD_ALPHA = 1.10
OOD_BASELINE_PERCENTILE = 95

class FogLayerNode:
    def __init__(self):
        print("[Fog Layer] Booting inference engine...")
        self.model = None
        self.mean = None
        self.std = None
        self.confidence_x = None
        self.confidence_y = None
        self.ood_threshold = 3.0
        self.ood_alpha = OOD_ALPHA
        self.confidence_threshold = CONFIDENCE_THRESHOLD

        try:
            self.model = DQN.load(MODEL_PATH)
            scaler = np.load(SCALER_PATH)
            self.mean = np.asarray(scaler["mean"], dtype=np.float32)
            std = np.asarray(scaler["std"], dtype=np.float32)
            self.std = np.where(std == 0, 1.0, std)

            if not self.load_calibration():
                self.fit_and_save_calibration()
            print("[Fog Layer] Ready.")
        except Exception as e:
            print(f"[Fog Layer Error] Failed to load model or scaler: {e}")
            self.set_default_calibration()

    def set_default_calibration(self):
        self.confidence_x = None
        self.confidence_y = None
        self.ood_threshold = 3.0
        self.ood_alpha = OOD_ALPHA
        self.confidence_threshold = CONFIDENCE_THRESHOLD

    def flow_to_scaled_features(self, flow: dict) -> np.ndarray:
        raw_features = []
        for col in FEATURE_COLS:
            val = flow.get(col, 0)
            try:
                val = float(val)
            except Exception:
                val = 0.0
            raw_features.append(val)

        raw_features = np.asarray(raw_features, dtype=np.float32)
        return (raw_features - self.mean) / self.std

    def predict_q_values_batch(self, scaled_batch: np.ndarray) -> np.ndarray:
        threat_proxy = np.zeros((scaled_batch.shape[0], 1), dtype=np.float32)
        obs = np.hstack([scaled_batch.astype(np.float32), threat_proxy])
        with torch.no_grad():
            obs_tensor = torch.tensor(obs, dtype=torch.float32)
            q_values = self.model.q_net(obs_tensor).detach().cpu().numpy()
        return q_values

    def q_margin(self, q_row: np.ndarray) -> float:
        if q_row.size < 2:
            return 0.0
        ordered = np.sort(q_row)
        return float(ordered[-1] - ordered[-2])

    def confidence_from_margin(self, margin: float) -> float:
        if (
            self.confidence_x is not None
            and self.confidence_y is not None
            and len(self.confidence_x) >= 2
            and len(self.confidence_y) >= 2
        ):
            conf = float(np.interp(margin, self.confidence_x, self.confidence_y))
            return float(np.clip(conf, 0.0, 1.0))

        # Fallback when calibration is unavailable.
        return float(1.0 / (1.0 + np.exp(-margin)))

    def ood_score(self, scaled_features: np.ndarray) -> float:
        return float(np.sqrt(np.mean(np.square(scaled_features))))

    def apply_ood_penalty(self, confidence: float, ood_score: float) -> float:
        excess = max(0.0, ood_score - self.ood_threshold)
        penalty = float(np.exp(-self.ood_alpha * excess))
        return float(np.clip(confidence * penalty, 0.0, 1.0))

    def load_calibration(self) -> bool:
        if not os.path.exists(CALIBRATION_PATH):
            return False

        try:
            with np.load(CALIBRATION_PATH) as cal:
                if "x_thresholds" not in cal.files or "y_thresholds" not in cal.files:
                    return False

                self.confidence_x = np.asarray(cal["x_thresholds"], dtype=np.float64)
                self.confidence_y = np.asarray(cal["y_thresholds"], dtype=np.float64)

                if "ood_threshold" in cal.files:
                    self.ood_threshold = float(np.asarray(cal["ood_threshold"]).reshape(-1)[0])
                if "ood_alpha" in cal.files:
                    self.ood_alpha = float(np.asarray(cal["ood_alpha"]).reshape(-1)[0])
                if "confidence_threshold" in cal.files:
                    self.confidence_threshold = float(np.asarray(cal["confidence_threshold"]).reshape(-1)[0])

            print(
                f"[Fog Layer] Loaded confidence calibration "
                f"(threshold={self.confidence_threshold:.2f}, ood_threshold={self.ood_threshold:.2f})."
            )
            return True
        except Exception as e:
            print(f"[Fog Layer Warning] Failed to load confidence calibration: {e}")
            return False

    def fit_and_save_calibration(self):
        try:
            df = load_sdp_dataset("validation", remove_zero_days=True)
            if df.empty or "label_bin" not in df.columns:
                print("[Fog Layer Warning] Validation data unavailable for confidence calibration.")
                self.set_default_calibration()
                return

            if len(df) > CALIBRATION_MAX_SAMPLES:
                df = df.sample(n=CALIBRATION_MAX_SAMPLES, random_state=42).reset_index(drop=True)

            features = df[FEATURE_COLS].to_numpy(dtype=np.float32)
            scaled = (features - self.mean) / self.std
            q_values = self.predict_q_values_batch(scaled)

            if q_values.ndim != 2 or q_values.shape[1] < 2:
                print("[Fog Layer Warning] Invalid q-value shape during calibration.")
                self.set_default_calibration()
                return

            truth = df["label_bin"].to_numpy(dtype=np.int32)
            pred = np.argmax(q_values, axis=1).astype(np.int32)
            correct = (pred == truth).astype(np.float32)
            margins = np.abs(q_values[:, 1] - q_values[:, 0]).astype(np.float64)

            iso = IsotonicRegression(increasing=True, out_of_bounds="clip", y_min=0.0, y_max=1.0)
            iso.fit(margins, correct)

            self.confidence_x = np.asarray(iso.X_thresholds_, dtype=np.float64)
            self.confidence_y = np.asarray(iso.y_thresholds_, dtype=np.float64)

            if len(self.confidence_x) < 2 or len(self.confidence_y) < 2:
                print("[Fog Layer Warning] Calibration map is too small; using fallback confidence.")
                self.set_default_calibration()
                return

            ood_scores = np.sqrt(np.mean(np.square(scaled), axis=1))
            self.ood_threshold = float(np.percentile(ood_scores, OOD_BASELINE_PERCENTILE))
            self.ood_alpha = OOD_ALPHA
            self.confidence_threshold = CONFIDENCE_THRESHOLD

            np.savez(
                CALIBRATION_PATH,
                x_thresholds=self.confidence_x,
                y_thresholds=self.confidence_y,
                ood_threshold=np.array([self.ood_threshold], dtype=np.float64),
                ood_alpha=np.array([self.ood_alpha], dtype=np.float64),
                confidence_threshold=np.array([self.confidence_threshold], dtype=np.float64),
                sample_count=np.array([len(df)], dtype=np.int32),
            )

            print(
                f"[Fog Layer] Confidence calibration built from {len(df)} samples "
                f"(threshold={self.confidence_threshold:.2f}, ood_threshold={self.ood_threshold:.2f})."
            )
        except Exception as e:
            print(f"[Fog Layer Warning] Failed to calibrate confidence: {e}")
            self.set_default_calibration()

    def predict_packet(self, flow: dict):
        if self.model is None or self.mean is None:
            return 2, "Fog-Model-Offline", 1

        scaled_features = self.flow_to_scaled_features(flow)
        q_values = self.predict_q_values_batch(scaled_features.reshape(1, -1))[0]
        best_guess = int(np.argmax(q_values))

        margin = self.q_margin(q_values)
        base_confidence = self.confidence_from_margin(margin)
        ood_score = self.ood_score(scaled_features)
        adjusted_confidence = self.apply_ood_penalty(base_confidence, ood_score)

        if adjusted_confidence < self.confidence_threshold:
            return 2, f"Cloud-Escalation (Conf: {adjusted_confidence:.2f})", best_guess

        return best_guess, f"Fog-Confident (Conf: {adjusted_confidence:.2f})", best_guess

    def predict_mobile_attack(self, attack_record: dict):
        flow = convert_mobile_attack_to_legacy_flow(attack_record)
        action, source, fog_guess = self.predict_packet(flow)
        return action, source, fog_guess, flow

    def distill_flow(self, flow: dict) -> dict:
        """Sends the ENTIRE packet signature to the Cloud for deep RAG comparison"""
        distilled = flow.copy()
        # Guarantee Protocol is mapped correctly for the cloud
        distilled["Protocol"] = flow.get("Protocol", flow.get("Protocol Type", "Unknown"))
        return distilled

    # ---> NEW: Offline Retraining Method <---
    def retrain_on_new_experience(self):
        """
        Loads the LLM experience buffer, mixes it with baseline data to prevent 
        catastrophic forgetting, and updates the DQN weights.
        """
        buffer_path = os.path.join(BASE_DIR, "../logs/llm_experience_buffer.csv")
        if not os.path.exists(buffer_path):
            return False
            
        new_exp_df = pd.read_csv(buffer_path)
        
        # BATCH TRIGGER: Only train if we have at least 100 new zero-day packets
        if len(new_exp_df) < 100: 
            return False
            
        print(f"\n[Fog Layer] Triggering Offline Retraining with {len(new_exp_df)} new LLM-labeled packets...")
        
        # 1. Load Baseline to prevent Catastrophic Forgetting
        baseline_df = load_sdp_dataset("train", remove_zero_days=True)
        baseline_sample = get_balanced_sample(baseline_df, n_per_class=100)
        
        # 2. Combine Data
        mixed_df = pd.concat([baseline_sample, new_exp_df], ignore_index=True)
        
        # 3. Apply the exact same scaler used in production
        for col in FEATURE_COLS:
            if col not in mixed_df.columns:
                mixed_df[col] = 0.0
        mixed_df[FEATURE_COLS] = (mixed_df[FEATURE_COLS] - self.mean) / self.std
        
        # 4. Create a temporary learning environment
        env = IDSEnvironment(mixed_df, FEATURE_COLS)
        self.model.set_env(env)
        
        # 5. Train the model (reset_num_timesteps=False protects the exploration schedule)
        self.model.learn(total_timesteps=1500, reset_num_timesteps=False) 
        
        # 6. Save and Clean up
        self.model.save(MODEL_PATH)
        os.remove(buffer_path) 
        
        print("[Fog Layer] Retraining Complete. DQN weights updated successfully.\n")
        return True
