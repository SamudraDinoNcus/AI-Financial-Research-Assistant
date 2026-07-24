from typing import Dict, Any, Tuple, Optional, List
import logging

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import xgboost as xgb

from src.config import (
    FORECAST_PERIODS,
    LOOKBACK_YEARS,
    TEST_SPLIT_RATIO,
    TRAIN_TEST_SHUFFLE,
    XGBOOST_PARAMS,
)

logger = logging.getLogger(__name__)


class FinancialForecastEngine:
    def __init__(self):
        self.model: Optional[xgb.XGBClassifier] = None
        self.feature_importance: Dict[str, float] = {}
        self.data: Optional[pd.DataFrame] = None
        self._feature_cols: List[str] = []

    def _fetch_data(self, ticker: str) -> pd.DataFrame:
        logger.info("Fetching %d years of data for %s...", LOOKBACK_YEARS, ticker)
        stock = yf.Ticker(ticker)
        df = stock.history(period=f"{LOOKBACK_YEARS}y")
        if df.empty:
            raise ValueError(f"No historical data found for ticker: {ticker}")
        df.columns = [c.lower() for c in df.columns]
        logger.info("Fetched %d rows of data", len(df))
        return df

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        data = df.copy()

        data["sma_10"] = data["close"].rolling(10).mean()
        data["sma_20"] = data["close"].rolling(20).mean()
        data["sma_50"] = data["close"].rolling(50).mean()
        data["ema_12"] = data["close"].ewm(span=12, adjust=False).mean()
        data["ema_26"] = data["close"].ewm(span=26, adjust=False).mean()

        delta = data["close"].diff()
        gain = delta.where(delta > 0, 0).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        data["rsi"] = 100 - (100 / (1 + rs))

        data["macd"] = data["ema_12"] - data["ema_26"]
        data["macd_signal"] = data["macd"].ewm(span=9, adjust=False).mean()
        data["macd_hist"] = data["macd"] - data["macd_signal"]

        data["daily_return"] = data["close"].pct_change()
        data["volatility_20"] = data["daily_return"].rolling(20).std()
        data["volatility_50"] = data["daily_return"].rolling(50).std()

        data["high_low_ratio"] = data["high"] / data["low"]
        data["close_open_ratio"] = data["close"] / data["open"]

        data["volume_sma_20"] = data["volume"].rolling(20).mean()
        data["volume_ratio"] = data["volume"] / data["volume_sma_20"]

        for lag in [1, 2, 3, 5, 10]:
            data[f"lag_close_{lag}"] = data["close"].shift(lag)
            data[f"lag_return_{lag}"] = data["daily_return"].shift(lag)

        data["target_future_return"] = (
            data["close"].shift(-FORECAST_PERIODS) / data["close"] - 1
        )

        data.replace([np.inf, -np.inf], np.nan, inplace=True)
        data.dropna(inplace=True)
        return data

    def _select_features(self, data: pd.DataFrame) -> List[str]:
        base_features = [
            "sma_10", "sma_20", "sma_50", "ema_12", "ema_26",
            "rsi", "macd", "macd_signal", "macd_hist",
            "volatility_20", "volatility_50",
            "high_low_ratio", "close_open_ratio", "volume_ratio",
        ]
        lag_features = [col for col in data.columns if col.startswith("lag_")]
        return base_features + lag_features

    def train(self, ticker: str) -> Dict[str, Any]:
        raw_data = self._fetch_data(ticker)
        data = self._engineer_features(raw_data)
        self.data = data

        self._feature_cols = self._select_features(data)
        feature_cols = self._feature_cols

        X = data[feature_cols]
        y = (data["target_future_return"] > 0).astype(int)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=TEST_SPLIT_RATIO,
            shuffle=TRAIN_TEST_SHUFFLE,
        )

        logger.info("Training XGBoost classifier...")
        self.model = xgb.XGBClassifier(
            **XGBOOST_PARAMS,
            eval_metric="logloss",
            use_label_encoder=False,
        )
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=False,
        )

        y_pred = self.model.predict(X_test)
        y_proba = self.model.predict_proba(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        importance_array = self.model.feature_importances_
        sorted_idx = np.argsort(importance_array)[::-1][:10]
        self.feature_importance = {
            feature_cols[i]: float(importance_array[i])
            for i in sorted_idx
        }

        latest_features = X.iloc[-1:].values
        latest_proba = self.model.predict_proba(latest_features)[0]
        latest_pred = int(self.model.predict(latest_features)[0])

        prob_up = float(latest_proba[1])
        confidence = max(latest_proba)

        if latest_pred == 1 and prob_up > 0.6:
            signal = "Bullish"
        elif latest_pred == 0 and prob_up < 0.4:
            signal = "Bearish"
        else:
            signal = "Neutral"

        latest_price = float(data["close"].iloc[-1])
        annual_vol = float(
            data["volatility_20"].iloc[-1] * np.sqrt(252) * 100
        )

        expected_return_14d = float(
            np.mean([
                np.mean(data["target_future_return"].tail(60)),
                data["target_future_return"].iloc[-1],
            ]) * 100
        )

        return {
            "ticker": ticker,
            "latest_price": latest_price,
            "signal": signal,
            "confidence": confidence,
            "probability_up": prob_up,
            "expected_return_14d_pct": round(expected_return_14d, 2),
            "annualized_volatility_pct": round(annual_vol, 2),
            "model_accuracy": round(accuracy, 4),
            "model_precision": round(precision, 4),
            "model_recall": round(recall, 4),
            "model_f1": round(f1, 4),
            "feature_importance": self.feature_importance,
            "training_samples": len(X_train),
            "test_samples": len(X_test),
        }

    def predict(self, ticker: str) -> Dict[str, Any]:
        return self.train(ticker)

    def get_feature_importance_dataframe(self) -> pd.DataFrame:
        if not self.feature_importance:
            return pd.DataFrame()
        df = pd.DataFrame(
            list(self.feature_importance.items()),
            columns=["feature", "importance"],
        )
        return df.sort_values("importance", ascending=True)
