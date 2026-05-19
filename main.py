import numpy as np
import pandas as pd
import sqlite3
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam


class DataLoader:
    """Класс для генерации синтетических данных и работы с СУБД SQLite"""

    @staticmethod
    def generate_and_save_data(db_path="currency.db"):
        # Создание демонстрационного ряда котировок (тренд + синусоида + шум)
        np.random.seed(42)
        dates = pd.date_range(start="2024-01-01", periods=500, freq="D")
        time_idx = np.arange(500)
        prices = (
            90.0
            + 0.02 * time_idx
            + 3.0 * np.sin(time_idx / 10.0)
            + np.random.normal(0, 0.5, 500)
        )

        df = pd.DataFrame(
            {
                "quote_date": dates.strftime("%Y-%m-%d"),
                "close_price": prices,
                "volume": np.random.randint(1000, 5000, 500),
            }
        )

        # Запись в локальную базу данных
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("DROP TABLE IF EXISTS historical_quotes")
        cursor.execute("""
            CREATE TABLE historical_quotes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                pair_id INTEGER,
                quote_date TEXT,
                close_price REAL,
                volume REAL
            )
        """)
        for _, row in df.iterrows():
            cursor.execute(
                """
                INSERT INTO historical_quotes (pair_id, quote_date, close_price, volume)
                VALUES (1, ?, ?, ?)
            """,
                (row["quote_date"], row["close_price"], row["volume"]),
            )
        conn.commit()
        conn.close()

    @staticmethod
    def load_from_db(db_path="currency.db"):
        conn = sqlite3.connect(db_path)
        df = pd.read_sql_query(
            "SELECT quote_date, close_price FROM historical_quotes ORDER BY quote_date",
            conn,
        )
        conn.close()
        return df


class DataPreprocessor:
    """Класс предобработки, нормализации и формирования временных окон"""

    def __init__(self, window_size=10):
        self.window_size = window_size
        self.scaler = MinMaxScaler(feature_range=(0, 1))

    def process(self, df):
        prices = df["close_price"].values.reshape(-1, 1)
        scaled_prices = self.scaler.fit_transform(prices)

        X, y = [], []
        for i in range(len(scaled_prices) - self.window_size):
            X.append(scaled_prices[i : (i + self.window_size), 0])
            y.append(scaled_prices[i + self.window_size, 0])

        return np.array(X), np.array(y), self.scaler


class LSTMForecaster:
    """Класс построения, обучения и прогнозирования нейросети LSTM"""

    def __init__(self, input_shape, epochs=15, batch_size=16):
        self.epochs = epochs
        self.batch_size = batch_size
        self.model = Sequential(
            [
                LSTM(units=50, return_sequences=True, input_shape=input_shape),
                Dropout(0.2),
                LSTM(units=50, return_sequences=False),
                Dropout(0.2),
                Dense(units=1),
            ]
        )
        self.model.compile(
            optimizer=Adam(learning_rate=0.001), loss="mean_squared_error"
        )

    def train(self, X_train, y_train):
        self.model.fit(
            X_train, y_train, epochs=self.epochs, batch_size=self.batch_size, verbose=0
        )

    def predict(self, X_test):
        return self.model.predict(X_test, verbose=0)


# Главный управляющий сценарий системы
if __name__ == "__main__":
    # 1. Загрузка и инициализация данных
    DataLoader.generate_and_save_data()
    raw_data = DataLoader.load_from_db()

    # 2. Предобработка временного ряда (размер окна лага k = 10)
    preprocessor = DataPreprocessor(window_size=10)
    X, y, scaler = preprocessor.process(raw_data)

    # Разделение на обучающую (80%) и тестовую (20%) выборки
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # 3. Реализация Базовой модели (Линейная регрессия МНК)
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    lr_pred_scaled = lr_model.predict(X_test)

    # 4. Реализация Предлагаемой модели (Рекуррентная нейросеть LSTM)
    # Изменение размерности под требования тензоров Keras: [samples, timesteps, features]
    X_train_lstm = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))
    X_test_lstm = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))

    lstm_forecaster = LSTMForecaster(input_shape=(X_train_lstm.shape[1], 1))
    lstm_forecaster.train(X_train_lstm, y_train)
    lstm_pred_scaled = lstm_forecaster.predict(X_test_lstm)

    # 5. Денормализация результатов к исходному масштабу валюты (рубли)
    y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1))
    lr_predictions = scaler.inverse_transform(lr_pred_scaled.reshape(-1, 1))
    lstm_predictions = scaler.inverse_transform(lstm_pred_scaled)

    # 6. Расчет статистических метрик оценки качества
    mae_lr = mean_absolute_error(y_test_actual, lr_predictions)
    mape_lr = np.mean(np.abs((y_test_actual - lr_predictions) / y_test_actual)) * 100

    mae_lstm = mean_absolute_error(y_test_actual, lstm_predictions)
    mape_lstm = (
        np.mean(np.abs((y_test_actual - lstm_predictions) / y_test_actual)) * 100
    )

    # 7. Вывод консольного отчета по результатам тестирования
    print("\n" + "=" * 50)
    print("РЕЗУЛЬТАТЫ СРАВНИТЕЛЬНОГО АНАЛИЗА МОДЕЛЕЙ")
    print("=" * 50)
    print(f"Базовая модель (Линейная регрессия МНК):")
    print(f"  - Средняя абсолютная ошибка (MAE):  {mae_lr:.4f} руб.")
    print(f"  - Ошибка в процентах (MAPE):        {mape_lr:.2f}%")
    print(f"Предлагаемая нейросетевая модель (LSTM):")
    print(f"  - Средняя абсолютная ошибка (MAE):  {mae_lstm:.4f} руб.")
    print(f"  - Ошибка в процентах (MAPE):        {mape_lstm:.2f}%")
    print("=" * 50)
