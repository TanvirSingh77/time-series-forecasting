import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import MinMaxScaler


def create_sequences(series, window_size=30):
    X, y = [], []
    for i in range(len(series) - window_size):
        X.append(series[i : i + window_size])
        y.append(series[i + window_size])
    return np.array(X), np.array(y)


def build_lstm_model(input_shape):
    model = Sequential()
    model.add(Input(shape=input_shape))
    model.add(LSTM(64, return_sequences=True))
    model.add(Dropout(0.2))
    model.add(LSTM(32))
    model.add(Dropout(0.2))
    model.add(Dense(1))
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model


def train_lstm(series, window_size=30, epochs=20, batch_size=16):
    values = series.values.reshape(-1, 1)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(values)

    X, y = create_sequences(scaled.flatten(), window_size)
    if len(X) < 1:
        raise ValueError("Not enough data to train LSTM model")

    X = X.reshape(X.shape[0], X.shape[1], 1)
    model = build_lstm_model((X.shape[1], X.shape[2]))
    callback = EarlyStopping(monitor="loss", patience=5, restore_best_weights=True)
    model.fit(X, y, epochs=epochs, batch_size=batch_size, callbacks=[callback], verbose=0)
    return model, scaler


def forecast_lstm(model, scaler, recent_series, horizon=56, window_size=30):
    history = recent_series.values.reshape(-1, 1)
    scaled = scaler.transform(history)
    sequence = scaled[-window_size:].flatten().tolist()
    predictions = []

    for _ in range(horizon):
        x_input = np.array(sequence[-window_size:]).reshape(1, window_size, 1)
        predicted = model.predict(x_input, verbose=0)[0, 0]
        predictions.append(predicted)
        sequence.append(predicted)

    predictions = scaler.inverse_transform(np.array(predictions).reshape(-1, 1)).flatten()
    return predictions
