import xgboost as xgb


def train_xgb_model(train_X, train_y, val_X=None, val_y=None):
    model = xgb.XGBRegressor(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        objective="reg:squarederror",
        n_jobs=4,
    )
    # Simple fit without early stopping for compatibility with all XGBoost versions
    model.fit(train_X, train_y, verbose=False)
    return model


def forecast_xgb(model, X):
    return model.predict(X)
