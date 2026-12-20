# Model registry

| file | training data | model type | key hyperparameters | test ROC AUC | test F1 (thr 0.5) | date |
|---|---|---|---|---|---|---|
| model_v1.pkl | data/processed/orders_model.csv (80% train) | LogReg (untuned baseline, best CV ROC AUC) | defaults as in train.py | 0.7934 | 0.3429 | 2026-12-20 |
| model_v2.pkl | data/processed/orders_model.csv (80% train) | XGB (RandomizedSearchCV) (champion by CV average_precision) | {'subsample': 0.7, 'n_estimators': 100, 'max_depth': 2, 'learning_rate': 0.05, 'colsample_bytree': 0.85} | 0.7919 | 0.3462 | 2026-12-20 |
