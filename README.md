# SHAP-Based Explainability for Market Risk Management in Financial Services

Code for "Unraveling the Black Box: A Review of SHAP-Based Explainable AI for Market Risk Management in Financial Services" (R. Ghadiyaram and L. Vanam), IEEE-ICCA 2026.

## Run

```bash
pip install -r requirements.txt
python shap_market_risk.py
```

The script generates the synthetic dataset (2,000 rows, seed 42), trains an XGBoost regressor (300 trees, depth 4, learning rate 0.05), and writes both figures to `figures/`.

Expected output: test R^2 0.888, RMSE 4.30, base value 76.46, instance prediction 54.36.

## Colab

https://colab.research.google.com/drive/1zdokLqiAtH8YQ_oZrQhOQon-oh1LOWOy?usp=sharing
