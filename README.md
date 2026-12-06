# NYSE Stock Analytics Website

A dark Streamlit dashboard for the NYSE class project.

## Features
- Historical close and volume charts from `prices-split-adjusted.csv`
- Company/sector lookup from `securities.csv`
- Supplementary annual fundamentals view from `fundamentals.csv`
- Side-by-side close-price comparison with `prices.csv`
- LSTM model using 30 previous closes, chronological 80:20 split, 32 LSTM units, 20 epochs, batch size 32, Adam and MSE
- MAE, RMSE, actual-vs-predicted chart and next-step model estimate

## 1. Put the four CSV files in a `data` folder (optional local setup)

Expected layout:

```text
NYSE_Stock_Analytics_Website/
  app.py
  requirements.txt
  README.md
  data/
    prices-split-adjusted.csv
    prices.csv
    fundamentals.csv
    securities.csv
```

Alternatively, launch the app and upload the files from the sidebar.

## 2. Install and run locally

Use Python 3.11 for best compatibility with the TensorFlow dependency.

```bash
python -m venv .venv
```

Activate the environment:

Windows:
```bash
.venv\Scripts\activate
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install dependencies:
```bash
pip install -r requirements.txt
```

Start the website:
```bash
streamlit run app.py
```

The app opens in your browser. Upload the four CSV files in the left sidebar. `prices-split-adjusted.csv` is required; the other three populate supplementary panels.

## 3. Deploy to Streamlit Community Cloud

1. Create a GitHub repository.
2. Upload `app.py`, `requirements.txt` and `README.md`.
3. For a public demo, avoid committing large CSV files if repository size is a concern. The app supports CSV upload through the sidebar.
4. Open Streamlit Community Cloud and connect the GitHub repository.
5. Choose `app.py` as the main file and deploy.
6. Upload the four datasets in the deployed app's sidebar.

## Notes
- The LSTM is trained when the LSTM tab is opened or when the Train/refresh button is clicked. Training can take time on a free cloud instance.
- The next-step estimate is based on the last 30 observations in the uploaded historical dataset. It is not a live quote.
- The fundamentals data is supplementary and is not fed into the univariate LSTM.
- `prices.csv` is shown only in the comparison tab. The LSTM uses the split-adjusted price file, consistent with the project brief.
- This is an educational demonstration, not an investment tool.
