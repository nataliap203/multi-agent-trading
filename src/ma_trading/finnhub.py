# pip install requests pandas
import json
import os
import time
from datetime import date, timedelta

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv("FINNHUB_API_KEY")
TICKERS = ["AAPL", "MSFT", "NVDA", "AMZN", "TSLA"]

start = date.today() - timedelta(weeks=52)
rows = []

for ticker in TICKERS:
    all_news = []
    for i in range(52):
        d_from = start + timedelta(weeks=i)
        d_to = d_from + timedelta(days=6)
        r = requests.get(
            "https://finnhub.io/api/v1/company-news",
            params={"symbol": ticker, "from": d_from.isoformat(), "to": d_to.isoformat(), "token": API_KEY},
            timeout=30,
        )
        r.raise_for_status()
        news = r.json()
        all_news.extend(news)
        rows.append(
            {
                "ticker": ticker,
                "week": d_from,
                "count": len(news),
                "no_summary": sum(not n.get("summary") for n in news),
            }
        )
        time.sleep(1.1)  # limit 60 zapytań na minutę

    with open(f"news_{ticker}.json", "w", encoding="utf-8") as f:
        json.dump(all_news, f, ensure_ascii=False)
    print(ticker, "gotowe")

df = pd.DataFrame(rows)
df.to_csv("news_counts.csv", index=False)

table = df.pivot(index="week", columns="ticker", values="count")
print(table.to_string())
print("\nTygodnie bez newsów:\n", (table == 0).sum())
print("\nNewsy bez streszczenia:\n", df.groupby("ticker")["no_summary"].sum())
