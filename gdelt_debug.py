"""Descarga GDELT en bloques trimestrales (versión simple)."""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from typing import Iterable

import pandas as pd
from gdeltdoc import Filters, GdeltDoc


def download_gdelt_robusto(
    cache_raw: str,
    search_terms: Iterable[str],
    start_date: str,
    end_date: str,
    sleep_s: float = 5.5,
    max_retries: int = 4,
    retry_base_sleep_s: float = 5.0,
    block_pause_s: float = 6.0,
) -> pd.DataFrame:
    """Descarga artículos GDELT por bloques de 3 meses y guarda caché CSV."""
    if os.path.exists(cache_raw):
        print(f"Cargando caché local: {cache_raw}")
        df_raw = pd.read_csv(cache_raw, parse_dates=["seendate"])
        print(f"  Titulares cacheados: {len(df_raw):,}")
        return df_raw

    start = pd.Timestamp(start_date).normalize()
    end = pd.Timestamp(end_date).normalize()

    api_min_start = pd.Timestamp("2017-01-01")
    if start < api_min_start:
        print(f"⚠ START_DATE ajustado de {start.date()} a {api_min_start.date()}.")
        start = api_min_start

    today_utc = pd.Timestamp(datetime.now(timezone.utc).date())
    if end > today_utc:
        end = today_utc

    if start >= end:
        raise ValueError(f"Rango inválido: start={start.date()} end={end.date()}")

    # bloques trimestrales
    blocks: list[tuple[str, str]] = []
    cur = start
    while cur < end:
        nxt = min(cur + pd.DateOffset(months=3), end)
        blocks.append((cur.strftime("%Y-%m-%d"), nxt.strftime("%Y-%m-%d")))
        cur = nxt

    print("Iniciando descarga desde GDELT...")
    print("(Puede tardar 15-30 minutos para el período completo)\n")
    print(f"Total bloques: {len(blocks)}")

    min_interval = 5.0
    effective_sleep_s = max(sleep_s, min_interval)
    gd = GdeltDoc()
    all_articles: list[pd.DataFrame] = []

    for i, (t_start, t_end) in enumerate(blocks, start=1):
        block_articles: list[pd.DataFrame] = []

        for term in search_terms:
            articles = None
            for attempt in range(max_retries + 1):
                try:
                    flt = Filters(keyword=term, start_date=t_start, end_date=t_end)
                    articles = gd.article_search(flt)
                    break
                except Exception as exc:  # noqa: BLE001
                    msg = repr(exc).lower()
                    is_rate = (
                        "ratelimit" in msg
                        or "please limit requests to one every 5 seconds" in msg
                        or "too many requests" in msg
                    )
                    is_invalid_start = "invalid query start date" in msg

                    if is_invalid_start:
                        print(
                            f"  Error bloque {t_start}, term '{term}': {repr(exc)} "
                            "→ usa START_DATE >= 2017-01-01"
                        )
                        break

                    if (not is_rate) or (attempt == max_retries):
                        print(f"  Error bloque {t_start}, term '{term}': {repr(exc)}")
                        break

                    wait_s = max(retry_base_sleep_s * (2**attempt), min_interval)
                    print(
                        f"  Rate limit bloque {t_start}, term '{term}'. "
                        f"Reintento {attempt + 1}/{max_retries} en {wait_s:.1f}s"
                    )
                    time.sleep(wait_s)

            if articles is not None and len(articles) > 0:
                block_articles.append(articles)

            time.sleep(effective_sleep_s)

        if block_articles:
            all_articles.append(pd.concat(block_articles, ignore_index=True))

        if i % 10 == 0 or i == len(blocks):
            total = sum(len(a) for a in all_articles)
            print(f"  Bloque {i}/{len(blocks)} procesado — acumulado: {total:,} artículos")

        if block_pause_s > 0:
            time.sleep(block_pause_s)

    if not all_articles:
        print("⚠ No se obtuvieron artículos.")
        return pd.DataFrame()

    df_raw = pd.concat(all_articles, ignore_index=True)
    if {"url", "title"}.issubset(df_raw.columns):
        df_raw = df_raw.drop_duplicates(subset=["url", "title"], keep="first")

    if "seendate" in df_raw.columns:
        df_raw["seendate"] = pd.to_datetime(df_raw["seendate"], errors="coerce", utc=True)

    df_raw.to_csv(cache_raw, index=False)
    print(f"\nDescarga completa: {len(df_raw):,} artículos únicos")
    print(f"Caché guardado: {cache_raw}")
    print(f"\nColumnas disponibles: {list(df_raw.columns)}")
    return df_raw
