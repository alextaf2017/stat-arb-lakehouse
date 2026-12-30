"""Genera dashboards/stat_arb.lvdash.json (dashboard AI/BI di Databricks).

    python scripts/build_dashboard.py [--catalog workspace --schema stat_arb]

Il JSON è generato da qui per tenerlo leggibile e versionabile: si modifica questo script,
non il JSON. Il bundle lo deploya come risorsa `dashboards` (resources/dashboard.yml).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

OUT = Path("dashboards/stat_arb.lvdash.json")


def datasets(cat: str, sch: str) -> list[dict[str, Any]]:
    t = f"`{cat}`.`{sch}`"
    q = {
        "paper_pnl": f"SELECT date, equity, drawdown, returns FROM {t}.gold_paper_pnl",
        "paper_kpi": f"""SELECT
  (SELECT count(*) FROM {t}.gold_paper_log) AS giorni_registrati,
  (SELECT round(100 * (equity - 1), 2) FROM {t}.gold_paper_pnl ORDER BY date DESC LIMIT 1)
    AS rendimento_pct,
  (SELECT n_open_pairs FROM {t}.gold_paper_log ORDER BY as_of_date DESC LIMIT 1)
    AS coppie_aperte""",
        "paper_positions": f"""SELECT pair AS coppia, side AS lato, round(z, 2) AS z_score,
  round(weight_y, 4) AS peso_y, round(weight_x, 4) AS peso_x, as_of_date AS al
FROM {t}.gold_paper_positions""",
        "paper_log": f"""SELECT as_of_date AS giorno, generated_at AS generato_alle,
  n_open_pairs AS coppie, round(gross_exposure, 3) AS esposizione_lorda, pairs AS coppie_aperte
FROM {t}.gold_paper_log ORDER BY as_of_date DESC""",
        "equity_history": f"""SELECT date, equity, 'Live config (storico)' AS serie
FROM {t}.gold_paper_backtest
UNION ALL
SELECT date, equity, concat('M2 baseline - ', hedge) AS serie FROM {t}.gold_strategy_daily""",
        "grid_top": f"""SELECT config_id, round(sharpe, 2) AS sharpe,
  round(sharpe_gross, 2) AS sharpe_lordo,
  CAST(n_pair_periods AS INT) AS coppie_periodo, round(time_invested, 2) AS tempo_investito
FROM {t}.gold_grid_results ORDER BY sharpe DESC""",
        "grid_family": f"""SELECT CAST(formation_days AS INT) AS formazione,
  coalesce(CAST(fdr_alpha AS STRING), 'nessuna') AS fdr,
  CASE WHEN require_johansen THEN 'sì' ELSE 'no' END AS johansen,
  round(avg(sharpe), 2) AS sharpe_medio, round(avg(sharpe_gross), 2) AS sharpe_lordo_medio,
  CAST(round(avg(n_pair_periods)) AS INT) AS coppie_periodo
FROM {t}.gold_grid_results GROUP BY ALL ORDER BY sharpe_medio DESC""",
        "validation": f"""SELECT metric AS metrica, round(value, 3) AS valore, text AS testo
FROM {t}.gold_validation ORDER BY metric""",
        "pbo": f"SELECT is_sharpe, oos_sharpe FROM {t}.gold_validation_pbo",
    }
    return [{"name": k, "displayName": k, "query": v} for k, v in q.items()]


def _pos(x: int, y: int, w: int, h: int) -> dict[str, int]:
    return {"x": x, "y": y, "width": w, "height": h}


def _fields(*names: str) -> list[dict[str, str]]:
    return [{"name": n, "expression": f"`{n}`"} for n in names]


def text(name: str, md: str, pos: dict[str, int]) -> dict[str, Any]:
    return {"widget": {"name": name, "textbox_spec": md}, "position": pos}


def counter(name: str, ds: str, field: str, title: str, pos: dict[str, int]) -> dict[str, Any]:
    return {
        "widget": {
            "name": name,
            "queries": [
                {
                    "name": "main_query",
                    "query": {"datasetName": ds, "fields": _fields(field), "disaggregated": True},
                }
            ],
            "spec": {
                "version": 2,
                "widgetType": "counter",
                "encodings": {"value": {"fieldName": field, "displayName": title}},
                "frame": {"showTitle": True, "title": title},
            },
        },
        "position": pos,
    }


def chart(
    name: str,
    kind: str,
    ds: str,
    x: str,
    y: str,
    title: str,
    pos: dict[str, int],
    color: str | None = None,
    x_temporal: bool = True,
    desc: str = "",
) -> dict[str, Any]:
    names = [x, y] + ([color] if color else [])
    enc: dict[str, Any] = {
        "x": {
            "fieldName": x,
            "scale": {"type": "temporal" if x_temporal else "quantitative"},
            "displayName": x,
        },
        "y": {"fieldName": y, "scale": {"type": "quantitative"}, "displayName": y},
    }
    if color:
        enc["color"] = {"fieldName": color, "scale": {"type": "categorical"}, "displayName": color}
    return {
        "widget": {
            "name": name,
            "queries": [
                {
                    "name": "main_query",
                    "query": {"datasetName": ds, "fields": _fields(*names), "disaggregated": True},
                }
            ],
            "spec": {
                "version": 3,
                "widgetType": kind,
                "encodings": enc,
                "frame": {
                    "showTitle": True,
                    "title": title,
                    "showDescription": bool(desc),
                    "description": desc,
                },
            },
        },
        "position": pos,
    }


# Formato delle colonne come lo salva l'editor delle dashboard: i tipi validi sono
# string, integer, float (displayAs "number" + numberFormat), datetime, complex.
_COLUMN_FORMATS: dict[str, dict[str, str]] = {
    "string": {"type": "string", "displayAs": "string"},
    "integer": {"type": "integer", "displayAs": "number", "numberFormat": "0"},
    "float": {"type": "float", "displayAs": "number", "numberFormat": "0.000"},
    "date": {"type": "datetime", "displayAs": "datetime", "dateTimeFormat": "DD/MM/YYYY"},
    "datetime": {"type": "datetime", "displayAs": "datetime", "dateTimeFormat": "DD/MM/YYYY HH:mm"},
}


def _column(name: str, typ: str, order: int) -> dict[str, Any]:
    return {
        "fieldName": name,
        "booleanValues": ["false", "true"],
        "imageUrlTemplate": "{{ @ }}",
        "imageTitleTemplate": "{{ @ }}",
        "imageWidth": "",
        "imageHeight": "",
        "linkUrlTemplate": "{{ @ }}",
        "linkTextTemplate": "{{ @ }}",
        "linkTitleTemplate": "{{ @ }}",
        "linkOpenInNewTab": True,
        **_COLUMN_FORMATS[typ],
        "visible": True,
        "order": 100000 + order,
        "title": name,
        "allowSearch": typ == "string",
        "alignContent": "right" if typ in ("integer", "float") else "left",
        "allowHTML": False,
        "highlightLinks": False,
        "useMonospaceFont": False,
        "preserveWhitespace": False,
    }


def table(
    name: str, ds: str, cols: list[tuple[str, str]], title: str, pos: dict[str, int]
) -> dict[str, Any]:
    columns = [_column(c, typ, i) for i, (c, typ) in enumerate(cols)]
    return {
        "widget": {
            "name": name,
            "queries": [
                {
                    "name": "main_query",
                    "query": {
                        "datasetName": ds,
                        "fields": _fields(*(c for c, _ in cols)),
                        "disaggregated": True,
                    },
                }
            ],
            "spec": {
                "version": 1,
                "widgetType": "table",
                "encodings": {"columns": columns},
                "invisibleColumns": [],
                "allowHTMLByDefault": False,
                "itemsPerPage": 25,
                "paginationSize": "default",
                "condensed": True,
                "withRowNumber": False,
                "frame": {"showTitle": True, "title": title},
            },
        },
        "position": pos,
    }


def pages() -> list[dict[str, Any]]:
    paper = [
        text(
            "t_paper",
            "# Paper trading\n"
            "Configurazione **pre-registrata il 21/12/2026** (formazione 1 anno, nessuna "
            "correzione FDR, conferma Johansen, |z| ≥ 2, hedge statico, capitale diviso tra le "
            "coppie). Ogni sera i pesi target vengono **registrati prima** di conoscere i "
            "rendimenti successivi: è l'unico test davvero fuori campione.",
            _pos(0, 0, 6, 2),
        ),
        counter("k_days", "paper_kpi", "giorni_registrati", "Giorni registrati", _pos(0, 2, 2, 2)),
        counter(
            "k_ret", "paper_kpi", "rendimento_pct", "Rendimento cumulato (%)", _pos(2, 2, 2, 2)
        ),
        counter("k_pairs", "paper_kpi", "coppie_aperte", "Coppie aperte", _pos(4, 2, 2, 2)),
        chart(
            "c_paper_eq",
            "line",
            "paper_pnl",
            "date",
            "equity",
            "Equity paper trading",
            _pos(0, 4, 6, 6),
        ),
        table(
            "tb_pos",
            "paper_positions",
            [
                ("coppia", "string"),
                ("lato", "string"),
                ("z_score", "float"),
                ("peso_y", "float"),
                ("peso_x", "float"),
                ("al", "date"),
            ],
            "Posizioni all'ultima decisione",
            _pos(0, 10, 3, 6),
        ),
        table(
            "tb_log",
            "paper_log",
            [
                ("giorno", "date"),
                ("generato_alle", "datetime"),
                ("coppie", "integer"),
                ("esposizione_lorda", "float"),
                ("coppie_aperte", "string"),
            ],
            "Registro delle decisioni (append-only)",
            _pos(3, 10, 3, 6),
        ),
    ]
    research = [
        chart(
            "c_hist",
            "line",
            "equity_history",
            "date",
            "equity",
            "Backtest 2011-oggi",
            _pos(0, 0, 6, 7),
            color="serie",
            desc="Equity storica della configurazione live e delle due versioni della milestone 2",
        ),
        table(
            "tb_family",
            "grid_family",
            [
                ("formazione", "integer"),
                ("fdr", "string"),
                ("johansen", "string"),
                ("sharpe_medio", "float"),
                ("sharpe_lordo_medio", "float"),
                ("coppie_periodo", "integer"),
            ],
            "Griglia: effetto medio delle scelte di selezione",
            _pos(0, 7, 3, 8),
        ),
        table(
            "tb_grid",
            "grid_top",
            [
                ("config_id", "string"),
                ("sharpe", "float"),
                ("sharpe_lordo", "float"),
                ("coppie_periodo", "integer"),
                ("tempo_investito", "float"),
            ],
            "Griglia: tutte le 144 configurazioni",
            _pos(3, 7, 3, 8),
        ),
    ]
    validation = [
        text(
            "t_val",
            "# Validazione\n"
            "Il migliore di 144 tentativi è credibile? **Deflated Sharpe** (soglia = Sharpe "
            "massimo atteso per caso), **PBO** con CSCV (quante volte il migliore in-sample "
            "finisce sotto la mediana out-of-sample) e **bootstrap** a blocchi.",
            _pos(0, 0, 6, 2),
        ),
        table(
            "tb_val",
            "validation",
            [("metrica", "string"), ("valore", "float"), ("testo", "string")],
            "Metriche di validazione",
            _pos(0, 2, 3, 9),
        ),
        chart(
            "c_pbo",
            "scatter",
            "pbo",
            "is_sharpe",
            "oos_sharpe",
            "Sharpe in-sample vs out-of-sample del migliore IS (12.870 split)",
            _pos(3, 2, 3, 9),
            x_temporal=False,
            desc="Pendenza negativa = più brilla in-sample, peggio va fuori campione",
        ),
    ]
    return [
        {"name": "paper", "displayName": "Paper trading", "layout": paper},
        {"name": "research", "displayName": "Backtest e griglia", "layout": research},
        {"name": "validation", "displayName": "Validazione", "layout": validation},
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--catalog", default="workspace")
    ap.add_argument("--schema", default="stat_arb")
    args = ap.parse_args()
    dash = {"datasets": datasets(args.catalog, args.schema), "pages": pages()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dash, indent=2, ensure_ascii=False) + "\n")
    print(f"scritto {OUT}")


if __name__ == "__main__":
    main()
