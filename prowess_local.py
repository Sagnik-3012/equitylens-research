"""Optional private fallback for the user's existing Infosys Prowess database."""
from pathlib import Path
import sqlite3
import pandas as pd


def load_local_company(query: str, db_path: Path) -> tuple[str | None, pd.DataFrame]:
    if not db_path.exists():
        return None, pd.DataFrame()
    query = str(query or "").strip().upper()
    if query.endswith(".NS") or query.endswith(".BO"):
        query = query.rsplit(".", 1)[0]
    if query.startswith("NSE:"):
        query = query.split(":", 1)[1]
    try:
        con = sqlite3.connect(str(db_path))
        company = con.execute(
            "SELECT company_id, company_name, nse_symbol, isin FROM companies WHERE upper(nse_symbol)=? OR upper(company_name)=? OR upper(isin)=? LIMIT 1",
            (query.upper(), query.upper(), query.upper()),
        ).fetchone()
        if not company:
            con.close()
            return None, pd.DataFrame()
        company_id, name, symbol, isin = company
        df = pd.read_sql_query(
            """SELECT fs.period_end AS Period, fs.frequency AS Frequency,
                      fs.accounting_basis AS Basis, li.item_code AS Code,
                      li.source_label AS Label, li.value AS Value,
                      li.currency AS Currency, li.unit_scale AS Unit
               FROM financial_statements fs JOIN financial_line_items li
                 ON fs.statement_id=li.statement_id
               WHERE fs.company_id=? ORDER BY fs.period_end""",
            con, params=(company_id,),
        )
        con.close()
        return name, df
    except sqlite3.Error:
        return None, pd.DataFrame()
