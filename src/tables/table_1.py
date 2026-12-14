"""Table I — post-processing parameter specification (Sec. III-E).

Columns: Parameter | Sym. | Ref. | Value | Unit

Generated from meta/params_dump.csv (experiment/dump_params.py), which reads the values out of
LaneStitcher and the selected StitchConfig. Nothing here is typed by hand — that is the whole
point of the table: the specification the reviewer asked for (R3-3b) has to be the specification
the results were produced with.

Values are in pixels, except the ground sampling distance of the first row, which is what converts
them to metres (R2-3). `Ref.` names the equation or the section where each parameter is used, so a
reader can go from the table back to the text. Rows keep the reading order of Section III.

Two files are written, and the markdown one is meant to be pasted into the manuscript as is:

    Tables/table_1.csv   the same rows for downstream use
    Tables/table_1.md    the manuscript table

Usage (from src/):
    python tables/table_1.py
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path
import config as cfg
import table_common as tc

COLUMNS = ['Parameter', 'Sym.', 'Ref.', 'Value', 'Unit']
ALIGN = ['---', ':---:', ':---:', '---:', ':---:']
DUMP_COLUMNS = ['parameter', 'symbol', 'ref', 'value', 'unit']


class Table1Builder:
    """Format the parameter dump as the manuscript table."""

    def __init__(self, dump_path, save_name):
        self._dump_path = dump_path
        self._save_name = save_name

    def build(self):
        frame = self._read_dump()
        if frame is None:
            return
        table = frame[DUMP_COLUMNS].copy()
        table.columns = COLUMNS
        tc.save_csv(table, self._save_name)
        self._save_markdown(table)

    def _read_dump(self):
        if not os.path.exists(self._dump_path):
            print(f"[table_1] {self._dump_path} not found -> run experiment/dump_params.py first")
            return None
        # dtype=str keeps the values exactly as dump_params formatted them (5, not 5.0)
        return pd.read_csv(self._dump_path, keep_default_na=False, dtype=str)

    def _save_markdown(self, table):
        path = os.path.join(cfg.RESULT_PATH, 'Tables', os.path.splitext(self._save_name)[0] + '.md')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        text = markdown_table(table)
        with open(path, 'w', encoding='utf-8') as f:
            f.write(text)
        print(f"[table_1] markdown table -> {path}\n")
        print(text)


def markdown_table(table) -> str:
    """One markdown row per parameter, with the column alignment the manuscript uses."""
    lines = ['| ' + ' | '.join(COLUMNS) + ' |', '| ' + ' | '.join(ALIGN) + ' |']
    lines += ['| ' + ' | '.join(str(value) for value in row) + ' |'
              for row in table.itertuples(index=False)]
    return '\n'.join(lines) + '\n'


def main():
    Table1Builder(os.path.join(cfg.RESULT_PATH, 'meta', 'params_dump.csv'), 'table_1.csv').build()


if __name__ == "__main__":
    main()
