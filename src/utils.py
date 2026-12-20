import os
import pandas as pd


def md_table(df, index=True, index_name="", digits=4):
    d = df.reset_index(names=index_name or "index") if index else df.copy()
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in d.itertuples(index=False):
        cells = [f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


class Report:
    def __init__(self, path, mode="w", title=None):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if mode == "w":
            with open(path, "w", encoding="utf-8") as f:
                f.write(f"# {title}\n\n" if title else "")

    def add(self, text):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(str(text).rstrip() + "\n\n")

    def h(self, title, lvl=2):
        self.add("#" * lvl + " " + title)

    def code(self, text):
        self.add("```\n" + str(text) + "\n```")