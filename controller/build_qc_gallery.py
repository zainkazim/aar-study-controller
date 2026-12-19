"""Build one local browser gallery containing every current production QC plot."""

from html import escape
from pathlib import Path
import csv


qc = Path(__file__).resolve().parents[1] / "logs" / "study" / "production" / "qc"
images = sorted(
    (p for p in (qc / "plots").rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}),
    key=lambda p: p.relative_to(qc).as_posix().lower(),
)

cards = []
for image in images:
    rel = image.relative_to(qc).as_posix()
    label = image.relative_to(qc / "plots").as_posix()
    cards.append(
        f'<article><h2>{escape(label)}</h2><a href="{escape(rel)}">'
        f'<img src="{escape(rel)}" alt="{escape(label)}"></a></article>'
    )

merged = qc.parent / "merged" / "merged_trials.csv"
participants = set()
valid_count = 0
unrated_count = 0
if merged.exists():
    with merged.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            participants.add(row.get("participant", ""))
            valid = (row.get("match_status") == "matched" and
                     all(row.get(f"q{i}") for i in range(1, 6)))
            valid_count += int(valid)
            unrated_count += int(not valid)
participants.discard("")

html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Production QC plots</title>
<style>
body{{margin:0;background:#edf1f4;color:#172533;font:15px Arial,sans-serif}}
header{{position:sticky;top:0;z-index:2;padding:16px 24px;background:#123b5d;color:white;
box-shadow:0 2px 8px #0004}} h1{{margin:0 0 4px;font-size:24px}} header p{{margin:0}}
main{{display:grid;grid-template-columns:repeat(auto-fit,minmax(520px,1fr));gap:18px;padding:18px}}
article{{background:white;border:1px solid #ccd6dd;border-radius:8px;padding:12px;
box-shadow:0 1px 4px #0002}} h2{{font-size:14px;margin:0 0 10px;color:#123b5d}}
img{{display:block;width:100%;height:auto;border:1px solid #dde4e8}}
</style></head><body><header><h1>Production QC plots</h1>
<p>{len(images)} current images &bull; {len(participants)} participants &bull;
{valid_count} valid ratings &bull; {unrated_count} unrated trials</p>
</header><main>{''.join(cards)}</main></body></html>"""

out = qc / "ALL_QC_PLOTS.html"
out.write_text(html, encoding="utf-8")
print(f"{out} | {len(images)} images")
