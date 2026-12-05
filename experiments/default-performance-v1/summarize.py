"""Summarize every retained timing, including failed groups; no outlier rejection."""
import csv,json,statistics,sys
from collections import defaultdict
from pathlib import Path
HERE=Path(__file__).resolve().parent

def main():
    groups=defaultdict(list)
    for path in sorted((HERE/"raw").glob("measure-*.jsonl")):
        for line in path.read_text().splitlines():
            row=json.loads(line)
            if "elapsed_ns" in row:
                key=(path.name,row["engine"],row["case"],row["level"],row["count"],row["operation"])
                groups[key].append(row)
    fields=["file","engine","case","level","count","operation","samples","warmups","errors","median_ns","min_ns","max_ns","median_ns_per_item"]
    with (HERE/"timing-summary.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for key,rows in groups.items():
            kept=[r["elapsed_ns"] for r in rows if not r["warmup"] and r["status"]=="ok"]
            record=dict(zip(fields[:6],key))
            record.update(samples=len(kept),warmups=sum(r["warmup"] for r in rows),errors=sum(r["status"]!="ok" for r in rows))
            if kept:
                record.update(median_ns=statistics.median(kept),min_ns=min(kept),max_ns=max(kept),median_ns_per_item=statistics.median(kept)/key[4] if key[4] else "")
            writer.writerow(record)
    print(f"{len(groups)} groups summarized")
if __name__=="__main__":main()
