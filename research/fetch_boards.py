"""Download the organizers' ranking sheet (tabs CU, TU, MU) and save each league as
research/data/<league>_board_<data-date>.csv, the same columns the earlier snapshots use.
Usage: python research/fetch_boards.py"""
import os, re, html, urllib.request
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHEET = "https://docs.google.com/spreadsheets/u/0/d/1VrKMZQ1HrTCviqjAvCav-Gnw6whUn5r1Npw-fxYO5lM/htmlview/sheet?headers=true&gid="
GIDS = {"cu": "18377331", "tu": "2141285647", "mu": "1247876893"}
HEAD = "Rank,University,Team,ExcessReturn,PortReturn,PortMaxdrawdown,CalmarRatio,TotalRoundTrip,ProfitableRoundTrip,WinRate,AvgPortExposure,ExpectedPayoff,StocksTraded,FirstRun"

def cells(tr):
    return [html.unescape(re.sub(r"<[^>]+>", "", c)).strip() for c in re.findall(r"<td[^>]*>([\s\S]*?)</td>", tr)]

for lg, gid in GIDS.items():
    req = urllib.request.Request(SHEET + gid, headers={"User-Agent": "Mozilla/5.0"})
    page = urllib.request.urlopen(req, timeout=30).read().decode("utf-8")
    date = re.search(r"ข้อมูล ณ วันที่ (\d{4}-\d{2}-\d{2})", page).group(1)
    rows = [cells(tr) for tr in re.split(r"<tr[^>]*>", page)[1:]]
    rows = [r[:14] for r in rows if len(r) >= 14 and r[0].isdigit()]
    out = os.path.join(ROOT, "research", "data", f"{lg}_board_{date}.csv")
    with open(out, "w") as f:
        f.write(HEAD + "\n" + "\n".join(",".join(x.replace(",", "") for x in r) for r in rows) + "\n")
    print(f"{lg.upper()} {date}: {len(rows)} teams -> {os.path.relpath(out, ROOT)}")
