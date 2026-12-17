"""Build the raw economic calendar: data/raw/calendar/events_raw.csv.

Only SCHEDULED events, whose dates are public in advance (golden rule).
Sources:
  - USD rate decisions: FOMC meeting pages on federalreserve.gov
  - EUR rate decisions: ECB "monetary policy decisions" pages on ecb.europa.eu
  - GBP rate decisions: Bank of England MPC voting history spreadsheet (past)
    and its "upcoming MPC dates" page (current and next year)
  - JPY rate decisions: Bank of Japan meeting minutes pages (past) and its
    meeting schedule page (current and next year)
  - USD non-farm payrolls (NFP): BLS release rule (the BLS website blocks
    scripts). The Employment Situation comes out on the third Friday after the
    week that contains the 12th of the month.
Not included: CPI releases. The US CPI schedule is only on the BLS website,
which blocks scripts (see docs/data_sources.md).

The output CSV is committed. Run this again only to refresh it.
"""
import html
import io
import re
import time
import urllib.request
import zipfile
from datetime import date, timedelta

import pandas as pd

FIRST_YEAR, LAST_YEAR = 2003, 2027
OUT = "data/raw/calendar/events_raw.csv"
HEADERS = {"User-Agent": "Mozilla/5.0 (educational project; economic calendar)"}
MONTHS = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July",
     "August", "September", "October", "November", "December"], start=1)}
SHORT = {"Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6, "Jul": 7,
         "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12}


def fetch(url, attempts=3, binary=False):
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
                return data if binary else data.decode("utf-8", errors="ignore")
        except Exception:
            if attempt == attempts - 1:
                raise
            time.sleep(5)


# ---------------------------------------------------------------- FOMC
def fomc_from_history_page(text, year):
    """Older years: headings like 'January 27-28 Meeting - 2015'.

    'Conference Call' entries are skipped: they were not scheduled in advance.
    """
    dates = set()
    # Forms seen: 'March 17-18', 'Jan/Feb 31-1', 'April/May 30-1', 'July 31-August 1'
    pattern = r"([A-Za-z/]+) (\d+(?:-(?:[A-Za-z]+ )?\d+)?)\s+Meeting - " + str(year)
    for month, days in re.findall(pattern, text):
        named = re.findall(r"[A-Za-z]+", days)     # 'July 31-August 1' -> August
        month = named[-1] if named else month.split("/")[-1]
        last_day = int(re.findall(r"\d+", days)[-1])  # the decision is on the last day
        dates.add(date(year, SHORT[month[:3]], last_day))
    return dates


def fomc_from_calendar_page(text):
    """Recent years: one section per year with month and day cells."""
    dates = set()
    sections = re.split(r'<h4><a id="\d+">', text)
    for section in sections[1:]:
        year = int(section[:4])
        months = re.findall(r'fomc-meeting__month[^>]*><strong>([^<]+)<', section)
        days = re.findall(r'fomc-meeting__date[^>]*>([^<]+)<', section)
        for month, day in zip(months, days):
            if "notation vote" in day or "unscheduled" in day.lower():
                continue
            month = month.split("/")[-1]           # 'Jan/Feb' -> decision in Feb
            last_day = int(re.findall(r"\d+", day)[-1])
            dates.add(date(year, MONTHS.get(month, SHORT.get(month[:3])), last_day))
    return dates


def fomc_dates():
    dates = set()
    for year in range(FIRST_YEAR, 2021):
        page = fetch(f"https://www.federalreserve.gov/monetarypolicy/fomchistorical{year}.htm")
        dates |= fomc_from_history_page(page, year)
        time.sleep(1)
    dates |= fomc_from_calendar_page(fetch("https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"))
    return sorted(d for d in dates if FIRST_YEAR <= d.year <= LAST_YEAR)


# ----------------------------------------------------------------- ECB
def ecb_dates():
    dates = set()
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        try:
            page = fetch(f"https://www.ecb.europa.eu/press/govcdec/mopo/{year}/html/index_include.en.html")
        except Exception:
            continue                                # future year not published yet
        for iso, title in re.findall(r'<dt isoDate="(\d{4}-\d{2}-\d{2})">.*?<div class="title"><a[^>]*>([^<]+)</a>',
                                     page, re.S):
            if "monetary policy decision" in html.unescape(title).lower():
                dates.add(date.fromisoformat(iso))
        time.sleep(1)
    return sorted(dates)


# ----------------------------------------------------------------- BoE
BOE_VOTING = "https://www.bankofengland.co.uk/-/media/boe/files/monetary-policy-summary-and-minutes/mpcvoting.xlsx"
BOE_UPCOMING = "https://www.bankofengland.co.uk/monetary-policy/upcoming-mpc-dates"


def boe_from_voting_xlsx(data):
    """Past decisions: column B of the 'Bank Rate Decisions' sheet holds one date
    per MPC decision, stored as an Excel day number. Read with the standard
    library (an .xlsx file is a zip of XML files), so no extra package is needed.
    """
    sheet = zipfile.ZipFile(io.BytesIO(data)).read("xl/worksheets/sheet1.xml").decode()
    dates = set()
    for serial in re.findall(r'<c r="B\d+"(?:(?!t="s")[^>])*><v>(\d{5})</v>', sheet):
        d = date(1899, 12, 30) + timedelta(days=int(serial))          # Excel day 0
        dates.add(BOE_ANNOUNCED.get(d, d))
    return dates


# The spreadsheet gives the VOTE date. A few votes were held the day before
# the announcement; we want the announcement date, when the market learns it.
BOE_ANNOUNCED = {
    date(2013, 10, 9): date(2013, 10, 10), date(2014, 4, 9): date(2014, 4, 10),
    date(2014, 10, 8): date(2014, 10, 9), date(2015, 5, 8): date(2015, 5, 11),
    date(2015, 6, 3): date(2015, 6, 4), date(2015, 7, 8): date(2015, 7, 9),
}


def boe_from_upcoming_page(text):
    """Current and next year: '2026 confirmed dates ... Thursday 5 February ...'."""
    text = html.unescape(re.sub(r"<[^>]+>", " ", text)).replace("\xa0", " ")
    dates = set()
    for year, block in re.findall(r"(\d{4}) confirmed dates(.*?)(?=\d{4} confirmed dates|$)", text, re.S):
        for day, month in re.findall(r"(?:Monday|Tuesday|Wednesday|Thursday|Friday)\s+(\d{1,2})\s+([A-Z][a-z]+)", block):
            dates.add(date(int(year), MONTHS[month], int(day)))
    return dates


def boe_dates():
    dates = boe_from_voting_xlsx(fetch(BOE_VOTING, binary=True))
    dates |= boe_from_upcoming_page(fetch(BOE_UPCOMING))
    return sorted(d for d in dates if FIRST_YEAR <= d.year <= LAST_YEAR)


# ----------------------------------------------------------------- BoJ
BOJ_MINUTES = "https://www.boj.or.jp/en/mopo/mpmsche_minu/minu_{year}/index.htm"
BOJ_SCHEDULE = "https://www.boj.or.jp/en/mopo/mpmsche_minu/index.htm"


def boj_from_minutes_page(text, year):
    """Past meetings, one link per meeting: 'December 17 and 18, 2015' or 'April 30, 2015'.
    The decision is announced on the last day of the meeting."""
    text = html.unescape(text).replace("\xa0", " ")
    dates = set()
    # Only link texts followed by '[PDF': other dates on the page are publication dates.
    pattern = r"([A-Z][a-z]+) (\d{1,2})(?: and (?:([A-Z][a-z]+) )?(\d{1,2}))?, " + str(year) + r"\s*\[PDF"
    for month, day1, month2, day2 in re.findall(pattern, text):
        if month not in MONTHS:
            continue
        last_month = MONTHS[month2] if month2 in MONTHS else MONTHS[month]
        dates.add(date(year, last_month, int(day2 or day1)))
    return dates | boj_from_old_minutes_page(text, year)   # 2003-2006 pages


def boj_from_old_minutes_page(text, year):
    """Pages up to 2006: 'Jan. 24, 2005 | Meeting on December 16 and 17'.
    The first date is when the minutes came out; the page year is the meeting year."""
    dates = set()
    pattern = r"Meeting on ([A-Z][a-z]+) (\d{1,2})(?: and (?:([A-Z][a-z]+) )?(\d{1,2}))?"
    for month, day1, month2, day2 in re.findall(pattern, re.sub(r"<[^>]+>", " ", text)):
        if month not in MONTHS:
            continue
        last_month = MONTHS[month2] if month2 in MONTHS else MONTHS[month]
        dates.add(date(year, last_month, int(day2 or day1)))
    return dates


def boj_from_schedule_page(text):
    """Current and next year: one table per year; the first cell of each row is
    the meeting, e.g. 'Jan. 22 (Thurs.), 23 (Fri.)' or 'Apr. 30 (Thurs.), May 1 (Fri.)'."""
    dates = set()
    for year, table in re.findall(r"Table\s*:\s*(\d{4})(.*?)</table>", text, re.S):
        for row in re.findall(r"<tr[^>]*>(.*?)</tr>", table, re.S):
            cells = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, re.S)
            if not cells:
                continue
            first = html.unescape(re.sub(r"<[^>]+>", " ", cells[0]))
            parts = re.findall(r"(?:([A-Z][a-z]+)\.?\s+)?(\d{1,2})\s*\(", first)
            if not parts:
                continue
            month = None
            for name, _ in parts:                  # the last month name in the cell
                month = SHORT.get(name[:3], month) if name else month
            if month:
                dates.add(date(int(year), month, int(parts[-1][1])))
    return dates


def boj_dates():
    dates = set()
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        try:
            dates |= boj_from_minutes_page(fetch(BOJ_MINUTES.format(year=year)), year)
        except Exception:
            pass                                    # minutes not published yet
        time.sleep(1)
    dates |= boj_from_schedule_page(fetch(BOJ_SCHEDULE))
    return sorted(d for d in dates if FIRST_YEAR <= d.year <= LAST_YEAR)


# ----------------------------------------------------------------- NFP
def nfp_release(year, month):
    """BLS rule for the Employment Situation about (year, month).

    The reference week runs Sunday to Saturday and contains the 12th. The
    release is the third Friday after that Saturday, i.e. Saturday + 20 days.
    Holidays: 1 January moves a week later, 4 July moves to the day before.
    Government shutdowns (October 2013, autumn 2025) are not corrected.
    """
    twelfth = date(year, month, 12)
    saturday = twelfth + timedelta(days=(5 - twelfth.weekday()) % 7)
    release = saturday + timedelta(days=20)
    if (release.month, release.day) == (1, 1):
        release += timedelta(days=7)
    elif (release.month, release.day) == (7, 4):
        release -= timedelta(days=1)
    return release


def nfp_dates():
    out = []
    for year in range(FIRST_YEAR - 1, LAST_YEAR + 1):
        for month in range(1, 13):
            release = nfp_release(year, month)
            if FIRST_YEAR <= release.year <= LAST_YEAR:
                out.append(release)
    return sorted(out)


# Listed on the source pages but NOT scheduled in advance, so they are dropped
# (using them would tell the model about a meeting nobody knew was coming):
# - USD 2003-09-15: extra FOMC session the day before the scheduled meeting
# - EUR, GBP 2008-10-08: emergency rate cut coordinated between central banks
# - GBP 2020-03-11 and 2020-03-19: Covid emergency cuts
# - JPY: extraordinary meetings in the 2008 crisis, 2009-2011 (strong yen,
#   swap lines) and the Covid meeting brought forward to 2020-03-16
NOT_SCHEDULED = {
    ("USD", date(2003, 9, 15)),
    ("EUR", date(2008, 10, 8)),
    ("GBP", date(2008, 10, 8)), ("GBP", date(2020, 3, 11)), ("GBP", date(2020, 3, 19)),
    ("JPY", date(2008, 9, 18)), ("JPY", date(2008, 9, 29)), ("JPY", date(2008, 10, 14)),
    ("JPY", date(2008, 12, 2)), ("JPY", date(2009, 12, 1)), ("JPY", date(2010, 5, 10)),
    ("JPY", date(2010, 8, 30)), ("JPY", date(2011, 11, 30)), ("JPY", date(2020, 3, 16)),
}


if __name__ == "__main__":
    rows = []
    for d in fomc_dates():
        rows.append((d, "USD", "rate_decision", "federalreserve.gov FOMC meetings"))
    for d in ecb_dates():
        rows.append((d, "EUR", "rate_decision", "ecb.europa.eu monetary policy decisions"))
    for d in boe_dates():
        rows.append((d, "GBP", "rate_decision", "bankofengland.co.uk MPC dates"))
    for d in boj_dates():
        rows.append((d, "JPY", "rate_decision", "boj.or.jp monetary policy meetings"))
    for d in nfp_dates():
        rows.append((d, "USD", "nfp", "BLS release rule (third Friday after reference week)"))
    rows = [r for r in rows if (r[1], r[0]) not in NOT_SCHEDULED]
    events = pd.DataFrame(rows, columns=["event_date", "currency", "event_type", "source"])
    events = events.sort_values(["event_date", "currency", "event_type"]).reset_index(drop=True)
    events.to_csv(OUT, index=False)
    print(events.groupby(["currency", "event_type"])["event_date"].agg(["count", "min", "max"]))
