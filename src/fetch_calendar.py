"""Build the raw economic calendar: data/raw/calendar/events_raw.csv.

Only SCHEDULED events, whose dates are public in advance (golden rule).
Sources:
  - USD rate decisions: FOMC meeting pages on federalreserve.gov
  - EUR rate decisions: ECB "monetary policy decisions" pages on ecb.europa.eu
  - USD non-farm payrolls (NFP): BLS release rule (the BLS website blocks
    scripts). The Employment Situation comes out on the third Friday after the
    week that contains the 12th of the month.
Not yet included: GBP and JPY rate decisions, CPI releases (see data dictionary).

The output CSV is committed. Run this again only to refresh it.
"""
import html
import re
import time
import urllib.request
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


def fetch(url, attempts=3):
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read().decode("utf-8", errors="ignore")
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


# Listed on the source pages but not scheduled in advance, so they are dropped:
# - 2003-09-15: an extra FOMC session the day before the scheduled 16 September meeting
# - 2008-10-08: the emergency rate cut coordinated between central banks
NOT_SCHEDULED = {("USD", date(2003, 9, 15)), ("EUR", date(2008, 10, 8))}


if __name__ == "__main__":
    rows = []
    for d in fomc_dates():
        rows.append((d, "USD", "rate_decision", "federalreserve.gov FOMC meetings"))
    for d in ecb_dates():
        rows.append((d, "EUR", "rate_decision", "ecb.europa.eu monetary policy decisions"))
    for d in nfp_dates():
        rows.append((d, "USD", "nfp", "BLS release rule (third Friday after reference week)"))
    rows = [r for r in rows if (r[1], r[0]) not in NOT_SCHEDULED]
    events = pd.DataFrame(rows, columns=["event_date", "currency", "event_type", "source"])
    events = events.sort_values(["event_date", "currency", "event_type"]).reset_index(drop=True)
    events.to_csv(OUT, index=False)
    print(events.groupby(["currency", "event_type"])["event_date"].agg(["count", "min", "max"]))
