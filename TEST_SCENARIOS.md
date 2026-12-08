# User test scenarios (8 Dec 2026)

A new user's run of the project, from a fresh clone of GitHub commit `6b6e827`. Every step follows the README, followed by the mistakes a real user is likely to make.

**Set-up:** macOS, Python 3.14.7, new virtual environment from `requirements.txt`.
- **Data:** the UCI download link in the README answered (HTTP 200). The file was copied from an earlier download of the same link, to avoid fetching it again.
- **Checksum:** `analysis.py` checks the file's SHA-256 itself. It passed.

## 1. Following the README
| # | Step | Expected | Result |
|---|---|---|---|
| R1 | `pip install -r requirements.txt` in a new venv | installs with no errors | Pass |
| R2 | `python analysis.py` | runs; writes `results/` and the figures | Pass (exit 0). Gradient boosting MAE 4.12 kWh/day, 7-day average 4.36, same weekday last week 5.91 |
| R3 | `python checks.py` | writes `results/checks.json` | Pass |
| R4 | `python make_report.py` | builds the HTML and PDF report | Pass |
| R5 | `python -m pytest -q` | all tests pass | Pass, 4 of 4 |
| R6 | Compare everything with the committed files | same numbers | Pass. Every file in `results/` and every figure is byte-identical. The PDF's text is identical; only 10 bytes of its creation timestamp differ |

## 2. Mistakes a user might make
| # | Scenario | Expected | Before the fix | After the fix |
|---|---|---|---|---|
| E1 | Run `analysis.py` from another folder (`cd /`) | works, writes into the project folder | Pass | Pass |
| E2 | Data file not downloaded | a plain message saying what to do | Python traceback (`FileNotFoundError`) | "…household_power_consumption.txt not found. Download and unzip the UCI file first (README, Reproduce)." |
| E3 | Data file with one byte changed | stops; never reports numbers from different data | Pass: stops with the checksum message | Pass |
| E4 | Truncated data file (half downloaded) | stops | Pass: stops with the checksum message | Pass |
| E5 | `checks.py` before `analysis.py` | a plain message | Python traceback | "results/ is missing: run analysis.py first." |
| E6 | `make_report.py` before the other two | a plain message | Python traceback | "results/facts.json is missing: run analysis.py, then checks.py, first." |

After the fixes the whole pipeline was run again. Every result file is unchanged, and the 4 tests pass.

## 3. Not covered here
- **Testing with real residents** (does a resident understand the "unusual day" message?) needs real people. The kit is ready, but those sessions have not been held, and no results are claimed for them.
- **Load and security testing** do not apply. This is an offline analysis of a public dataset: no server, no logins, no personal data.
