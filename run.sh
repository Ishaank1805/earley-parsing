#!/bin/bash
set -e

echo "=========================================="
echo "  Earley Parser - Full Run"
echo "=========================================="

# --- Environment setup ---
pip install tqdm --quiet 2>/dev/null || pip install tqdm --break-system-packages --quiet 2>/dev/null

chmod +x parse.py parse2.py prettyprint

# ══════════════════════════════════════════════════════
# STANDARD TESTS (verify correctness)
# ══════════════════════════════════════════════════════

echo ""
echo ">>> parse.py on arith.gr (correctness check)"
python3 parse.py arith.gr arith.sen | perl prettyprint

echo ""
echo ">>> parse.py on papa.gr"
python3 parse.py papa.gr papa.sen | perl prettyprint

echo ""
echo ">>> parse.py on permissive.gr"
python3 parse.py permissive.gr permissive.sen | perl prettyprint

echo ""
echo ">>> parse.py on english.gr"
python3 parse.py english.gr english.sen | perl prettyprint

# ══════════════════════════════════════════════════════
# Q1: "time flies like an arrow" — CHART + ALL PARSES
# ══════════════════════════════════════════════════════

echo ""
echo "######################################################"
echo "  Q1: Earley chart for 'time flies like an arrow'"
echo "######################################################"
python3 parse.py --chart timeflies.gr timeflies.sen 2>&1 | tee q1_chart.txt

echo ""
echo "######################################################"
echo "  Q2: All parses with probabilities"
echo "######################################################"
python3 parse.py --all-parses timeflies.gr timeflies.sen 2>&1 | tee q2_all_parses.txt

echo ""
echo ">>> Best parse (with spans):"
python3 parse.py timeflies.gr timeflies.sen | perl prettyprint

# ══════════════════════════════════════════════════════
# Q3: "the man shot the soldier with a gun" — CHART
# ══════════════════════════════════════════════════════

echo ""
echo "######################################################"
echo "  Q3: Chart + all parses for soldier grammar"
echo "######################################################"
python3 parse.py --chart soldier.gr soldier.sen 2>&1 | tee q3_chart.txt

echo ""
python3 parse.py --all-parses soldier.gr soldier.sen 2>&1 | tee q3_all_parses.txt

echo ""
echo ">>> Best parse (with spans):"
python3 parse.py soldier.gr soldier.sen | perl prettyprint

# ══════════════════════════════════════════════════════
# Q4: parse2 on wallstreet.gr
# ══════════════════════════════════════════════════════

echo ""
echo "######################################################"
echo "  parse2 correctness check on arith.gr"
echo "######################################################"
python3 parse2.py arith.gr arith.sen

echo ""
echo "######################################################"
echo "  parse2 on wallstreet.gr (may take a few minutes)"
echo "######################################################"
python3 parse2.py --progress wallstreet.gr wallstreet.sen | tee wallstreet.par

echo ""
echo ">>> Pretty-printed wallstreet parses:"
perl prettyprint < wallstreet.par

echo ""
echo "=========================================="
echo "  Done. Report data saved to:"
echo "    q1_chart.txt       — full chart for Q1"
echo "    q2_all_parses.txt  — all parses for Q2"
echo "    q3_chart.txt       — full chart for Q3"
echo "    q3_all_parses.txt  — all parses for Q3"
echo "    wallstreet.par     — wallstreet output"
echo "=========================================="
