# Endgame bet (23-27 Nov 2026): applied to strategy/Moo_Manow.py

`bet_staged.patch` is the diff that was applied to `strategy/Moo_Manow.py` on 20 Nov 2026 (kept for review and for
re-applying after a revert: `git apply research/endgame_bet/bet_staged.patch`). Background: research/REPORT.md sections 21-23.

What the code does:
- Mon 23 Nov: sells TISCO, BBL, KBANK, SCB (each sale checked against Expected Payoff at the tape price) and buys DELTA with the cash.
- Tue 24 Nov, only if the bet was not built on Monday (the code reached main after Monday's 09:30 cut-off): the same step runs a day late (`BET_RETRY`).
- Wed 25 Nov: if the bet is still on and Tuesday's close shows Total Return below -0.5%, sells ADVANC, EGCO, MINT, GULF, CPN (and any Monday leftovers) and buys more DELTA (cap 90% of NAV).
- Any morning: if the previous close shows Total Return >= +1.0%, sells DELTA back to its 4.5% hedge weight; nothing is bought afterwards.
- While the bet is live: no other buys, no take-profit, no drawdown guard, no morning exposure cut. A sale at a loss still has to pass the Expected-Payoff check.

Variants by editing `BET_STAGES`: delete the second line for the round-1 version (4 names plus lock); shorten the first tuple for a smaller bet.

Test: `.venv/bin/python research/endgame_bet/test_bet2.py [stage-2 threshold] [lock level, or one per tape] [normal|late]`
runs a seeded copy of the live book through the 25, 28, 29, 30 Sep 2026 tick tapes on the real engine, from the repository's
own `strategy/Moo_Manow.py` (set `BET_CAND=<dir>` to test another copy of the `strategy/` package). Runs used on 20 Nov:
- `99 1.0,1.0,1.0,-99 normal`   stage 2 and the lock forced: DELTA 42.7% -> 87.8% -> sold back to 4.1%
- `-0.5 1.0 normal`             live settings
- `99 1.0,1.0,1.0,-99 late`     Monday missed: stage 1 runs on the second tape through `BET_RETRY`
- `BET_FREE_LOCK=1 ... 99 1.0,-99,1.0,1.0 normal` and `BET_FREE_LOCK=1 ... -99 1.0,1.0,-99,1.0 late`   nothing is bought back after a lock
