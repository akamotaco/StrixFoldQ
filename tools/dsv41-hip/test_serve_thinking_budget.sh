#!/bin/bash
# test_serve_thinking_budget.sh: serve_lib.sh's THINKING_BUDGET and THINKING_BUDGET_MODE keys (default 0/hard omit
# flags from rank 0 argv; positive THINKING_BUDGET adds --thinking-budget; THINKING_BUDGET_MODE=soft adds
# --thinking-budget-mode soft; invalid values refused; rank 1 argv untouched).
set -u
SERVE_TEST_RANK1_CMD=serve_cmd
# shellcheck source=test_serve_common.sh
source "$(cd "$(dirname "$0")" && pwd)/test_serve_common.sh"

check "defaults omit --thinking-budget, --thinking-budget-mode and --no-thinking-budget-auto (rank 0)" 0 'CMD --no-thinking' 'CMD (--thinking-budget|--thinking-budget-mode|--no-thinking-budget-auto)' 0
check "old conf without keys works (rank 0)" 0 'CMD --no-thinking' 'CMD (--thinking-budget|--thinking-budget-mode|--no-thinking-budget-auto)' 0 'unset THINKING_BUDGET THINKING_BUDGET_MODE THINKING_BUDGET_AUTO'
check "THINKING_BUDGET=1024 passes --thinking-budget 1024" 0 'CMD --thinking-budget' 'CMD --thinking-budget-mode' 0 THINKING_BUDGET=1024
check "THINKING_BUDGET=1024 value present" 0 'CMD 1024' '' 0 THINKING_BUDGET=1024
check "THINKING_BUDGET_MODE=soft passes --thinking-budget-mode" 0 'CMD --thinking-budget-mode' '' 0 THINKING_BUDGET_MODE=soft
check "THINKING_BUDGET_MODE=soft value present" 0 'CMD soft' '' 0 THINKING_BUDGET_MODE=soft
check "THINKING_BUDGET_AUTO=0 passes --no-thinking-budget-auto" 0 'CMD --no-thinking-budget-auto' '' 0 THINKING_BUDGET_AUTO=0
check "THINKING_BUDGET_AUTO=1 omits --no-thinking-budget-auto" 0 'CMD --no-thinking' 'CMD --no-thinking-budget-auto' 0 THINKING_BUDGET_AUTO=1
check "both budget and soft mode pass to rank 0" 0 'CMD --thinking-budget-mode' '' 0 THINKING_BUDGET=2048 THINKING_BUDGET_MODE=soft
check "rank 1 ignores thinking budget flags" 0 'CMD --pool' 'CMD (--thinking-budget|--thinking-budget-mode|--no-thinking-budget-auto)' 1 THINKING_BUDGET=2048 THINKING_BUDGET_MODE=soft THINKING_BUDGET_AUTO=0
check "negative THINKING_BUDGET refused" 1 '.*THINKING_BUDGET must be a whole number.*' 'CMD .*' 0 THINKING_BUDGET=-1
check "non-numeric THINKING_BUDGET refused" 1 '.*THINKING_BUDGET must be a whole number.*' 'CMD .*' 0 THINKING_BUDGET=abc
check "invalid THINKING_BUDGET_MODE refused" 1 '.*THINKING_BUDGET_MODE must be hard or soft.*' 'CMD .*' 0 THINKING_BUDGET_MODE=gentle
check "invalid THINKING_BUDGET_AUTO refused" 1 '.*THINKING_BUDGET_AUTO must be 0 or 1.*' 'CMD .*' 0 THINKING_BUDGET_AUTO=2

serve_test_finish
