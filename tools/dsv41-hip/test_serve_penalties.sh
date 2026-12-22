#!/bin/bash
# test_serve_penalties.sh: serve_lib.sh's FREQUENCY_PENALTY, PRESENCE_PENALTY, REPETITION_PENALTY and PENALTY_WINDOW
# keys (defaults 0/0/1.0/128 omit flags from rank 0 argv; non-default values add the corresponding CLI flags;
# invalid values refused; rank 1 argv untouched).
set -u
SERVE_TEST_RANK1_CMD=serve_cmd
# shellcheck source=test_serve_common.sh
source "$(cd "$(dirname "$0")" && pwd)/test_serve_common.sh"

check "defaults omit all penalty flags (rank 0)" 0 'CMD --no-thinking' 'CMD (--frequency-penalty|--presence-penalty|--repetition-penalty|--penalty-window)' 0
check "old conf without penalty keys works (rank 0)" 0 'CMD --no-thinking' 'CMD (--frequency-penalty|--presence-penalty|--repetition-penalty|--penalty-window)' 0 'unset FREQUENCY_PENALTY PRESENCE_PENALTY REPETITION_PENALTY PENALTY_WINDOW'
check "FREQUENCY_PENALTY=0.15 passes --frequency-penalty" 0 'CMD --frequency-penalty' 'CMD (--presence-penalty|--repetition-penalty|--penalty-window)' 0 FREQUENCY_PENALTY=0.15
check "FREQUENCY_PENALTY=0.15 value present" 0 'CMD 0.15' '' 0 FREQUENCY_PENALTY=0.15
check "PRESENCE_PENALTY=0.2 passes --presence-penalty" 0 'CMD --presence-penalty' '' 0 PRESENCE_PENALTY=0.2
check "REPETITION_PENALTY=1.05 passes --repetition-penalty" 0 'CMD --repetition-penalty' '' 0 REPETITION_PENALTY=1.05
check "PENALTY_WINDOW=256 passes --penalty-window" 0 'CMD --penalty-window' '' 0 PENALTY_WINDOW=256
check "PENALTY_WINDOW=0 omits --penalty-window" 0 'CMD --no-thinking' 'CMD --penalty-window' 0 PENALTY_WINDOW=0
check "rank 1 ignores penalty flags" 0 'CMD --pool' 'CMD (--frequency-penalty|--presence-penalty|--repetition-penalty|--penalty-window)' 1 FREQUENCY_PENALTY=0.15 PRESENCE_PENALTY=0.1 REPETITION_PENALTY=1.05 PENALTY_WINDOW=256
check "FREQUENCY_PENALTY > 2 refused" 1 '.*FREQUENCY_PENALTY must be a number in \[-2, 2\].*' 'CMD .*' 0 FREQUENCY_PENALTY=2.5
check "FREQUENCY_PENALTY < -2 refused" 1 '.*FREQUENCY_PENALTY must be a number in \[-2, 2\].*' 'CMD .*' 0 FREQUENCY_PENALTY=-2.5
check "PRESENCE_PENALTY > 2 refused" 1 '.*PRESENCE_PENALTY must be a number in \[-2, 2\].*' 'CMD .*' 0 PRESENCE_PENALTY=3
check "REPETITION_PENALTY=0 refused" 1 '.*REPETITION_PENALTY must be a number in \(0, 10\].*' 'CMD .*' 0 REPETITION_PENALTY=0
check "REPETITION_PENALTY > 10 refused" 1 '.*REPETITION_PENALTY must be a number in \(0, 10\].*' 'CMD .*' 0 REPETITION_PENALTY=11
check "PENALTY_WINDOW > 4096 refused" 1 '.*PENALTY_WINDOW must be an integer 0\.\.4096.*' 'CMD .*' 0 PENALTY_WINDOW=5000

serve_test_finish
