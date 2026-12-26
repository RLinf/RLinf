#! /bin/bash
set -x

tabs 4

REPO_PATH="${REPO_PATH:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
export REPO_PATH
export PYTHONPATH="${REPO_PATH}:${REPO_PATH}/tests/e2e_tests/elastic_scaling${PYTHONPATH:+:${PYTHONPATH}}"

PYTHON_BIN="$(command -v python || command -v python3)"
TEST_FILE="${REPO_PATH}/tests/e2e_tests/elastic_scaling/test_elastic_scaling_e2e.py"

# Run each scenario in a fresh Python process because Cluster and Manager proxies
# are process-wide singletons bound to one Ray cluster instance.
"${PYTHON_BIN}" -m pytest -v -s "${TEST_FILE}" -k "test_single_node_elastic_scaling_and_fault_recovery_e2e" "$@"
exit_code=$?
if [ $exit_code -ne 0 ]; then
    exit $exit_code
fi

"${PYTHON_BIN}" -m pytest -v -s "${TEST_FILE}" -k "test_multi_node_dynamic_join_node_death_and_rejoin_e2e" "$@"
