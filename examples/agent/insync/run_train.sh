#! /bin/bash
set -x

export TOKENIZERS_PARALLELISM=false
export RAY_DEDUP_LOGS=0
export RLINF_EXT_MODULE=rlinf.agents.insync

CONFIG_PATH="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
REPO_PATH=$(dirname $(dirname $(dirname "$CONFIG_PATH")))
export PYTHONPATH=${REPO_PATH}:$PYTHONPATH

if [ -z "$1" ] || [[ "$1" == *=* ]] || [[ "$1" == +* ]] || [[ "$1" == ~* ]] || [[ "$1" == -* ]]; then
    CONFIG_NAME="qwen3.5-4b-grpo-fsdp-insync-mt"
else
    CONFIG_NAME=$1
    shift
fi

python "${REPO_PATH}/examples/agent/insync/train.py" --config-path "${CONFIG_PATH}/config/" --config-name "$CONFIG_NAME" "$@"
