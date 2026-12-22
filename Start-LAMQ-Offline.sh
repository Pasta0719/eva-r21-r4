set -eu
source "$HOME/.venvs/lde-lamq/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
cd "$HOME"
exec lamq serve "$HOME/.cache/huggingface/hub/models--shinmegamiboson--Qwen4-35B-A3B-LookAtMyQuant-11.8GB/snapshots/cbce1b22e6cbf9bf36058a934c7565c8da00c01b" --device cuda --host 127.0.0.1 --port 8000 --context 8192 --max-tokens 6144 --model-id qwen4-35b-a3b --ui
