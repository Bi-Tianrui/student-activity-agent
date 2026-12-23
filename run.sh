#!/usr/bin/env bash
# One-click entry for setup, tests, training and the local web chat.
# Usage:
#   ./run.sh           setup if needed, then open the web chat
#   ./run.sh setup     install dependencies and prepare data/model
#   ./run.sh test      run offline program tests
#   ./run.sh train     clean data and retrain the network
#   ./run.sh chat      start the terminal chat
#   ./run.sh web       start the web chat
#   ./run.sh predict   run one saved test-row prediction

set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

PY="$ROOT/.venv/bin/python"
PIP="$ROOT/.venv/bin/pip"
CMD="${1:-web}"

need_python() {
  if ! command -v python3 >/dev/null 2>&1; then
    echo "没有找到 python3。请先安装 Python 3.11 或更新版本。"
    exit 1
  fi
}

venv_ready() {
  [ -x "$PY" ] && "$PY" -c "import torch, pandas, sklearn, matplotlib, openpyxl" >/dev/null 2>&1
}

setup_venv() {
  need_python
  if [ ! -x "$PY" ]; then
    echo "正在创建虚拟环境 .venv"
    python3 -m venv .venv
  fi
  if ! venv_ready; then
    echo "正在安装依赖"
    "$PIP" install -r requirements.txt
  fi
}

need_key() {
  if [ ! -f .env ]; then
    cp .env.example .env
    echo "已生成 .env。请打开这个文件，在 LLM_API_KEY= 后面填写 DeepSeek 密钥，然后再运行。"
    exit 1
  fi
  local key
  key="$(awk -F= '/^LLM_API_KEY=/{sub(/^[^=]*=/, ""); print; exit}' .env | tr -d '[:space:]')"
  if [ -z "$key" ]; then
    echo ".env 里还没有填写 LLM_API_KEY。填好后再运行。"
    exit 1
  fi
}

ensure_data() {
  if [ ! -f "data/raw/中国大学生生活方式及其身心健康样例数据集.xlsx" ]; then
    echo "正在下载公开样例数据"
    "$PY" scripts/download_data.py
  fi
  if [ ! -f data/processed/train.csv ] || [ ! -f data/processed/test.csv ]; then
    echo "正在清洗数据并划分训练集"
    "$PY" src/prepare_data.py
  fi
}

ensure_model() {
  ensure_data
  if [ ! -f models/daytime_mlp.pt ] || [ ! -f models/scaler.json ]; then
    echo "正在训练白天状态网络"
    "$PY" src/train_model.py
  fi
}

setup_all() {
  setup_venv
  ensure_model
  echo "准备完成。模型在 models/，清洗结果在 data/processed/。"
}

case "$CMD" in
  setup)
    setup_all
    ;;
  test)
    setup_venv
    ensure_model
    "$PY" -m unittest tests.test_agent
    ;;
  train)
    setup_venv
    ensure_data
    "$PY" src/prepare_data.py
    "$PY" src/train_model.py
    ;;
  predict)
    setup_venv
    ensure_model
    "$PY" scripts/predict_one.py
    ;;
  chat)
    setup_all
    need_key
    "$PY" scripts/chat.py
    ;;
  web)
    setup_all
    need_key
    echo "正在启动网页。浏览器会打开 http://127.0.0.1:8765/"
    "$PY" scripts/web.py
    ;;
  -h|--help|help)
    sed -n '2,11p' "$0"
    ;;
  *)
    echo "不认识的命令：$CMD"
    echo "可用命令：setup、test、train、predict、chat、web"
    exit 1
    ;;
esac
