#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=$CBOTTLE_DATA
DRV_LOG=$ROOT/_staging_sp1r3/driver_20260922T000339Z.log
CODE=$ROOT/sst_patch_code/v17            # 复跑用**冻结的 v17**（与第二阶段同一套代码）
CFG=$ROOT/_queue_rep1/configs/rep1_v2.json
PY=$CBOTTLE_VENV/bin/python
echo "[$(date -u +%FT%TZ)] 排队中：等 $DRV_LOG 出现 === DONE"
until grep -qE '^=== DONE' "$DRV_LOG"; do
  if grep -qE '^!!! (FAILED|ABORT)' "$DRV_LOG"; then echo '判别实验失败 —— 不自动起跑，交人工'; exit 3; fi
  sleep 60
done
echo "[$(date -u +%FT%TZ)] 判别实验完成；起跑 rep1_v2"
[ ! -e $ROOT/sst_patch_runs/rep1_v2 ] || { echo '⛔ 输出目录已存在'; exit 4; }
cd $CODE
"$PY" launch_workers.py --config "$CFG" --audit-inputs-only
# 与已过审的驱动 launch_one() 同一调用形状：EVID + PYTHON_BIN，7 个位置参数
EVID=$ROOT/_queue_rep1/logs ACC_VENV_ACTIVATE="" PYTHON_BIN="$PY" PYTHON3_BIN="$PY" \
    bash "$CODE/acc_launch_v4.sh" "$CODE" "$CFG" 0,1,2,3,4,5,6,7 rep1_$(date -u +%Y%m%dT%H%M%SZ) 120 600 30
echo "[$(date -u +%FT%TZ)] 已启动"
