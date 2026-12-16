# v0.3.5 重复照片分组实验

在学校 JupyterLab 的 Terminal 里执行下列 Bash 命令。训练只依赖独立的 MMDII-Core 和已经发布的 r2 数据。服务器端无需论文仓库。正式结果保存在持久卷上的 Core 工作目录。

## 1. 首次准备

已有独立检出时更新 `main`。以下命令使用上一次训练记录中的目录。

```bash
cd /home/user/PROJECT/MMDII/MMDII-Core
git pull --ff-only origin main
uv sync --locked --extra train --python 3.11
```

如果这台 Pod 尚未检出 Core，在 `/home/user/PROJECT/MMDII` 下运行 `git clone https://github.com/BonexP/MMDII-Core.git`，再执行上述命令。锁文件指定 PyTorch 2.5.1 和 CUDA 12.1 构建。默认解释器为 `.venv/bin/python`，可用 `PYTHON` 指定已安装当前 Core 和训练依赖的解释器。

## 2. 启动或续跑

```bash
cd /home/user/PROJECT/MMDII/MMDII-Core
RELEASE=/home/user/PROJECT/MMDII/data/dataset/mmdii-v0-2/releases/weld-independent-v0-2-1-r2
OUT=outputs/repeated-image-group-v0-3-5
CUDA_VISIBLE_DEVICES=0 bash scripts/run_repeated_image_group_suite.sh "$RELEASE" "$OUT"
```

若数据路径有变，只需调整 `RELEASE`。可先在启动命令末尾追加 `--dry-run`，在前台核对发布数据、40 套划分和训练矩阵。这一步不需要 GPU，也不产生正式结果。

后台进程先检查 CUDA、依赖和数据摘要。随后在五折、三折各取第 1 套的第 0 折，分别跑 ExtraTrees 和一轮真实双分支训练。四次短跑都通过后自动进入正式训练。前四个正式任务结束后开始按实测速度估算剩余时间。原服务器历史耗时折算约 8 小时。

```bash
cat "$OUT/status.json"
tail -f "$OUT/suite.log"
```

`Ctrl+C` 退出日志查看。`completed` 为通过校验的任务数，`current` 为当前任务，`eta_seconds` 为预计剩余秒数。`suite.log` 列出每次训练的详细日志路径。终端断开后 `nohup` 会保留进程。Pod 重启后，在同一持久目录用同一版本代码重新执行启动命令。若状态为 `failed`，先查看 `error` 和对应的 `train.log`。

每次运行从同一个种子开始，连续完成全部外折。中断时仅重跑未完成或损坏的整次运行。已完成的任务会重新校验输入、配置、代码、结果摘要、101 条折外记录和指标。旧的不完整目录转入 `.quarantine/`。同一输出目录有进程锁。

## 3. 验收与回传

在 Core 根目录运行。重新登录后需重新设置 `RELEASE` 和 `OUT`。以下命令逐步执行，确认验证成功后再提交结果。

```bash
bash scripts/run_repeated_image_group_suite.sh "$RELEASE" "$OUT" --validate-only
git add -- "$OUT"/k*-r*-seed-* "$OUT/run-metadata.json" "$OUT/status.json" "$OUT/suite.log"
git diff --cached --stat | tail -n 5
git commit -m "Record v0.3.5 repeated photograph-group OOF results" -- "$OUT"
git push origin HEAD:main
```

完整结果应为 240 次交叉验证、960 个外折、24,240 条焊缝折外预测。每个正式目录含 `.complete`、`run_config.json`、`fold_metrics.json`、`training_summary.json`、`oof_predictions.csv` 和 `train.log`。短跑、隔离目录、锁、PID、缓存、模型权重和原始数据留在训练机。回传后，本地在 MMDII 的 Core 子模块拉取结果，再更新父仓库的子模块指针。

## 4. 固定协议

- `configs/repeated_image_group_v0_3_5.csv` 保存论文既有的 `repeat=1..20` 五折和三折分配，折号从 0 开始，按样本 ID 对齐。历史 v0.3.4 原始五折单列。r2 发布文件保持原样。
- 两种模型都使用 `flash/blur/tunnel` 和三轴力，种子为 7、17、27。ExtraTrees 使用 18 个整段统计量、300 棵树、平衡类权重、关闭 bootstrap。深度模型用原始波形与五层 db4 SWT、ModernTCN 和 ConvNeXt2D-Lite、mean MIL、20 轮、每批 4 条、AdamW、学习率 0.001、权重衰减 0.0001。标准化和类权重均由各自训练折计算。
- 五折主比较和三折敏感性分析分别汇总。同一划分及种子下用 ExtraTrees 减去深度模型指标，先取三个种子的均值，再统计 20 套划分的中位数、四分位距和方向。折均宏 AP 跳过无阳性标签，全阳性标签记 1。另算仅保留两类齐全的折内标签，以及汇总全部焊缝的 AP。
