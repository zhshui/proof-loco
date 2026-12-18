# Go2 双专家整路线蒸馏

盲走和视觉专家在相同的随机混合路线、初始条件和速度指令下各跑一次。每条路线只选一位专家提供全部关节目标。Student 用盲走网络初始化本体特征和动作头，再联合训练深度编码器、历史观测编码器、GRU 和单个动作头。部署时只运行 Student。

## 运行环境与权重

在项目根目录执行下面的命令。已验证的环境为 Python 3.12、Isaac Lab（e3f7d9f）、Newton 1.6.1、PyTorch 2.11、ONNX Runtime 1.26 和相邻的 Go2 RL Lab（6c95d9f）。训练和仿真仍需 Go2 RL Lab 的模型定义、配置和执行器。如果它放在其他目录，可传入 `--go2-root`。仿真优先使用本地 `logs/dual_expert/go2.usd`，也可传入 `--go2-usd` 指定完整的机器人文件。

- `policies/blind/model_82500.pt` 是 Go2 RL Lab 的原始盲走权重。
- `policies/visual/` 保存 PROOF 的 `depth_encoder.onnx`、`actor.onnx` 和 `manifest.json`，来自原仓库提交 `afd6ada` 的 `demo/src`。
- `policies/student/` 保存已训练的单 Student。`student.pt` 可用于续训，`student-deployment.torchscript.pt` 可直接播放。
- `logs/` 是本地实验目录，未随仓库上传。在新环境中可以直接播放，或从「重新采集并训练」开始。

```bash
cd ~/ZLX/proof-loco
py="$HOME/IsaacLab/.venv/bin/python3"
s=scripts/dual_expert
m=logs/dual_expert/mixed-courses
export XDG_CACHE_HOME=/tmp/proof-loco-warp-cache
mkdir -p "$XDG_CACHE_HOME"
```

## 用已有示范复训（需要本地示范数据）

三组示范共 60 条路线，选中盲走 40 条、视觉 20 条，共 57,750 帧。默认训练 12 轮，学习率为 0.0001，随机种子为 617。每次训练使用新的输出目录，避免覆盖已有模型。

```bash
"$py" "$s/train_route_student.py" train \
  --data "$m/expert-selection-103000" "$m/reward-fusion-rock/collection" \
         "$m/expert-imitation-training" \
  --output "$m/retrained"
```

## 重新采集并训练

以下命令在五档速度下各采集四条路线。每档速度按 4 条路线一批并行仿真。可用 `--workers` 限制同时运行的批次数。

```bash
run="$m/new-run"
"$py" "$s/eval_mixed.py" --controllers visual blind --collect \
  --seed 120000 --replicas 4 --output "$run/data"

"$py" "$s/train_route_student.py" train \
  --data "$run/data" --output "$run/model"
```

`demonstrations.json` 记录每条路线的得分和获选专家，`training.json` 记录损失与导出校验结果。`student.pt` 用于继续训练，`student-deployment.torchscript.pt` 用于仿真与部署。

如需追加一轮 DAgger，在同一批训练路线上由 Student 独立行走，同时记录两位专家在所访问状态下的动作。训练时沿用该路线原先选中的专家。

```bash
"$py" "$s/eval_mixed.py" --controllers student --collect \
  --checkpoint "$run/model/student-deployment.torchscript.pt" \
  --seed 120000 --replicas 4 --output "$run/visited"

"$py" "$s/train_route_student.py" train \
  --data "$run/data" --student-rollouts "$run/visited" \
  --initialize "$run/model/student.pt" --epochs 1 \
  --output "$run/updated"
```

## 整路线评价

默认路线包含草地、草中实体台阶、单级虚拟石块和普通或陡楼梯，顺序与间距随机。虚拟石块高 10–13 cm，只在深度图中可见。`--mixed-virtual stairs` 可复现旧示范的五级虚拟台阶。跟踪器只给出平面速度，偏航角速度指令始终为零。

每条路线按以下顺序比较，前一项相同时才比较下一项。

1. 成功通过。机器人须登上两处实体楼梯的最高踏面，四脚越过障碍，横向偏离不超过 1.3 m，且直立到达终点。
2. 整条路线是否出现至少 100 N 的磕碰，优先选择没有强碰撞的轨迹。
3. 整条路线磕碰次数更少。
4. 整条路线最大磕碰力更低。

完全相同时选视觉专家。两位专家均未通过时跳过这条路线。磕碰统计使用 200 Hz 的仿真接触力，阈值为 15 N，排除脚掌正常踩踏。同一连杆间隔小于 30 ms 的接触合并为一次。

以下命令用独立种子跑 100 条路线。通过率统计全部路线，磕碰比较只使用双方都通过的路线。

```bash
ckpt="$run/model/student-deployment.torchscript.pt"
"$py" "$s/eval_mixed.py" --controllers student visual blind \
  --checkpoint "$ckpt" --seed 130000 --replicas 20 --output "$run/test"

"$py" "$s/train_route_student.py" compare --checkpoint "$ckpt" \
  --student "$run/test" --blind "$run/test" --visual "$run/test" \
  --output "$run/test/compare.json"
```

## 在 Isaac Lab 循环播放

在能访问桌面的终端里运行，保留当前的 `DISPLAY`。以下命令播放仓库内的原版单 Student。播放新模型时替换 `--student-checkpoint` 的路径。

```bash
"$py" "$s/run_dagger.py" --visualizer newton_gl --loop-route \
  --speed 0.75 --seed 106021 \
  --student-checkpoint policies/student/student-deployment.torchscript.pt
```

新导出的 TorchScript 以 50 Hz 接收深度图 `[B,2,23,44]`、本体历史 `[B,10,45]` 和循环状态，返回 12 个关节目标角（弧度）和下一步状态 `[1,B,128]`。每条路线开始时传入 `None`。保留的原版 Student 在两个输出之间还有一个未参与控制的诊断值，播放脚本兼容这两种接口。
