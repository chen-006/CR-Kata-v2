# CR-Kata-v2 · Apex-18M

**皇室战争（Clash Royale）纯零和自博弈强化学习。**
包含确定性 C++17 对战模拟器（带只用公开信息的 16 通道 EffectOracle）、面向 Cloud TPU v5e-4 的 JAX 训练套件，以及只依赖 PyTorch 的推理代码。

[English](README.md) · [架构与训练](docs/ARCHITECTURE_AND_TRAINING.md) ·
[观测 ABI（Schema 4.2）](docs/OBSERVER_ABI_4.md) · [Release v1.1.0](https://github.com/chen-006/CR-Kata-v2/releases/tag/v1.1.0)

## 亮点

* **从零训练，只看终局胜负。** 胜 +1、负 −1，没有奖励塑形，不用人类录像，也不做模仿学习。对手来自自博弈联赛，每局都换边配对。
* **1960 万参数 Actor（Apex-18M）。** 实体 Transformer + 左右镜像等变（Z2）的棋盘网格 + 规划器；一个 7 选 1 动作头 `[等待, 手牌0..3, 技能0..1]`，加一个按所选卡牌条件化的 576 格落点头。
* **只用公开信息的 EffectOracle。** 对每张手牌 × 576 个格子，引擎在可见局面上实打实模拟 60 tick（PhysGhost），输出 16 个效果通道。改动任何对手私有信息，智能体看到的输入 **0 bit** 变化。
* **快速模拟器。** 由 [crforge](https://github.com/voonhous/crforge) 移植的 C++17 引擎，多线程 VecEnv + 零拷贝 NumPy 绑定，`-Wall -Wextra -Werror` 编译。
* **训练便宜。** 一台 Spot TPU v5e-4，约 20 小时，约 8 亿帧。
* **训练状态全部公开（v1.1.0）。** `u = 8100` 的完整学习器都已发布：带公开信息价值头的 Actor、696 万参数的 Critic，以及精确的 AdamW/PPG 优化器状态。可以在推理时用价值头看实时胜率，也可以从 BT 1975.45 接着训练，或者专门训练针对它的 Exploiter。

## 成绩（Wave-3，128 局）

8 个固定对手，每个打 16 局（换边配对），纯网络、不搜索，温度 `STANDARD = (1.0, 0.5, 0.5)`。0 故障、0 超时、0 非法动作。

| 检查点 | Bradley–Terry | 95% 置信区间 | 胜–平–负 | 得分率 |
|---|---:|---|---:|---:|
| **u = 8100**（本次发布） | **1975.45** | 1871.5 – 2073.6 | 108–0–20 | **84.4%** |
| u = 8700 | 1943.88 | 1865.4 – 2057.4 | 105–0–23 | 82.0% |

`u = 8100` 对每个对手都是净胜：

| 对手 | 胜–负 | 对手 | 胜–负 |
|---|---:|---|---:|
| buttercup | 14–2 | first_light_cr | 16–0 |
| royale_fish_b_v275 | 15–1 | cr_bench_moonlight | 16–0 |
| cr_bench_master_m169 | 16–0 | cr_rl_public_ppo_724m | 11–5 |
| kata_r3_102m_u2300 | 10–6 | golemsmash_latest | 10–6 |

完整记录（逐对手皇冠数、出牌活动、哈希）见 [weights/RESULTS_u8100.json](weights/RESULTS_u8100.json)。对手机器人不在本仓库里。

## 目录

```
sim/        C++17 模拟器、C ABI、Schema 4.2 观测、EffectOracle、构建脚本、
            零拷贝 Python VecEnv（crsim_vecenv_v2.py）、游戏数据表（CRTB）
train_v2/   sim/ 和 train_cr/ 共用的冻结 schema 与契约
train_cr/   JAX 自博弈训练：模型、Critic、PPO/PPG、GAE、联赛、采样、断点
runtime/    独立 PyTorch Actor + 单局绑定（不需要 JAX）
weights/    权重清单和评测记录；二进制从 Release 下载
ops/        Cloud TPU v5e-4 启动器（云端标识全部是参数）
scripts/    CPU 测试与冒烟启动器、静态隔离审计
docs/       架构说明、观测 ABI、接口契约
```

## 快速上手（推理）

需要：支持 x86-64-v3（AVX2）的 64 位 CPU、Python 3.10+、`pip install -r requirements-eval.txt`。

**1. 准备引擎。** Windows（MinGW-w64 g++）：

```powershell
powershell -ExecutionPolicy Bypass -File sim\build_capi_v2.ps1 -RebuildAll
```

Linux（g++、binutils；构建路径不要带空格）：

```sh
sh sim/build_capi_v2_linux.sh
```

也可以从 Release 下载预编译的 `libcrsim_v2.dll` 放进 `sim/build/`。

**2. 下载权重**（约 76 MiB；要价值头再加 `-p aux_heads_u008100.npz`，689 KiB）：

```sh
gh release download v1.1.0 -R chen-006/CR-Kata-v2 -D weights \
   -p actor_u008100.npz -p static_tab_v4.npy -p card_desc_v4.npy
# 或者
for f in actor_u008100.npz static_tab_v4.npy card_desc_v4.npy; do
  curl -fL -o weights/$f https://github.com/chen-006/CR-Kata-v2/releases/download/v1.1.0/$f
done
```

**3. 验证。**

```sh
python -I -B runtime/apex18m_torch.py --self-test --device cpu   # 校验哈希 + 跑一次前向
python -I -B runtime/crsim_v4_min.py --verify --device cpu       # 600 tick 实战 + 0 bit 泄露检查
```

如果 `weights/aux_heads_u008100.npz` 在，`--verify` 还会打印对局中途的公开价值，并检查在对手私有状态被改动时价值 logits 也逐位不变。

**4. 接入一席。** 在仓库根目录运行：

```python
from runtime.crsim_v4_min import ACTOR, HOG, BAIT, CrSimV4Engine, CrSimV4Battle
from runtime.apex18m_torch import Apex18MActor, init_seat_rng
bot, rng = Apex18MActor(ACTOR, device="cpu"), init_seat_rng(8100, 0)
with CrSimV4Engine(ACTOR) as e, CrSimV4Battle(e) as b:
    b.init_paired_deck(8100, e.deck_from_names(HOG), e.deck_from_names(BAIT))
    packed, oracle, fault = b.extract_obs_v4_public(0)
    if fault: raise RuntimeError(fault)
    slot, tile, rng = bot.sample_action(packed, oracle, rng_state=rng)
    if not b.submit_action(0, slot, tile)[0]: raise RuntimeError("action refused")
    b.step(5)
```

* 席位 0 为蓝方、1 为红方。每局每席只初始化一次 RNG，之后传回上次返回的 `rng`。每次决策：先取齐两席观测，再各自提交动作，最后统一推进 5 tick（0.25 秒）。完整循环见 [`runtime/crsim_v4_min.py`](runtime/crsim_v4_min.py)。
* `slot = 0` 等待，1–4 出手牌，5–6 放技能。`tile = y * 18 + x`，用自己视角的坐标（红方已经翻转好）。
* 卡组是 8 个不重复的基础卡名，拼写以 [`runtime/card_vocab_v4.json`](runtime/card_vocab_v4.json) 为准。卡牌和国王默认 11 级。
* 输入是 `uint32[3712]` 和 `uint32[4, 576, 4]`，一定要检查 `fault`。不要把对局句柄或对手的观测交给策略。

## 公开价值头（Value Head）推理

Actor 训练时在自己的主干上带了一个辅助价值头。它读的输入和策略完全一样，只有本席的公开观测，所以可以当作公平的实时胜负估计。`u = 8100` 附近训练批次上的解释方差：`actor_val_ev ≈ 0.87`（u = 8051–8100 的均值；双席训练 Critic 约 0.95）。

```python
from runtime.apex18m_torch import Apex18MActor
bot = Apex18MActor("weights/actor_u008100.npz", aux_heads="weights/aux_heads_u008100.npz", device="cpu")
# 或者：bot = Apex18MActor("weights/train_bundle_u008100.npz")  # 训练包自带价值头
value, win_prob, logits = bot.predict_value(packed, oracle)   # 一席的观测，可批量
print(f"value {value[0]:+.3f}  期望得分 {win_prob[0]:.1%}")
```

* `value ∈ [−1, 1]` 是从该席视角看的折扣终局回报期望（胜 +1、负 −1、平 0）；`win_prob = (value + 1) / 2` 是对应的期望得分。
* `logits` 是 51 个 HL-Gauss logits，支撑点为 `arange(-25, 26) * 0.06`；`value = clip(Σ softmax(logits) · centers, −1, 1)`，与 `train_cr/ppo.py`、`train_cr/gae.py` 完全一致。
* `forward_batch(packed, oracle, return_value=True)` 一次前向同时返回策略 logits 和原始 `aux_val [B, 54]`。第 51–53 列是只在终局帧上训练的胜/平/负辅助输出，不能当中局估计用。
* JAX 训练代码和本 PyTorch 运行时在 24 个真实中局观测上，54 维 logits 最大误差 `7.6e-6`，`value` 最大误差 `5.1e-7`。

## 训练（`train_cr/`）

安装 `pip install -r requirements-train.txt`（TPU 机器上用 `jax[tpu]==0.6.2`）。

**CPU 测试与冒烟**（模拟 4 个设备、不用 GPU，4 核整套约 5–10 分钟）：

```sh
python scripts/cpu_launch.py -- -m unittest discover -s train_cr/tests -t . -v
python scripts/cpu_launch.py -- -m train_cr.run --run-dir runs/smoke --profile cpu_smoke \
    --cpu-test --warmup-wait --ticks 4 --macro-ticks 2 --updates 2
```

测试覆盖：圣水先验与评测温度、Actor 左右镜像 0-ULP 等变、Critic 反对称、联合 PPO 与终局 GAE、6 个生产 TPU 内核的 XLA HLO 审计、4 设备端到端训练 → 断点续训逐位一致 → 校验、PPO/Critic 遇 NaN 与 KL 尖峰回滚、1960 万全尺寸训练 + 封存导出、训练包热启动 + 优化器恢复 + 断点续训，以及公开价值头的 JAX ↔ PyTorch 一致性。

**Cloud TPU v5e-4。** 所有云端标识都从环境变量或参数读取，代码里没有写死任何值，也不会注入代理。

```sh
export CR_GCP_PROJECT=your-project CR_TPU_ZONE=us-west4-a CR_GCS_BUCKET=gs://YOUR_BUCKET
python ops/tpu_launch.py check                 # 离线：审计 + 打包源码
python ops/tpu_launch.py create                # Spot v5litepod-4
python ops/tpu_launch.py sync --bootstrap      # 上传、编译 libcrsim_v2.so、装 JAX
# 第一阶段
python ops/tpu_launch.py start --run-id apex18m -- --deck-pool core80 --workers 52 \
    --checkpoint-every 100 --export-every 300 --updates 3000
# 第二阶段（续训）
python ops/tpu_launch.py start --run-id apex18m -- --resume --deck-pool mixed900 \
    --sharp-frac 0.35 --adaptive-decks --workers 52 --checkpoint-every 100 --export-every 300
# 平台期降档（续训）：先 --lr-scale 0.5 --macro-ticks 32，再 --lr-scale 0.25 --macro-ticks 64
python ops/tpu_launch.py status --run-id apex18m
python ops/tpu_launch.py delete
```

训练日程和降档为什么有效，见 [docs/ARCHITECTURE_AND_TRAINING.md](docs/ARCHITECTURE_AND_TRAINING.md)。

### 从 `u = 8100`（BT 1975.45）继续训练

```sh
gh release download v1.1.0 -R chen-006/CR-Kata-v2 -D weights \
   -p train_bundle_u008100.npz -p train_opt_u008100.npz     # 102.5 MiB + 354.8 MiB
```

* `--init-from weights/train_bundle_u008100.npz`：载入 Actor（98 个策略张量 + 3 个辅助头）和 Critic，保留 `update = 8100`、`frames = 796,262,400`，学习率、先验和落点熵的日程都从原处接着走；训练包里的策略同时作为固定锚点登记进联赛。想从 update 0 开一个新日程，加 `--init-reset-clock`。
* `--init-opt weights/train_opt_u008100.npz`：再恢复精确的 AdamW/PPG 动量，优化器计数从 `[61176, 122408, 7648]`（actor、critic、PPG）接着递增，没有 Adam 重新预热的波动。不加的话动量从零开始。
* `--init-pool-actor ACTOR.npz`（可重复）：把更多 `cr_clean_7way_v1` Actor 加进初始联赛当对手。原训练的 42 个历史快照和回放缓存不在发布内容里，所以续训开始时联赛里只有训练包这一个锚点，回放为空。
* 第一次存档之后就是普通训练：中断后用 `--resume` 续（不再带 `--init-*`）。

本地 4 设备 CPU 冒烟（不用 GPU，4 核约 75 秒一步）：

```sh
python scripts/cpu_launch.py -- -m train_cr.run --run-dir runs/u8100_smoke --profile apex_18m_7way \
    --cpu-test --cpu-serial --warmup-wait --envs-per-chip 4 --ticks 4 --macro-ticks 2 \
    --updates 2 --init-from weights/train_bundle_u008100.npz --init-opt weights/train_opt_u008100.npz
python scripts/cpu_launch.py -- -m train_cr.run --run-dir runs/u8100_smoke --profile apex_18m_7way \
    --cpu-test --cpu-serial --warmup-wait --envs-per-chip 4 --ticks 4 --macro-ticks 2 \
    --updates 1 --resume
```

Cloud TPU v5e-4，沿用 `u = 8100` 时的训练参数（记录在 `weights/train_bundle_u008100.json` 的 `source_config`）：

```sh
gcloud compute tpus tpu-vm ssh cr-kata-v2 --zone "$CR_TPU_ZONE" --project "$CR_GCP_PROJECT" --command \
  'mkdir -p ~/cr/init && cd ~/cr/init && for f in train_bundle_u008100 train_opt_u008100; do
     for e in npz json; do curl -fsSLO https://github.com/chen-006/CR-Kata-v2/releases/download/v1.1.0/$f.$e; done
   done'
# 加引号是为了让 ~ 留到 TPU 机器上展开（train_cr.run 会在那边展开）
python ops/tpu_launch.py start --run-id apex18m_u8100 -- \
    --init-from '~/cr/init/train_bundle_u008100.npz' --init-opt '~/cr/init/train_opt_u008100.npz' \
    --deck-pool mixed900 --sharp-frac 0.5 --adaptive-decks --lr-scale 0.5 --macro-ticks 32 \
    --workers 52 --checkpoint-every 100 --export-every 300
# Spot 被回收后：同一个 run id，加 --resume 和同样的训练参数，不带 --init-*
```

**针对 u = 8100 训练 Exploiter。** `--exploiter-from-bundle` 从训练包热启动，并让所有对手固定为训练包里的策略（再加上 `--init-pool-actor` 指定的），学习器专门学怎么打赢它。定期导出后，可以用 `--inject-exploiter` 喂回主训练。

```sh
python ops/tpu_launch.py start --run-id exploit_u8100 -- \
    --init-from '~/cr/init/train_bundle_u008100.npz' --exploiter-from-bundle \
    --deck-pool mixed900 --workers 52 --checkpoint-every 100 --export-every 100 --updates 1000
```

`--init-from` 不能和 `--resume`、`--exploiter-target`、`--exploiter-from-ckpt` 同用；`--init-opt`、`--init-reset-clock`、`--exploiter-from-bundle` 必须配 `--init-from`。

## 公平性与防泄露

* Actor 只看到自己这一席的公开观测和公开 EffectOracle；对手的手牌、队列、圣水、随机数和待执行指令从结构上就不进入输入。
* `runtime/crsim_v4_min.py --verify` 在克隆出的对局上改动对手的全部私有字段，断言两份输出逐位相同，公开价值头的 logits 也逐位相同。
* `scripts/isolation_audit.py` 静态检查训练代码只导入标准库、NumPy、JAX 和本仓库自己的模块。

## Release 资产（v1.1.0）

| 文件 | 大小 | 用途 |
|---|---:|---|
| `actor_u008100.npz` / `.json` | 75.3 MiB | 推理用 Actor 和清单（固定 SHA-256） |
| `static_tab_v4.npy`、`card_desc_v4.npy` | 561 KiB | Actor 用的卡牌与实体静态表 |
| `aux_heads_u008100.npz` / `.json` | 689 KiB | 公开价值头（另含信念头、空间头），与 Actor 绑定 |
| `train_bundle_u008100.npz` / `.json` | 102.5 MiB | u = 8100 的全部可训练权重：Actor + 辅助头 + Critic |
| `train_opt_u008100.npz` / `.json` | 354.8 MiB | u = 8100 的精确 AdamW/PPG 优化器状态 |
| `libcrsim_v2.dll` | 5.1 MiB | 预编译 Windows 引擎（由本仓库源码编译） |
| `CR-Kata-v2_Apex18M_u8100_BT1975_EvalKit.zip` | 71.8 MiB | 自包含评估包（引擎、运行时、权重、文档） |
| `SHA256SUMS.txt` | 1 KB | 以上全部资产的 SHA-256 |

格式和校验值见 [weights/README.md](weights/README.md)。v1.0.0 的资产保持不变，仍可下载。

## 许可与致谢

* 代码以 [MIT 协议](LICENSE) 发布；`sim/` 下的模拟器移植自 crforge，仍按 Apache License 2.0 授权（见 [sim/NOTICE](sim/NOTICE) 和 [sim/LICENSE-APACHE-2.0](sim/LICENSE-APACHE-2.0)）。
* 感谢 [voonhous/crforge](https://github.com/voonhous/crforge) 提供参考模拟器。

**免责声明。** Clash Royale 由 Supercell Oy 开发发行，"Clash Royale"、"Supercell" 及相关名称是 Supercell Oy 的商标。本项目是独立的非商业研究项目，与 Supercell 无关联、未获其认可，也不与线上游戏交互。
