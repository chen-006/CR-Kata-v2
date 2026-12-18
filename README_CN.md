# CR-Kata-v2 · Apex-18M

**皇室战争（Clash Royale）纯零和自博弈强化学习。**
包含确定性 C++17 对战模拟器（带只用公开信息的 16 通道 EffectOracle）、面向 Cloud TPU v5e-4 的 JAX 训练套件，以及只依赖 PyTorch 的推理代码。

[English](README.md) · [架构与训练](docs/ARCHITECTURE_AND_TRAINING.md) ·
[观测 ABI（Schema 4.2）](docs/OBSERVER_ABI_4.md) · [Release v1.2.0](https://github.com/chen-006/CR-Kata-v2/releases/tag/v1.2.0) ·
[v1.1.0 训练状态](https://github.com/chen-006/CR-Kata-v2/releases/tag/v1.1.0) ·
[CR-BT512 统一评测](bt512/README_CN.md)

## 可选的前瞻搜索

**按时间搜索**请用 [`bt512/adaptive_bot.py`](bt512/adaptive_bot.py)。只需设置 `KATA_MS`，默认每步 250ms。它根据本机速度和剩余时间调整候选数和深度，最多推演五层。单局默认用独立进程计时，来不及完成下一层时保留已算好的动作。详见[接入示例、导出与实测](docs/ADAPTIVE_SEARCH.md)。

[三层搜索指南](docs/DEEP_SEARCH.md)介绍 64 和 128 次预算、完整 Apex 模式和轻量模式，以及如何核对每步耗时和实际评估数。可选的轻量网络从原策略的出招和公开价值头的预测学习。

按[搜索版接入指南](docs/SEARCH_CN.md)安装，或用 `python scripts/bench_search.py --device cpu --evals 8` 在依赖就绪后试跑。每步可以指定额外评估次数和毫秒预算。搜索器独立维护公开局面的副本，调用模拟器比较落点，并在对方八张牌都公开后预测应手。下方发布成绩属于原有策略。搜索实验的复核方法见[验证记录](docs/SEARCH_RESULTS.md)。

## 亮点

* **v1.2.0：512 局验证的冠军 `gate_sharp`，BT 1989.96。** 本次训练 8 个导出点的 FP64 权重平均（Checkpoint Soup），加上一个只用公开信息、经过校准的采样器（每步仍只做一次前向，199 行的 `runtime/apex18m_decision.py`）：437/512（85.35%），比同一权重配原版采样器高 +83.74 BT（配对检验 p = 0.00097），8 个对手各 64 局全部净胜。另附可直接替换的纯网络 `safe_crown`（`best_actor.npz`）。
* **从零训练，只看终局胜负。** 胜 +1、负 −1，没有奖励塑形，不用人类录像，也不做模仿学习。对手来自自博弈联赛，每局都换边配对。
* **1960 万参数 Actor（Apex-18M）。** 实体 Transformer + 左右镜像等变（Z2）的棋盘网格 + 规划器；一个 7 选 1 动作头 `[等待, 手牌0..3, 技能0..1]`，加一个按所选卡牌条件化的 576 格落点头。
* **只用公开信息的 EffectOracle。** 对每张手牌 × 576 个格子，引擎在可见局面上实打实模拟 60 tick（PhysGhost），输出 16 个效果通道。改动任何对手私有信息，智能体看到的输入 **0 bit** 变化。
* **快速模拟器。** 由 [crforge](https://github.com/voonhous/crforge) 移植的 C++17 引擎，多线程 VecEnv + 零拷贝 NumPy 绑定，`-Wall -Wextra -Werror` 编译。
* **训练便宜。** 一台 Spot TPU v5e-4，约 20 小时，约 8 亿帧。
* **训练状态全部公开（v1.1.0）。** `u = 8100` 的完整学习器都已发布：带公开信息价值头的 Actor、696 万参数的 Critic，以及精确的 AdamW/PPG 优化器状态。可以在推理时用价值头看实时胜率，也可以从 BT 1975.45 接着训练，或者专门训练针对它的 Exploiter。

## 成绩

Wave-3 考官面板：8 个固定对手，换边配对，卡牌与国王 11 级，不搜索。每局都核对过 0 故障、0 超时、0 非法动作。BT 为 Bradley–Terry 评分，Everlight（`first_light_cr`）固定 1500，与同一份 1,760 局校准一起拟合；95% 区间是按换边簇做 200 次 bootstrap。

面板分几段：**标准** 128 局（题簇 0–7，即以前版本报告的那一段，也是开发时用的那一段）、独立 **留出** 256 局（题簇 8–23），以及候选冻结 **之后** 再加的 128 局。**严格全新卡组** 256 局指双方整副牌都没在标准段出现过。每行单独拟合，各行有交集，不能相加或平均。

| 策略 | 对局 | 得分 | BT | SE | 95% 区间 |
|---|---|---:|---:|---:|---|
| **`gate_sharp`**（推荐） | 全部 512 | **437/512 · 85.35%** | **1989.96** | 32.75 | 1923.4 – 2054.2 |
| `gate_sharp` | 严格全新卡组 256 | 222/256 · 86.72% | 2015.49 | 41.64 | 1935.4 – 2115.0 |
| `gate_sharp` | 标准 + 留出 384 | 327/384 · 85.16% | 1991.96 | 35.74 | 1923.2 – 2072.1 |
| `safe_crown`（纯网络） | 标准 + 留出 384 | 316/384 · 82.29% | 1960.90 | 34.83 | 1890.4 – 2035.8 |
| `safe_crown` | 标准 128 | 112/128 · 87.50% | 2028.86 | 54.58 | 1923.2 – 2145.4 |
| 八站权重平均 + 原版采样器 | 全部 512 | 404/512 · 78.91% | 1906.22 | 30.27 | 1848.9 – 1968.6 |
| 八站权重平均 + 原版采样器 | 标准 128 | 111/128 · 86.72% | 2017.93 | 53.66 | 1921.5 – 2145.2 |
| `u = 8100`（v1.1.0） | 标准 128 | 108/128 · 84.38% | 1975.45 | 51.05 | 1871.5 – 2073.6 |

`gate_sharp` 全部 512 局逐对手战绩（胜–负，无平局）：

| 对手 | 胜–负 | 对手 | 胜–负 |
|---|---:|---|---:|
| cr_bench_master_m169 | 64–0 | buttercup | 62–2 |
| first_light_cr | 60–4 | cr_bench_moonlight | 59–5 |
| royale_fish_b_v275 | 57–7 | cr_rl_public_ppo_724m | 50–14 |
| kata_r3_102m_u2300 | 44–20 | golemsmash_latest | 41–23 |

**同题配对增益**，对照为八站权重平均配原版采样器（与 `enhanced_actor.npz` 同一份权重）：

| 策略 | 对局 | 净分 | 得分率增益（95% 配对区间） | 双侧 p | BT 差 |
|---|---|---:|---|---:|---:|
| `gate_sharp` | 全部 512 | +33 | +6.45 个百分点 [+2.93, +9.96] | 0.00097 | **+83.74** |
| `gate_sharp` | 留出 256 | +22 | +8.59 个百分点 [+3.91, +13.28] | 0.0015 | +116.32 |
| `gate_sharp` | 严格全新卡组 256 | +20 | +7.81 个百分点 [+3.12, +12.50] | 0.0033 | +111.72 |
| `safe_crown` | 标准 + 留出 384 | +9 | +2.34 个百分点 [−1.82, +6.51] | 0.34 | +40.52（未达显著） |

读这些数字时请注意：

* `gate_sharp` 在标准 128 局比纯权重平均少 2 分，在所有新题上都更强，所以它的增益不是开发题造成的假象。`safe_crown` 是本轮在面板上最强的纯网络，但相对权重平均的提升仍在抽样误差内，384 局里对 `golemsmash_latest` 是 21–27。
* 标准 128 局会高估所有策略：权重平均在那里的 2017.93，到 256 局留出只剩 1871.65。比较模型请看同一批题，不要跨段比。
* 这是离线固定的 11 级面板。换卡组、加在线时限或换更强的对手都可能改变结论。计时型考官（如 Master）同种子重跑也可能出招不同。

逐局、逐簇和配对记录见 [weights/evidence/](weights/evidence/)；`u = 8100` 的记录见 [weights/RESULTS_u8100.json](weights/RESULTS_u8100.json)。对手机器人不在本仓库里。

## 目录

```
sim/        C++17 模拟器、C ABI、Schema 4.2 观测、EffectOracle、构建脚本、
            零拷贝 Python VecEnv（crsim_vecenv_v2.py）、游戏数据表（CRTB）
train_v2/   sim/ 和 train_cr/ 共用的冻结 schema 与契约
train_cr/   JAX 自博弈训练：模型、Critic、PPO/PPG、GAE、联赛、采样、断点
runtime/    独立 PyTorch Actor、gate_sharp 公开采样器、单局绑定（不需要 JAX）
weights/    权重清单、decision.json 和评测记录；二进制从 Release 下载
ops/        Cloud TPU v5e-4 启动器（云端标识全部是参数）
scripts/    CPU 测试与冒烟启动器、静态隔离审计、FP64 权重平均（make_soup.py）
docs/       架构说明、观测 ABI、接口契约
bt512/      CR-BT512 统一评测：说明、下载脚本、校验值、第三方声明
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

**2. 下载权重**（v1.2.0，两个网络合计约 151 MiB）：

```sh
gh release download v1.2.0 -R chen-006/CR-Kata-v2 -D weights \
   -p enhanced_actor.npz -p best_actor.npz -p static_tab_v4.npy -p card_desc_v4.npy
# 或者
for f in enhanced_actor.npz best_actor.npz static_tab_v4.npy card_desc_v4.npy; do
  curl -fL -o weights/$f https://github.com/chen-006/CR-Kata-v2/releases/download/v1.2.0/$f
done
```

JSON 清单和 `weights/decision.json` 已经在仓库里。v1.1.0 的 `actor_u008100.npz` 及其价值头仍从 [v1.1.0](https://github.com/chen-006/CR-Kata-v2/releases/tag/v1.1.0) 下载（见[公开价值头](#公开价值头value-head推理)）。想一次拿齐（含引擎）就下 `CR-Kata-v2_Apex18M_v1.2.0_BT1990_EvalKit.zip`。

**3. 验证。**

```sh
python -I -B runtime/apex18m_torch.py --self-test --device cpu --actor weights/enhanced_actor.npz
python -I -B runtime/crsim_v4_min.py --verify --device cpu --decision weights/decision.json  # gate_sharp
python -I -B runtime/crsim_v4_min.py --verify --device cpu --actor weights/best_actor.npz    # safe_crown
```

`--verify` 打一局 600 tick（速猪对自闭桶），对两席各克隆一次对局、改动对手全部私有字段，要求观测包、EffectOracle 和策略 logits 逐位相同；加 `--decision` 时 gate_sharp 选出的动作也必须相同。`decision.json` 配上它指定之外的任何权重都会被拒绝。不带 `--actor` 和 `--decision` 时，行为与 v1.1.0 完全一样，检查 `actor_u008100.npz`。

**4. 用 `gate_sharp` 接入一席。** 在仓库根目录运行：

```python
import json
from runtime.crsim_v4_min import HOG, BAIT, CrSimV4Engine, CrSimV4Battle
from runtime.apex18m_torch import Apex18MActor, init_seat_rng
from runtime.apex18m_decision import Settings, sample_action
meta = json.load(open("weights/decision.json"))
actor = "weights/" + meta["actor"]                       # enhanced_actor.npz，不能换成 best_actor.npz
bot, policy, rng = Apex18MActor(actor, device="cpu"), Settings(**meta["settings"]), init_seat_rng(8100, 0)
with CrSimV4Engine(actor) as e, CrSimV4Battle(e) as b:
    b.init_paired_deck(8100, e.deck_from_names(HOG), e.deck_from_names(BAIT))
    packed, oracle, fault = b.extract_obs_v4_public(0)
    if fault: raise RuntimeError(fault)
    slot, tile, rng = sample_action(bot, packed, oracle, rng, policy)
    if not b.submit_action(0, slot, tile)[0]: raise RuntimeError("action refused")
    b.step(5)
```

用纯网络时改成 `bot = Apex18MActor("weights/best_actor.npz")` 和 `slot, tile, rng = bot.sample_action(packed, oracle, rng_state=rng)`（原版温度 `STANDARD = (1.0, 0.5, 0.5)`）。

* 席位 0 为蓝方、1 为红方。每局每席只初始化一次 RNG，之后传回上次返回的 `rng`。每次决策：先取齐两席观测，再各自提交动作，最后统一推进 5 tick（0.25 秒）。完整循环见 [`runtime/crsim_v4_min.py`](runtime/crsim_v4_min.py)。
* `slot = 0` 等待，1–4 出手牌，5–6 放技能。`tile = y * 18 + x`，用自己视角的坐标（红方已经翻转好）。
* 卡组是 8 个不重复的基础卡名，拼写以 [`runtime/card_vocab_v4.json`](runtime/card_vocab_v4.json) 为准。卡牌和国王默认 11 级。
* 输入是 `uint32[3712]` 和 `uint32[4, 576, 4]`，一定要检查 `fault`。不要把对局句柄或对手的观测交给策略。`apex18m_decision.py` 的 `sample_action` 会拒绝填了私有字段或预测配置不对的观测包。

## gate_sharp 怎么做决定

`runtime/apex18m_decision.py` 只依赖 NumPy 和 PyTorch，只读本席公开观测、公开 EffectOracle 和 Actor 的 logits。每次决策：

1. **出手还是等待。** 记 `L` 为合法非等待选项 logits 的 log-sum-exp 减去等待 logit，`m` 为己方圣水，出手的 log-odds 改成 `2.3 · (L + 1.8) − 1.8 + clip((m − 9.2) / 0.7, 0, 1)`：有把握时更果断，犹豫时更安静，圣水快满时推一把。
2. **出哪张、放哪。** 条件选牌温度 0.28，普通牌落点温度 0.20，法术落点 0.25。各选项之间的先后顺序仍完全由网络决定。
3. **公开法术收尾。** 在常规时间末段、加时或面对国王塔时，如果某张法术在 EffectOracle 里预测的塔伤足以打掉目标塔剩余血量（也计入在途伤害，加时还考虑两张买得起的法术连击），就直接施放。预测按 500/32 HP 量化，是预报而不是必杀。

这些都写在 [`weights/decision.json`](weights/decision.json) 的 `Settings` 里（规范配置码 `z5gBM_wAAHAAUABkAAABkAAAAAADIAA`）。每席有独立的 SplitMix64 随机流，每次决策推进一次。RTX 4060 Laptop GPU 上，有合法出牌的决策平均 9.71 ms。

## 公开价值头（Value Head）推理

Actor 训练时在自己的主干上带了一个辅助价值头。它读的输入和策略完全一样，只有本席的公开观测，所以可以当作公平的实时胜负估计。价值头属于 v1.1.0 的 `u = 8100`（BT 1975.45），不在 `enhanced_actor.npz` 或 `best_actor.npz` 里：

```sh
gh release download v1.1.0 -R chen-006/CR-Kata-v2 -D weights -p actor_u008100.npz -p aux_heads_u008100.npz
```

`u = 8100` 附近训练批次上的解释方差：`actor_val_ev ≈ 0.87`（u = 8051–8100 的均值；双席训练 Critic 约 0.95）。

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

### 权重平均（Checkpoint Soup）

`scripts/make_soup.py` 把多个兼容的 `cr_clean_7way_v1` Actor 按 FP64 平均（可加权），再用 `train_cr.export.export_actor` 导出并回读校验。把本次训练的 8 个导出点 `u = 7500, 8100, 8400, 8700, 9000, 9600, 9900, 10144` 等权平均，可以逐字节复现 `enhanced_actor.npz`（`npz_sha256 481a3f3a…6adfb64`）：

```sh
python -I -B scripts/make_soup.py --out runs/soup/actor_soup.npz --update 99002 \
    actor_u007500.npz actor_u008100.npz actor_u008400.npz actor_u008700.npz \
    actor_u009000.npz actor_u009600.npz actor_u009900.npz actor_u010144.npz
```

这 8 个导出点里只有 `actor_u008100` 公开。只对同一次训练的检查点做平均才有意义。细节见 [docs/ARCHITECTURE_AND_TRAINING.md](docs/ARCHITECTURE_AND_TRAINING.md#9-v120-checkpoint-soup-and-public-decision-calibration)。

## 公平性与防泄露

* Actor 只看到自己这一席的公开观测和公开 EffectOracle；对手的手牌、队列、圣水、随机数和待执行指令从结构上就不进入输入。
* `runtime/crsim_v4_min.py --verify` 在克隆出的对局上改动对手的全部私有字段，断言两份输出逐位相同，策略 logits、公开价值头 logits 也逐位相同；加 `--decision` 时 gate_sharp 选出的动作也相同。
* `gate_sharp` 不搜索、不建对手模型：每次决策一次前向加公开信息上的算术。v1.2.0 评测另对每个策略在两席抽了 112 个局面做同样的检查，观测包、logits、动作的差异都是 0（`weights/evidence/privacy_latency.json`）。
* `scripts/isolation_audit.py` 静态检查训练代码只导入标准库、NumPy、JAX 和本仓库自己的模块。

## 用统一评测测自己的 bot：CR-BT512 Wave-3 v1

v1.2.0 成绩背后的 512 局评测已作为冻结的自包含评测包发布（引擎、八名考官、1760 局校准样本、原始战报，993 MiB），见 Release [`bt512-wave3-v1`](https://github.com/chen-006/CR-Kata-v2/releases/tag/bt512-wave3-v1)。`benchmark.py check` 用 CPU 几秒内复算归档对局（BT512 1989.96，437/512）；`replay --bot my_bot.py` 可为任意 Python bot 打满 512 局。安装、bot 接口、固定规则、校验值和第三方许可（含 **Buttercup by B)** 署名）见 [bt512/README_CN.md](bt512/README_CN.md)。

## Release 资产（v1.2.0）

| 文件 | 大小 | 用途 |
|---|---:|---|
| `enhanced_actor.npz` / `.json` | 75.3 MiB | `gate_sharp` 用的网络：8 个导出点（u = 7500 … 10144）的 FP64 平均 |
| `decision.json` | 436 B | `gate_sharp` 采样器设置，按 SHA-256 绑定 `enhanced_actor.npz` |
| `best_actor.npz` / `.json` | 75.3 MiB | `safe_crown` 纯网络，配未改动的原版采样器 |
| `static_tab_v4.npy`、`card_desc_v4.npy` | 561 KiB | Actor 用的卡牌与实体静态表 |
| `libcrsim_v2.dll` | 5.1 MiB | 预编译 Windows 引擎（由本仓库源码编译，与 v1.1.0 相同） |
| `CR-Kata-v2_Apex18M_v1.2.0_BT1990_EvalKit.zip` | 141.2 MiB | 自包含评估包（引擎、运行时、两个网络、证据、文档） |
| `SHA256SUMS.txt` | 1 KB | 以上全部资产的 SHA-256 |

可续训的 `u = 8100` 训练状态和公开价值头仍在 [v1.1.0](https://github.com/chen-006/CR-Kata-v2/releases/tag/v1.1.0)（`actor_u008100`、`aux_heads_u008100`、`train_bundle_u008100`、`train_opt_u008100`）。价值头只配 `actor_u008100.npz`，不要和 `enhanced_actor.npz` 或 `best_actor.npz` 混用。格式和校验值见 [weights/README.md](weights/README.md)。v1.0.0、v1.1.0 的资产保持不变。

## 许可与致谢

* 代码以 [MIT 协议](LICENSE) 发布；`sim/` 下的模拟器移植自 crforge，仍按 Apache License 2.0 授权（见 [sim/NOTICE](sim/NOTICE) 和 [sim/LICENSE-APACHE-2.0](sim/LICENSE-APACHE-2.0)）。
* CR-BT512 评测包按各自许可再分发第三方考官 bot，清单见 [bt512/THIRD_PARTY_NOTICES.md](bt512/THIRD_PARTY_NOTICES.md)；考官之一为 **Buttercup by B)**。
* 感谢 [voonhous/crforge](https://github.com/voonhous/crforge) 提供参考模拟器。

**免责声明。** Clash Royale 由 Supercell Oy 开发发行，"Clash Royale"、"Supercell" 及相关名称是 Supercell Oy 的商标。本项目是独立的非商业研究项目，与 Supercell 无关联、未获其认可，也不与线上游戏交互。
