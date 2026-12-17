# CR-Kata-v2 · Apex-18M

**皇室战争（Clash Royale）纯零和自博弈强化学习。**
包含确定性 C++17 对战模拟器（带只用公开信息的 16 通道 EffectOracle）、面向 Cloud TPU v5e-4 的 JAX 训练套件，以及只依赖 PyTorch 的推理代码。

[English](README.md) · [架构与训练](docs/ARCHITECTURE_AND_TRAINING.md) ·
[观测 ABI（Schema 4.2）](docs/OBSERVER_ABI_4.md) · [Release v1.0.0](https://github.com/chen-006/CR-Kata-v2/releases/tag/v1.0.0)

## 亮点

* **从零训练，只看终局胜负。** 胜 +1、负 −1，没有奖励塑形，不用人类录像，也不做模仿学习。对手来自自博弈联赛，每局都换边配对。
* **1960 万参数 Actor（Apex-18M）。** 实体 Transformer + 左右镜像等变（Z2）的棋盘网格 + 规划器；一个 7 选 1 动作头 `[等待, 手牌0..3, 技能0..1]`，加一个按所选卡牌条件化的 576 格落点头。
* **只用公开信息的 EffectOracle。** 对每张手牌 × 576 个格子，引擎在可见局面上实打实模拟 60 tick（PhysGhost），输出 16 个效果通道。改动任何对手私有信息，智能体看到的输入 **0 bit** 变化。
* **快速模拟器。** 由 [crforge](https://github.com/voonhous/crforge) 移植的 C++17 引擎，多线程 VecEnv + 零拷贝 NumPy 绑定，`-Wall -Wextra -Werror` 编译。
* **训练便宜。** 一台 Spot TPU v5e-4，约 20 小时，约 8 亿帧。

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

**2. 下载权重**（约 76 MiB）：

```sh
gh release download v1.0.0 -R chen-006/CR-Kata-v2 -D weights \
   -p actor_u008100.npz -p static_tab_v4.npy -p card_desc_v4.npy
# 或者
for f in actor_u008100.npz static_tab_v4.npy card_desc_v4.npy; do
  curl -L -o weights/$f https://github.com/chen-006/CR-Kata-v2/releases/download/v1.0.0/$f
done
```

**3. 验证。**

```sh
python -I -B runtime/apex18m_torch.py --self-test --device cpu   # 校验哈希 + 跑一次前向
python -I -B runtime/crsim_v4_min.py --verify --device cpu       # 600 tick 实战 + 0 bit 泄露检查
```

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

## 训练（`train_cr/`）

安装 `pip install -r requirements-train.txt`（TPU 机器上用 `jax[tpu]==0.6.2`）。

**CPU 测试与冒烟**（模拟 4 个设备、不用 GPU，4 核整套约 5–10 分钟）：

```sh
python scripts/cpu_launch.py -- -m unittest discover -s train_cr/tests -t . -v
python scripts/cpu_launch.py -- -m train_cr.run --run-dir runs/smoke --profile cpu_smoke \
    --cpu-test --warmup-wait --ticks 4 --macro-ticks 2 --updates 2
```

测试覆盖：圣水先验与评测温度、Actor 左右镜像 0-ULP 等变、Critic 反对称、联合 PPO 与终局 GAE、6 个生产 TPU 内核的 XLA HLO 审计、4 设备端到端训练 → 断点续训逐位一致 → 校验、PPO/Critic 遇 NaN 与 KL 尖峰回滚、1960 万全尺寸训练 + 封存导出。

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

## 公平性与防泄露

* Actor 只看到自己这一席的公开观测和公开 EffectOracle；对手的手牌、队列、圣水、随机数和待执行指令从结构上就不进入输入。
* `runtime/crsim_v4_min.py --verify` 在克隆出的对局上改动对手的全部私有字段，断言两份输出逐位相同。
* `scripts/isolation_audit.py` 静态检查训练代码只导入标准库、NumPy、JAX 和本仓库自己的模块。

## Release 资产（v1.0.0）

| 文件 | 用途 |
|---|---|
| `actor_u008100.npz` / `.json` | Actor 权重和清单（固定 SHA-256） |
| `static_tab_v4.npy`、`card_desc_v4.npy` | Actor 用的卡牌与实体静态表 |
| `libcrsim_v2.dll` | 预编译 Windows 引擎（由本仓库源码编译） |
| `CR-Kata-v2_Apex18M_u8100_BT1975_EvalKit.zip` | 自包含评估包（引擎、运行时、权重、文档） |

## 许可与致谢

* 代码以 [MIT 协议](LICENSE) 发布；`sim/` 下的模拟器移植自 crforge，仍按 Apache License 2.0 授权（见 [sim/NOTICE](sim/NOTICE) 和 [sim/LICENSE-APACHE-2.0](sim/LICENSE-APACHE-2.0)）。
* 感谢 [voonhous/crforge](https://github.com/voonhous/crforge) 提供参考模拟器。

**免责声明。** Clash Royale 由 Supercell Oy 开发发行，"Clash Royale"、"Supercell" 及相关名称是 Supercell Oy 的商标。本项目是独立的非商业研究项目，与 Supercell 无关联、未获其认可，也不与线上游戏交互。
