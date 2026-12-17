# CR-BT512 · Wave-3 v1 统一评测

[English](README.md)

在 crsim 引擎上横向比较皇室战争 bot 的冻结评测包，自带引擎、八名考官、1760 局校准样本和已发布结果背后的原始战报。一条命令即可复算归档对局；也能为本仓库冠军或**你自己的 bot** 重打全部 512 局。

| | |
|---|---|
| 下载 | Release [`bt512-wave3-v1`](https://github.com/chen-006/CR-Kata-v2/releases/tag/bt512-wave3-v1) 中的 [`CR-BT512-Wave3-v1.zip`](https://github.com/chen-006/CR-Kata-v2/releases/download/bt512-wave3-v1/CR-BT512-Wave3-v1.zip)（993 MiB） |
| 压缩包 SHA-256 | `362f82a9a7e2c0e59bb1dec90acaf0aa51acc3d61ee0b874a79f8ee95ee5fe2b`（[文件](CR-BT512-Wave3-v1.zip.sha256)） |
| 包内校验值 | [`PACKAGE_SHA256SUMS.txt`](PACKAGE_SHA256SUMS.txt)，378 个文件，与包内 `SHA256SUMS.txt` 相同 |
| 参考结果 | `gate_sharp`（v1.2.0）：**BT 1989.96 ± 32.75，437/512**（[`reference_result.json`](reference_result.json)） |
| 第三方材料 | [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)，含 **Buttercup by B)** 署名 |

报告成绩时请写明 **Wave-3 BT512 v1、BT ± SE、得分 / 512、对八名考官各自的胜平负、候选文件的 SHA-256**，并保留 `runs/` 下的原始战报。SE 是拟合标准误，不能当作重跑误差容限。

## 获取

```powershell
$env:HTTPS_PROXY = 'http://127.0.0.1:10809'      # 需要代理时才设，按本机配置调整
python bt512/fetch_bt512.py D:\bench              # 下载、校验压缩包、解压、校验 378 个文件
```

也可以自己从 Release 页下载，解压到 `D:\CR-BT512` 这样的**普通短路径**，再用 `benchmark.py check` 校验。**不要解压到 `%TEMP%` 下**：实测那里的杀软或权限会拦住包内的 `master_m169.exe`（`WinError 5` / `Permission denied`），同样的文件放在普通目录正常。

## 环境（Windows x64）

64 位 Python 3.12（实测 3.12.10）、微软 VC++ x64 运行库；`smoke`、`replay` 另需支持 BF16 的 NVIDIA GPU 和支持 CUDA 13.0 的驱动。Python 依赖不随包提供：

```powershell
cd D:\bench\CR-BT512
py -3.12 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
& $py -m pip install torch==2.14.1+cu130 --index-url https://download.pytorch.org/whl/cu130
```

## 命令

只用顶层 `benchmark.py`，它每次先校验 378 个文件。每次只开一个评测进程。

| 命令 | 设备 | 作用 |
|---|---|---|
| `benchmark.py check` | CPU，约 15 秒 | 校验文件、赛程、候选与考官标识、逐组战报和校准库，重新拟合并与归档结果比对。输出 `BT512 1989.96`，写 `runs/reference.json`。不打比赛。 |
| `benchmark.py smoke [--bot F]` | GPU | 与每名考官打一个换边对（共 16 局），只检验环境，不出 BT。`--only ID ...` 限定考官。 |
| `benchmark.py replay [--bot F] --out DIR` | GPU | 打满 512 局并评分。`gate_sharp` 在 RTX 4060 Laptop 8GB 上对局耗时合计约 47 分钟，另有加载开销。 |
| `benchmark.py score [--bot F] --out DIR` | CPU | 重算已有的完整输出，候选参数须与 `replay` 一致。 |

`replay` 中断后用原命令续跑，会复用通过回执校验的完整组；重打请换空目录。固定赛程和种子不能消除所有硬件、驱动和浮点差异，只对同一批战报要求分数一致。

## 接入自己的 bot

把 [`example_bot.py`](example_bot.py) 复制到包外修改。每局新建一个 `Bot`：

* `reset(*, side, deck, seed)`：随机性一律用这里给的局内 `seed`。
* `act(words, effects, tick, names, legal, tiles)`：公开观测 V4（`words`、`effects`）、当前 `tick`、四张手牌名 `names`、6 个选项的 `legal` 和落点掩码 `tiles`。返回 `None` 表示等待，或返回 `(i, t)`：`i` 为 0–3 时是手牌物理槽，`t = y*18 + x` 且须满足 `tiles[i, t]`；`i` 为 4 或 5 时是技能，`t` 必须为 0。始终先查 `legal[i]`。详见 [`adapter.py`](adapter.py) 和包内 `clash-royale/sim/OBSERVER_ABI_4.md`。

```powershell
Copy-Item example_bot.py ..\my_bot.py
& $py benchmark.py smoke  --bot ..\my_bot.py
& $py benchmark.py replay --bot ..\my_bot.py --out runs/mine
& $py benchmark.py score  --bot ..\my_bot.py --out runs/mine
```

`result.json` 含总分、每名考官明细、行为统计和分组摘要。`--actor X.npz`（配同名 `X.json`，`cr_clean_7way_v1` 格式）按纯网模式评测；不加 `--bot`、`--actor` 才是 `gate_sharp` 的完整决策逻辑。不要把增强权重的结果当纯网成绩。

候选须知：bot 在评测**进程内**运行，只运行可信代码；不得读对手文件、裁判私有状态或战报。权重或依赖有变动必须换输出目录，并自行记录其哈希。

## 固定规则

* crsim 17.456.261210，公开观测 V4，每 5 tick 决策一次，最多 7200 tick，预测窗口 60，`idle_mode` 1，无在线时间限制。
* 16 套牌；八名考官各 64 局，每组 16 局换边配对。先用簇 0–23，再取 24、25、26、27、28、29、30、41。最后八簇的两副牌都没出现在开发段 0–7，但完整 512 局含开发段，**不能**当全盲留出。128 局或 384 局快测成绩不是 BT512。
* 故障、非法动作、缺局、重复或种子不符，一律不能出正式分。
* 512 局与冻结的 1760 局校准样本联合拟合 Bradley–Terry（胜 1、平 0.5、负 0），锚定 FirstLight CR（Everlight）= 1500。原实现在 `labkit/eval/bt_pool.py`；赛程与适配器在 `clash-royale/arena/kata_v2_eval`；追加赛与历史证据在 `clash-royale/review_tmp/sprint3h_gpt63`。保留原目录结构，脚本按相对路径寻址。
* 考官：Buttercup by B)、Everlight（FirstLight CR）、RoyaleFish B v275、Moonlight、Master m169、PPO 724M（cr-rl-public）、Kata R3 102M u2300、GolemSmash latest。`eval_roster/manifest.json` 里的其他历史条目不参与 BT512。
* **仅作离线评测**，切勿把考官的代码、模型或战报混入训练或自博弈数据。

## 参考结果（`gate_sharp`，由 `check` 复算）

| 考官 | 胜-平-负 | 考官 | 胜-平-负 |
|---|---:|---|---:|
| Buttercup by B) | 62-0-2 | Master m169 | 64-0-0 |
| Everlight（FirstLight CR） | 60-0-4 | PPO 724M | 50-0-14 |
| RoyaleFish B v275 | 57-0-7 | Kata R3 u2300 | 44-0-20 |
| Moonlight | 59-0-5 | GolemSmash latest | 41-0-23 |

BT512 1989.96，SE 32.75，95% 区间 1923.4 – 2054.2，437/512，故障、超时、非法动作均为 0。发布包上八名考官都做过换边实测；本次发布没有完整重打 512 局。
