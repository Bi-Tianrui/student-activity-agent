# 大学生活动建议智能体

智能数据分析期末综合性作业。系统根据问卷估计白天状态，查询天气，再给出今晚可以执行的活动安排。期末报告见 `期末报告.pdf`。组号、成员信息和演示视频待补。

## 一键运行

需要 Python 3.11 或更新版本。第一次运行会创建 `.venv`、安装依赖，并在缺少数据和模型时自动下载、清洗和训练。

```bash
cp .env.example .env      # 只需填写 DeepSeek 密钥
chmod +x run.sh
./run.sh
```

浏览器会打开 `http://127.0.0.1:8765/`，只有本机能访问。其他命令：

```bash
./run.sh setup     # 只安装环境和准备数据、模型
./run.sh test      # 离线程序测试，不需要密钥
./run.sh train     # 重新清洗并训练
./run.sh predict   # 用测试集第一行做一次预测
./run.sh chat      # 命令行对话
./run.sh web       # 网页对话
```

随机种子固定为 42。`.env` 只留在本机，不要提交，也不要放进压缩包。

## 环境

如果不用一键脚本，也可以手动安装：

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## 复现步骤

```bash
.venv/bin/python scripts/download_data.py
.venv/bin/python src/prepare_data.py
.venv/bin/python src/train_model.py
.venv/bin/python scripts/predict_one.py
```

下载脚本只取公开样例，2717 人。完整 35197 人版本不用于本作业。

## 运行智能体

```bash
cp .env.example .env      # 只需填写 DeepSeek 密钥
.venv/bin/python scripts/chat.py
```

想在网页里对话，并在旁边看到工具调用、模型判断和天气：

```bash
.venv/bin/python scripts/web.py
```

浏览器会打开 `http://127.0.0.1:8765/`，只有本机能访问。打开后先填一张短问卷：上床和起床时间、实际睡着几小时、睡眠质量、夜里是否不安稳、入睡用时、每天久坐和城市。近一周运动、身高体重和助眠药可以不填。填完后可以随意聊，说心情、烦心事或想做的事都行；没说空闲时间时，按活动通常的时长安排。问卷答案由程序直接交给模型，不经过大模型改写。

默认使用 DeepSeek 的 `deepseek-flash`，关闭思考模式。换平台时改 `.env` 里的地址和模型名，并删掉 `LLM_THINKING`。`LLM_TEMPERATURE` 默认 0.7，聊天更自然；做正式评测时设为 0，结果更稳定。

程序测试不需要密钥和网络：

```bash
.venv/bin/python -m unittest tests.test_agent
```

这些测试用写好的假回复代替大模型，只检查程序本身，不代表真实大模型的表现。当前 35 项通过。

## 对照测试

比较纯提示词、完整智能体、去掉自建模型三个版本，需要密钥和网络：

```bash
.venv/bin/python scripts/evaluate.py model     # 神经网络与简单做法对照，会把测试集 384 人的 11 项数值发给 DeepSeek
.venv/bin/python scripts/evaluate.py dialogs   # 14 项任务各跑 3 遍，会覆盖 results/eval/dialogs.json
.venv/bin/python scripts/evaluate.py judge     # DeepSeek 盲评
.venv/bin/python scripts/evaluate.py export    # 生成图和 全部对话.md
.venv/bin/python scripts/evaluate_long.py      # 10 段长对话，会覆盖 results/eval/dialogs_long.json
```

当前保存的 14 项任务是 2026年12月23日 18:09 这一轮，纯提示词已写入真实天气：纯提示词 36/42，完整智能体 41/42，去掉自建模型 40/42。完整智能体工具选择 39/39，每轮平均 3.57 秒。

当前保存的 10 段长对话是 2026年12月23日 19:59 这一轮：三个版本都是 40/40 轮有回复。完整智能体备用句 2 轮，每轮平均 2.65 秒。完整回复见 `长对话完整交互.pdf`。

更早一轮没有把天气写入纯提示词时，纯提示词 35/42，完整智能体 42/42。那一轮的 DeepSeek 盲评 144 次里，纯提示词 88 次被选为最好，完整智能体 32 次。真人盲评还没有做。`智能体对照测试报告.pdf` 写的是更早那一轮，期末数字以 `期末报告.pdf` 和当前 `results/eval/dialogs.json` 为准。

## 工具

智能体有五个工具，都在 `src/agent/tools.py` 的白名单里：

- `estimate_daytime_state`：自建神经网络，估计白天状态
- `get_weather`：外部工具，查询 Open-Meteo 天气
- `plan_activity`：模型结果、用户感受和上次反馈决定强度，活动本身决定时长，天气决定室内外，心情、目的和同伴决定优先推荐什么。各项活动的常见时长由我们设定，写在 `src/agent/rules.py`
- `record_feedback`：保存用户反馈
- `lookup_knowledge`：检索本地知识库。条目在 `data/knowledge.json`，每条只保留结论、适用人群和出处。程序也会按用户原话自动检索相关条目，交给大模型。这些条目是一般参考，今晚安排仍以用户感受、可用时间和活动规则为准。回复里若出现指南数字，必须能对上这些条目。一周活动量不能直接改今晚这一次的时长。失眠共识只用于已诊断的失眠障碍。

工具日志在 `logs/`，建议和反馈的记忆在 `memory/`，都只留在本机。提交用的日志样例在 `日志样例.jsonl`。

## 当前模型

- 任务：根据睡眠成分分、近一周活动和 BMI，预测日间功能障碍 0–3
- 清洗后样本：2559 人
- 结构：11 → 32 → 16 → 4 的多层感知机
- 测试集准确率：0.4531
- 测试集宏平均 F1：0.4153
- 预测与真实档位相差不超过 1 的比例：0.8880（永远猜第 1 档也是 0.8880，这个数不能说明模型水平）
- 二次加权 Kappa：0.460，逻辑回归 0.495，DeepSeek 直接判断 0.160
- 多数类基线准确率：0.3255
- 逻辑回归基线准确率：0.4635

模型和标准化参数在 `models/`，指标和图在 `results/`。

## 放到 GitHub 时不要带上的内容

`.gitignore` 已经排除这些本地文件：`.env`、`.venv/`、`logs/` 里的日常日志、`memory/`、LaTeX 中间文件。仓库里保留公开样例数据、训练好的模型、测试结果和报告 PDF。日志样例在 `日志样例.jsonl` 和 `logs/样例.jsonl`。

数据许可见 `data/README.md`，为 CC BY-NC 4.0。完整 35197 人版本不在本仓库中。

## 目录

- `run.sh`：一键安装、测试和启动
- `data/`：原始样本、清洗结果、数据说明和知识库 `knowledge.json`
- `src/`：清洗、训练和预测
- `src/agent/`：智能体
- `tests/`：程序测试
- `scripts/`：下载数据、单条预测、命令行对话、网页对话和评测
- `web/`：网页界面
- `models/`：训练好的网络
- `results/`：测试指标、混淆矩阵、训练曲线和逐人预测对照表 `test_predictions.csv`；`results/eval/` 是对照测试记录
- `期末报告.pdf`：期末报告
- `测试任务清单.md`：14 项任务和 10 段长对话
- `演示脚本.md`：3 到 5 分钟演示步骤
- `分工声明.md`：组员信息待补
