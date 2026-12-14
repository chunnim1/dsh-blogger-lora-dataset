# dsh-blogger-lora-dataset

一个 [DeepSeek Harness](https://github.com/deepseek-ai/dsh) 的 bundle 插件，内置 **blogger-lora-dataset** skill：只读取博主主页（微博、小红书、X/Twitter、Facebook 等）上的**推文文字**（不下载图片/视频/音频），由 AI 撰写对话并生成不少于 **100 轮**的 LoRA 微调对话数据集（OpenAI `messages` JSONL）。

## 安装

在 DSH 插件市场（dsh-market）搜索 `dsh-blogger-lora-dataset` 安装，或手动：

```bash
dsh plugin install github:chunnim1/dsh-blogger-lora-dataset
```

安装后 DSH 自动加载 `skills/blogger-lora-dataset/SKILL.md`。在对话里点击该 skill，或输入 `/blogger-lora-dataset 把 <主页链接> 做成 LoRA 训练数据集` 即可。

## 功能

- `scripts/lora_dataset.py`（纯标准库）：
  - `prepare`：过滤空文本/转推/重复，生成 `posts.jsonl`、`posts.md`、`meta.json`
  - `build`：合并 AI 撰写的 `pairs.json`，不足 100 轮时用模板补齐，按来源组划分 train/val，输出 `dataset.jsonl`、`train.jsonl`、`val.jsonl`、`system_prompt.txt`、`groups.json`、`report.json/md`
  - `validate` / `stats`：校验 role 合法、user/assistant 交替、非空、轮数 ≥100
- 可选 `--persona <blogger-persona 生成的角色卡.json>` 把角色卡写进 system prompt。
- 只读文字：**不下载媒体、不做语音识别**。

## 数据格式

每行一条 `{"messages":[{"role":"system","content":"..."},{"role":"user","content":"..."},{"role":"assistant","content":"..."}]}`；**1 轮 = 1 条 assistant 回复**；数据集 ≥100 轮。

## 使用前提

- Python 3.9+（标准库即可，无需 pip）
- X 抓取复用 `blogger-persona` 技能的 `scripts/x_scrape.py`（Firefox 登录态 + selenium）；其他平台用 ego 浏览器采集文字后写成 `{id,text,time,link,...}` 的 JSON/JSONL。

## 用法

```powershell
python "<技能基目录>\scripts\lora_dataset.py" prepare --input "<tweets.json>" --out "<work>\dataset"
python "<技能基目录>\scripts\lora_dataset.py" build --posts "<work>\dataset\posts.jsonl" --out "<work>\dataset" --pairs "<work>\dataset\pairs.json" --min-rounds 100
python "<技能基目录>\scripts\lora_dataset.py" validate --dataset "<work>\dataset\dataset.jsonl" --min-rounds 100
```

详细规则见 [skills/blogger-lora-dataset/SKILL.md](skills/blogger-lora-dataset/SKILL.md)。

## License

MIT
