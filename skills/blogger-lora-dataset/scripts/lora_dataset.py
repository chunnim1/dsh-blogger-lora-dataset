#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build a LoRA-ready dialogue dataset from a blogger's post texts.

Subcommands:
  prepare  normalize scraped posts (tweets.json / posts.json) -> posts.jsonl
  build    merge authored pairs + auto-fill, validate, split, write dataset JSONL
  validate validate a dataset JSONL (roles/alternation/duplicates/round count)
  stats    print dataset statistics

Only the Python standard library is required.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

VALID_ROLES = {"system", "user", "assistant"}

ZH_TEMPLATES = [
    "用你平时的语气说说这件事。",
    "最近有什么想分享的？",
    "跟粉丝聊聊你最近关注的事吧。",
    "用你的风格表达一下。",
    "说说你现在的想法。",
    "如果要发一条动态，你会怎么写？",
    "用你平常说话的方式讲两句。",
    "今天想跟大家说点什么？",
    "聊聊这个话题，用你自己的口吻。",
    "随便说点什么，保持你一贯的语气。",
]

EN_TEMPLATES = [
    "Share something in your own voice.",
    "What's on your mind lately?",
    "Talk about it the way you normally would.",
    "Say that in your usual style.",
    "What would you tell your followers today?",
    "Drop a post in your usual tone.",
    "Give a quick take in your own words.",
    "What do you want your audience to know right now?",
    "Put this in your own words, in your usual voice.",
    "Say a few lines the way you always do.",
]


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def die(msg: str, code: int = 2):
    print(msg, file=sys.stderr)
    sys.exit(code)


def load_json_file(path: Path):
    raw = path.read_text(encoding="utf-8-sig")
    return json.loads(raw)


def load_jsonl(path: Path):
    items = []
    for i, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            items.append(json.loads(line))
        except Exception as e:
            die(f"[{path}] 第 {i} 行不是合法 JSON: {e}")
    return items


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def clean_text(value) -> str:
    if value is None:
        return ""
    return str(value).replace("\r\n", "\n").replace("\r", "\n").strip()


def detect_language(texts) -> str:
    cjk = latin = 0
    for t in texts:
        cjk += len(re.findall(r"[\u4e00-\u9fff]", t))
        latin += len(re.findall(r"[A-Za-z]", t))
    if cjk == 0:
        return "en"
    return "zh" if cjk >= 0.2 * (cjk + latin) else "en"


def canonical(messages) -> str:
    """Stable key of a conversation without its system prompt."""
    body = [[m.get("role"), clean_text(m.get("content"))] for m in messages if m.get("role") != "system"]
    return json.dumps(body, ensure_ascii=False, separators=(",", ":"))


def count_rounds(messages) -> int:
    return sum(1 for m in messages if m.get("role") == "assistant")


def validate_messages(messages):
    """Return a list of error strings for one example's messages."""
    errs = []
    if not isinstance(messages, list) or not messages:
        return ["messages 必须是非空数组"]
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            errs.append(f"第 {i} 条不是对象")
            continue
        if m.get("role") not in VALID_ROLES:
            errs.append(f"第 {i} 条 role 非法: {m.get('role')!r}")
        if not isinstance(m.get("content"), str) or not m.get("content", "").strip():
            errs.append(f"第 {i} 条 content 为空")
    if errs:
        return errs
    roles = [m["role"] for m in messages]
    if roles.count("system") > 1:
        errs.append("system 消息超过 1 条")
    if "system" in roles and roles[0] != "system":
        errs.append("system 消息必须位于开头")
    body = [r for r in roles if r != "system"]
    if not body:
        errs.append("没有任何 user/assistant 消息")
        return errs
    if body[0] != "user":
        errs.append("第一条非 system 消息必须是 user")
    for i in range(1, len(body)):
        if body[i] == body[i - 1]:
            errs.append(f"角色未交替: 出现连续 {body[i]}")
    if body[-1] != "assistant":
        errs.append("最后一条消息必须是 assistant")
    return errs


# --------------------------------------------------------------------------
# prepare
# --------------------------------------------------------------------------
def cmd_prepare(a):
    src = Path(a.input)
    if not src.exists():
        die(f"找不到输入文件: {src}")
    if src.suffix.lower() == ".jsonl":
        data = load_jsonl(src)
    else:
        data = load_json_file(src)
    if isinstance(data, dict):
        for key in ("tweets", "posts", "items", "data"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
    if not isinstance(data, list):
        die("输入 JSON 必须是帖子数组，或含 tweets/posts/items/data 数组的对象")

    seen = set()
    posts = []
    excluded = Counter()
    for raw in data:
        if not isinstance(raw, dict):
            continue
        text = clean_text(raw.get("text") or raw.get("content") or raw.get("full_text"))
        pid = clean_text(raw.get("id") or raw.get("tweet_id") or raw.get("post_id"))
        link = clean_text(raw.get("link") or raw.get("url"))
        is_rt = bool(raw.get("is_retweet") or raw.get("retweet")) or text.startswith("RT @")
        if not text or text == "[无文字内容]" or text.startswith("[无文字内容]"):
            excluded["empty_text"] += 1
            continue
        if is_rt and not a.include_retweets:
            excluded["retweet"] += 1
            continue
        if not pid:
            pid = "t" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]
        if pid in seen:
            excluded["duplicate"] += 1
            continue
        seen.add(pid)
        posts.append({
            "id": pid,
            "text": text,
            "time": clean_text(raw.get("time") or raw.get("time_text") or raw.get("created_at")),
            "link": link,
            "reply": raw.get("reply"),
            "repost": raw.get("repost"),
            "like": raw.get("like"),
            "view": raw.get("view"),
            "pinned": bool(raw.get("pinned")),
        })

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "posts.jsonl", posts)

    md = ["# 推文语料（posts）", "", f"共 {len(posts)} 条（已排除 转推 {excluded['retweet']}、空文本 {excluded['empty_text']}、重复 {excluded['duplicate']}）", ""]
    for i, p in enumerate(posts, 1):
        md.append(f"## [{i}] {p['time'] or '时间未知'} | {p['link'] or p['id']}")
        md.append("")
        md.append(p["text"])
        md.append("")
    (out / "posts.md").write_text("\n".join(md), encoding="utf-8")

    handle = clean_text(a.handle)
    if not handle:
        for p in posts:
            m = re.search(r"(?:x|twitter)\.com/([^/]+)/status/", p.get("link", ""))
            if m:
                handle = m.group(1)
                break
    meta = {
        "source": str(src),
        "platform": a.platform or ("x" if handle else "unknown"),
        "handle": handle,
        "display_name": clean_text(a.display_name),
        "total_posts": len(posts),
        "excluded": dict(excluded),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"ok": True, "command": "prepare", "posts": len(posts), "excluded": dict(excluded), "out": str(out), "handle": handle}, ensure_ascii=False))


# --------------------------------------------------------------------------
# pairs / dataset loading
# --------------------------------------------------------------------------
def normalize_pairs_item(item, system: str, index: int):
    """Turn one authored pair record into an example record."""
    group = clean_text(item.get("source_id") or item.get("group")) or f"authored-{index}"
    msgs = None
    if isinstance(item.get("messages"), list):
        msgs = item["messages"]
    elif isinstance(item.get("turns"), list):
        msgs = []
        for t in item["turns"]:
            if not isinstance(t, dict):
                continue
            if t.get("user"):
                msgs.append({"role": "user", "content": t.get("user")})
            if t.get("assistant"):
                msgs.append({"role": "assistant", "content": t.get("assistant")})
    elif any(k in item for k in ("user", "prompt", "input")):
        u = item.get("user", item.get("prompt", item.get("input")))
        asst = item.get("assistant", item.get("response", item.get("output")))
        msgs = [{"role": "user", "content": u}, {"role": "assistant", "content": asst}]
    elif "instruction" in item:
        u = str(item.get("instruction") or "")
        if item.get("input"):
            u = u + "\n" + str(item.get("input"))
        msgs = [{"role": "user", "content": u}, {"role": "assistant", "content": item.get("output") or item.get("response")}]
    if not msgs:
        die(f"pairs 第 {index} 条无法识别（需要 messages / user+assistant / turns / instruction）")

    body = []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role in ("user", "assistant"):
            body.append({"role": role, "content": clean_text(m.get("content"))})
    full = [{"role": "system", "content": system}] + body
    errs = validate_messages(full)
    if errs:
        die(f"pairs 第 {index} 条格式有误: {'; '.join(errs)}")
    return {"messages": full, "group": group, "source": "authored"}


def load_pairs(path: Path, system: str):
    if not path.exists():
        die(f"找不到 pairs 文件: {path}")
    raw = path.read_text(encoding="utf-8-sig").strip()
    if not raw:
        return []
    if raw.lstrip().startswith("["):
        items = json.loads(raw)
    else:
        items = [json.loads(line) for line in raw.splitlines() if line.strip()]
    out = []
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            die(f"pairs 第 {i} 条不是对象")
        out.append(normalize_pairs_item(item, system, i))
    return out


def load_dataset(path: Path):
    rows = load_jsonl(path)
    examples = []
    for i, row in enumerate(rows):
        msgs = row.get("messages") if isinstance(row, dict) else None
        errs = validate_messages(msgs)
        if errs:
            die(f"[{path}] 第 {i + 1} 条数据不合法: {'; '.join(errs)}")
        examples.append({"messages": msgs})
    return examples


# --------------------------------------------------------------------------
# system prompt
# --------------------------------------------------------------------------
def compose_system(persona_path, display_name: str, handle: str, override: str) -> str:
    if override:
        return override.strip()
    if persona_path:
        p = Path(persona_path)
        if not p.exists():
            die(f"找不到 persona 文件: {p}")
        raw = p.read_text(encoding="utf-8-sig").strip()
        try:
            card = json.loads(raw)
        except Exception:
            card = None
        if isinstance(card, dict) and any(k in card for k in ("name", "description", "personality", "scenario")):
            name = card.get("name") or display_name or handle or "博主"
            parts = [f"你将扮演「{name}」。请始终用这个身份、口吻和性格说话。"]
            for key, label in (("description", "一句话人设"), ("personality", "性格"), ("scenario", "常见场景"), ("first_mes", "参考开场白")):
                v = card.get(key)
                if isinstance(v, str) and v.strip():
                    parts.append(f"{label}：{v.strip()}")
            me = card.get("mes_example")
            if isinstance(me, str) and me.strip():
                parts.append("参考对话（只学语气，不要照抄）：\n" + me.strip()[:1200])
            parts.append("规则：第一人称；保持人设与素材一致；不编造你不知道的事实；不提及自己是 AI。")
            return "\n".join(parts)
        return "以下是角色设定，请始终按其身份与说话方式作答（只学语气，不照抄）：\n" + raw[:4000]
    name = display_name or handle or "博主"
    who = f"{name}（@{handle}）" if handle else name
    return (f"你是{who}。请始终用第一人称、按你平时发帖时的语气、用词、标点和表达习惯回答。"
            "内容必须与你的公开表达一致：不编造你不知道的事实，不提及自己在扮演或由 AI 生成。")


# --------------------------------------------------------------------------
# build
# --------------------------------------------------------------------------
def cmd_build(a):
    posts_file = Path(a.posts)
    if posts_file.is_dir():
        posts_file = posts_file / "posts.jsonl"
    if not posts_file.exists():
        die(f"找不到 posts 文件: {posts_file}")
    posts = load_jsonl(posts_file)
    posts = [p for p in posts if isinstance(p, dict) and clean_text(p.get("text"))]
    if not posts:
        die("posts 为空，无法生成数据集")

    meta = {}
    meta_file = posts_file.parent / "meta.json"
    if meta_file.exists():
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8-sig"))
        except Exception:
            meta = {}
    handle = clean_text(a.handle or meta.get("handle"))
    display_name = clean_text(a.display_name or meta.get("display_name"))
    system = compose_system(a.persona, display_name, handle, a.system or "")

    examples = []
    authored_rounds = 0
    if a.pairs:
        authored = load_pairs(Path(a.pairs), system)
        for ex in authored:
            examples.append(ex)
            authored_rounds += count_rounds(ex["messages"])

    # dedupe authored
    seen_keys = set()
    deduped = []
    duplicates_removed = 0
    for ex in examples:
        key = canonical(ex["messages"])
        if key in seen_keys:
            duplicates_removed += 1
            continue
        seen_keys.add(key)
        deduped.append(ex)
    examples = deduped
    rounds = sum(count_rounds(ex["messages"]) for ex in examples)

    # auto-fill from post texts
    autofill_rounds = 0
    if rounds < a.min_rounds:
        lang = detect_language([p["text"] for p in posts])
        templates = ZH_TEMPLATES if lang == "zh" else EN_TEMPLATES
        rng = random.Random(a.seed)
        combos = []
        for p in posts:
            pid = clean_text(p.get("id")) or hashlib.sha1(p["text"].encode("utf-8")).hexdigest()[:12]
            for tmpl in templates:
                combos.append((tmpl, p, pid))
        rng.shuffle(combos)
        need = a.min_rounds - rounds
        for tmpl, p, pid in combos:
            if need <= 0:
                break
            msgs = [
                {"role": "system", "content": system},
                {"role": "user", "content": tmpl},
                {"role": "assistant", "content": p["text"]},
            ]
            key = canonical(msgs)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            examples.append({"messages": msgs, "group": pid, "source": "auto-fill"})
            need -= 1
            autofill_rounds += 1
        rounds += autofill_rounds

    if rounds < a.min_rounds:
        die(
            f"素材不足：自动填充后只有 {rounds} 轮，目标是 {a.min_rounds} 轮。"
            f"请让 AI 继续写更多 pairs（--pairs，格式见 SKILL.md）后重试。",
            code=3,
        )

    # group-aware split
    groups = {}
    for i, ex in enumerate(examples):
        g = ex.get("group") or f"ex-{i}"
        groups.setdefault(g, []).append(ex)
    keys = sorted(groups.keys())
    rng = random.Random(a.seed)
    rng.shuffle(keys)
    val_keys = set()
    if a.val_ratio and a.val_ratio > 0 and len(keys) >= 2:
        n_val = max(1, round(len(keys) * a.val_ratio))
        n_val = min(n_val, len(keys) - 1)
        val_keys = set(keys[:n_val])
    train = [ex for k in keys if k not in val_keys for ex in groups[k]]
    val = [ex for k in keys if k in val_keys for ex in groups[k]]
    rng.shuffle(train)
    rng.shuffle(val)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "dataset.jsonl", [{"messages": ex["messages"]} for ex in examples])
    write_jsonl(out / "train.jsonl", [{"messages": ex["messages"]} for ex in train])
    write_jsonl(out / "val.jsonl", [{"messages": ex["messages"]} for ex in val])
    (out / "system_prompt.txt").write_text(system, encoding="utf-8")

    # groups sidecar (canonical conversation -> group) for later augmentation
    group_map = {canonical(ex["messages"]): ex.get("group") or "g" for ex in examples}
    (out / "groups.json").write_text(json.dumps(group_map, ensure_ascii=False), encoding="utf-8")

    def split_stats(rows):
        return {
            "examples": len(rows),
            "rounds": sum(count_rounds(r["messages"]) for r in rows),
        }

    all_rounds = sum(count_rounds(ex["messages"]) for ex in examples)
    report = {
        "ok": True,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_posts": len(posts),
        "handle": handle,
        "display_name": display_name,
        "language": detect_language([p["text"] for p in posts]),
        "rounds": all_rounds,
        "examples": len(examples),
        "authored_rounds": authored_rounds,
        "autofill_rounds": autofill_rounds,
        "duplicates_removed": duplicates_removed,
        "train": split_stats(train),
        "val": split_stats(val),
        "system_prompt_chars": len(system),
        "out": str(out),
    }
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# LoRA 对话数据集报告",
        "",
        f"- 来源：{handle or '未知博主'}（共 {len(posts)} 条文字帖文）",
        f"- 生成时间：{report['generated_at']}",
        f"- 总对话轮数（assistant 轮）：**{all_rounds}**",
        f"- 示例条数：{len(examples)}（train {report['train']['examples']} 条 / {report['train']['rounds']} 轮；val {report['val']['examples']} 条 / {report['val']['rounds']} 轮）",
        f"- AI 撰写轮数：{authored_rounds}；自动填充轮数：{autofill_rounds}；去重移除：{duplicates_removed}",
        f"- system prompt：{len(system)} 字符（见 system_prompt.txt）",
        "",
        "## 文件",
        "",
        "- `dataset.jsonl`：完整数据集（每行 `{\"messages\": [...]}`，OpenAI Chat 格式）",
        "- `train.jsonl` / `val.jsonl`：按来源帖子分组划分，同一条帖文派生的样本不会同时出现在 train 与 val",
        "- `groups.json`：会话到来源分组的映射（供扩充 skill 复用）",
        "- `report.json`：机器可读报告",
        "",
        "## 使用提示",
        "",
        "- 满足 ≥100 轮的最低规模要求；轮数 = assistant 消息数。",
        "- 微调加载示例（LLaMA-Factory / ms-swift 的 messages 格式）见 SKILL.md。",
        "- 自动填充样本以博主原帖作为回答，保留原始语气；AI 撰写的样本提供更自然的问答形态。",
        "",
        "## 样例（第 1 条）",
        "",
        "```json",
        json.dumps(examples[0]["messages"], ensure_ascii=False, indent=2)[:1200],
        "```",
        "",
    ]
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


# --------------------------------------------------------------------------
# validate / stats
# --------------------------------------------------------------------------
def collect_stats(examples):
    errors = []
    warnings = []
    keys = Counter()
    assistant_texts = Counter()
    user_texts = Counter()
    turns_hist = Counter()
    for i, ex in enumerate(examples):
        msgs = ex.get("messages") or []
        errs = validate_messages(msgs)
        if errs:
            errors.append(f"第 {i + 1} 条：{'; '.join(errs)}")
            continue
        k = canonical(msgs)
        keys[k] += 1
        turns_hist[count_rounds(msgs)] += 1
        for m in msgs:
            if m["role"] == "assistant":
                assistant_texts[clean_text(m["content"])] += 1
            elif m["role"] == "user":
                user_texts[clean_text(m["content"])] += 1
    dupes = sum(v - 1 for v in keys.values() if v > 1)
    if dupes:
        warnings.append(f"发现 {dupes} 条完全重复的对话")
    assistant_dupes = sum(v - 1 for v in assistant_texts.values() if v > 1)
    if assistant_dupes:
        warnings.append(f"发现 {assistant_dupes} 条 assistant 文本重复（同题材变体常见，可接受）")
    rounds = sum(count_rounds(ex.get("messages") or []) for ex in examples)
    return {
        "examples": len(examples),
        "rounds": rounds,
        "unique_conversations": len(keys),
        "duplicate_conversations": dupes,
        "duplicate_assistant_texts": assistant_dupes,
        "unique_assistant_texts": len(assistant_texts),
        "unique_user_texts": len(user_texts),
        "turns_per_example": dict(sorted(turns_hist.items())),
        "errors": errors,
        "warnings": warnings,
    }


def cmd_validate(a):
    path = Path(a.dataset)
    if not path.exists():
        die(f"找不到数据集文件: {path}")
    examples = []
    bad_lines = 0
    for i, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except Exception as e:
            bad_lines += 1
            examples.append({"messages": []})
            continue
        examples.append(row if isinstance(row, dict) else {"messages": []})
    stats = collect_stats(examples)
    if bad_lines:
        stats["errors"].insert(0, f"有 {bad_lines} 行不是合法 JSON")
    min_rounds = a.min_rounds
    if min_rounds and stats["rounds"] < min_rounds:
        stats["errors"].append(f"总轮数 {stats['rounds']} 少于要求的 {min_rounds}")
    stats["ok"] = not stats["errors"]
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    if not stats["ok"]:
        sys.exit(1)


def cmd_stats(a):
    a.min_rounds = 0
    cmd_validate(a)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main(argv=None):
    p = argparse.ArgumentParser(prog="lora_dataset.py", description="Build a LoRA dialogue dataset from a blogger's post texts.")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("prepare", help="normalize scraped posts into posts.jsonl")
    sp.add_argument("--input", required=True, help="tweets.json / posts.json / .jsonl from the scrape step")
    sp.add_argument("--out", required=True, help="output directory")
    sp.add_argument("--include-retweets", action="store_true")
    sp.add_argument("--handle", default="")
    sp.add_argument("--display-name", default="")
    sp.add_argument("--platform", default="")
    sp.set_defaults(func=cmd_prepare)

    sb = sub.add_parser("build", help="build dataset.jsonl / train.jsonl / val.jsonl")
    sb.add_argument("--posts", required=True, help="posts.jsonl (or the directory containing it)")
    sb.add_argument("--out", required=True)
    sb.add_argument("--min-rounds", type=int, default=100)
    sb.add_argument("--pairs", default="", help="JSON of authored dialogue pairs (user/assistant or messages)")
    sb.add_argument("--persona", default="", help="optional persona card JSON/MD from blogger-persona")
    sb.add_argument("--system", default="", help="override the system prompt")
    sb.add_argument("--val-ratio", type=float, default=0.1)
    sb.add_argument("--seed", type=int, default=42)
    sb.add_argument("--handle", default="")
    sb.add_argument("--display-name", default="")
    sb.set_defaults(func=cmd_build)

    sv = sub.add_parser("validate", help="validate a dataset JSONL")
    sv.add_argument("--dataset", required=True)
    sv.add_argument("--min-rounds", type=int, default=0)
    sv.set_defaults(func=cmd_validate)

    ss = sub.add_parser("stats", help="print dataset statistics")
    ss.add_argument("--dataset", required=True)
    ss.set_defaults(func=cmd_stats)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
