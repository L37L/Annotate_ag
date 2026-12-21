"""Agent 编排循环的**离线**冒烟测试。

用一个「脚本化」的假 provider 驱动 AgentLoop，从而在没有 DeepSeek key 的情况下
验证编排逻辑本身：

  - 工具调用轮次、结果回灌
  - 工具报错回灌后模型能否看到
  - create_task 生成待确认卡片 → 会话挂起 → 用户批准/拒绝
  - ask_human 挂起 → 用户作答 → 继续
  - 会话与消息的持久化（API 重启不丢对话的依据）
  - 工具轮次上限
  - **跨轮次的状态传递**：folder_stats 确认的路径要能被后续的 probe/create_task 看到

把编排和模型分开测很有必要：模型换了（DeepSeek → 别的）编排不用动；
而编排坏了，模型再强也没用。

用法：
    /home/ddc/miniconda3/envs/drop/bin/python scripts/smoke_agent.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "backend"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from annotate_ag.agent.llm import LLMProvider, LLMResponse, ToolCall  # noqa: E402
from annotate_ag.agent.loop import MAX_TOOL_ROUNDS, AgentLoop  # noqa: E402
from annotate_ag.services import repository as repo  # noqa: E402

PASS, FAIL = [], []


def check(name: str, ok: bool, detail: str = "") -> bool:
    (PASS if ok else FAIL).append(name)
    print(f"  {'✅' if ok else '❌'} {name}" + (f"  {detail}" if detail else ""))
    return ok


def seed_probe(session_id: str, prompt: str = "person") -> None:
    """落一条 probe 工具消息。

    ``create_task`` 现在强制要求同一 prompt 已有 probe 记录（工具层校验，
    不依赖模型自觉）。脚本化 provider 不真正调用 probe，所以直接写一条
    带统计的工具消息，由 AgentLoop._restore_probe_cache 恢复。
    """
    payload = {
        "prompt": prompt, "confidence": 0.35, "tiling": False,
        "sampled": 12, "images_with_zero_detection": 1, "zero_rate": 0.083,
        "mean_per_image": 1.2, "total_detections": 14,
        "score_quantiles": {"p10": 0.42}, "box_min_side_quantiles": {"p10": 18},
        "threshold_scan": [
            {"threshold": 0.35, "zero_rate": 0.083, "total_detections": 14,
             "mean_per_image": 1.2},
            {"threshold": 0.45, "zero_rate": 0.083, "total_detections": 9,
             "mean_per_image": 0.75},
        ],
    }
    repo.append_message(
        session_id, "tool", json.dumps(payload, ensure_ascii=False),
        name="probe_prompt",
    )


# --------------------------------------------------------------------------- #
# 脚本化 provider
# --------------------------------------------------------------------------- #

class ScriptedProvider(LLMProvider):
    """按脚本返回预设响应，完全不联网。

    脚本项可以是 LLMResponse，也可以是 callable(messages) -> LLMResponse
    （用于「根据上一轮工具结果决定下一步」这类场景）。
    脚本耗尽后返回一句固定的结束语，避免测试因为轮次意外多跑而崩。
    """

    name = "scripted"

    def __init__(self, script: list):
        self.script = list(script)
        self.calls: list[dict] = []

    def chat(self, messages, *, tools=None, response_format=None,
             max_tokens=None, temperature=None, **kwargs) -> LLMResponse:
        self.calls.append({"messages": [dict(m) for m in messages],
                           "tool_count": len(tools or [])})
        if not self.script:
            return LLMResponse(content="（脚本已结束）")
        nxt = self.script.pop(0)
        return nxt(messages) if callable(nxt) else nxt


def text(content: str) -> LLMResponse:
    return LLMResponse(content=content, finish_reason="stop")


def tool_call(name: str, arguments: dict, call_id: str = "call_1",
              content: str = "") -> LLMResponse:
    return LLMResponse(
        content=content,
        tool_calls=[ToolCall(id=call_id, name=name, arguments=arguments)],
        finish_reason="tool_calls",
    )


def messages_of(call_index: int, provider: ScriptedProvider) -> list[dict]:
    return provider.calls[call_index]["messages"]


def tool_messages(msgs: list[dict]) -> list[dict]:
    return [m for m in msgs if m.get("role") == "tool"]


# --------------------------------------------------------------------------- #

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder",
                    default="/media/ddc/新加卷/hys/ljf/drop/dataset/LLVIP/visible/test")
    args = ap.parse_args()

    project = repo.create_project(name="agent_smoke", root_dir=args.folder,
                                  description="Agent 循环离线测试")
    pid = project["id"]
    print(f"测试项目 {pid}\n")

    try:
        # ------------------------------------------------------------ #
        print("[1] 纯文本回复（无工具调用）")
        sid = repo.create_session(pid, "纯文本")["id"]
        p = ScriptedProvider([text("我可以帮你标注图片。请告诉我文件夹路径和目标物体。")])
        r = AgentLoop(sid, provider=p).send("你好")
        check("返回了回复", "我可以帮你标注" in r.reply, r.reply[:40])
        check("没有挂起", not r.paused)
        check("会话状态为 active", (repo.get_session(sid) or {}).get("state") == "active")

        # ------------------------------------------------------------ #
        print("\n[2] 工具调用 → 结果回灌 → 文本回复")
        sid = repo.create_session(pid, "工具调用")["id"]
        p = ScriptedProvider([
            tool_call("folder_stats", {"path": args.folder}, "c1"),
            text("这个文件夹有 3463 张图片。"),
        ])
        r = AgentLoop(sid, provider=p).send("看看这个文件夹里有多少图")
        check("执行了工具", len(r.tool_trace) == 1, str(r.tool_trace))
        check("工具执行成功", r.tool_trace[0]["result_ok"] is True)
        check("最终给出文本回复", "3463" in r.reply, r.reply[:40])
        # 第二次调用里应当带上 tool 角色的回灌消息
        tm = tool_messages(messages_of(1, p))
        check("工具结果被回灌给模型", len(tm) == 1,
              f"{len(tm)} 条 tool 消息")
        if tm:
            payload = json.loads(tm[0]["content"])
            check("回灌内容里有图片数", payload.get("count") == 3463,
                  f"count={payload.get('count')}")

        # ------------------------------------------------------------ #
        print("\n[3] 跨轮次状态传递：folder_stats 确认的路径应被记住")
        session = repo.get_session(sid)
        src = ((session.get("spec_json") or {}).get("images") or {}).get("source")
        check("文件夹被记进会话草稿", src == args.folder, str(src))

        # ------------------------------------------------------------ #
        print("\n[4] 工具报错要能回灌（模型据此纠正）")
        sid = repo.create_session(pid, "工具报错")["id"]
        p = ScriptedProvider([
            tool_call("folder_stats", {"path": "/etc"}, "c1"),
            text("那个路径不允许访问，我换一个。"),
        ])
        r = AgentLoop(sid, provider=p).send("标 /etc 里的图")
        check("工具调用被标记为失败", r.tool_trace[0]["result_ok"] is False)
        tm = tool_messages(messages_of(1, p))
        # 回灌的是结构化错误（含可操作提示），模型据此才能纠正路径
        check("错误信息被回灌",
              bool(tm) and "不在允许的范围内" in tm[0]["content"],
              (tm[0]["content"][:60] if tm else "无"))
        check("错误里带了可操作的提示",
              bool(tm) and "allowed_roots" in tm[0]["content"],
              "（提示用户把目录加入白名单）")

        # ------------------------------------------------------------ #
        print("\n[5] create_task 必须先挂起等确认（不能直接建任务）")
        sid = repo.create_session(pid, "确认流程")["id"]
        seed_probe(sid)
        before_tasks = len(repo.list_tasks(pid, limit=999))
        p = ScriptedProvider([
            tool_call("folder_stats", {"path": args.folder}, "c1"),
            tool_call("create_task",
                      {"prompt": "person", "class_name": "行人", "limit": 3}, "c2"),
            text("计划已生成，请确认。"),
        ])
        loop = AgentLoop(sid, provider=p)
        r = loop.send("把前 3 张图里的人标出来")
        check("会话已挂起", r.paused, f"paused={r.paused}")
        check("挂起的动作是 create_task",
              (r.pending or {}).get("action") == "create_task",
              str((r.pending or {}).get("action")))
        check("会话状态为 awaiting_confirm",
              (repo.get_session(sid) or {}).get("state") == "awaiting_confirm")
        after_tasks = len(repo.list_tasks(pid, limit=999))
        check("挂起时**尚未**创建任务", after_tasks == before_tasks,
              f"{before_tasks} -> {after_tasks}")
        preview = (r.pending or {}).get("preview") or {}
        check("确认卡片带上了代价预览（张数）",
              preview.get("image_count") == 3, str(preview.get("image_count")))
        check("确认卡片带上了耗时估计",
              isinstance(preview.get("estimated_minutes"), (int, float)),
              str(preview.get("estimated_minutes")))

        # ------------------------------------------------------------ #
        print("\n[6] 用户批准 → 真正建任务")
        p2 = ScriptedProvider([text("好的，已经开始标注了。")])
        r2 = AgentLoop(sid, provider=p2).confirm(approved=True)
        check("确认后不再挂起", not r2.paused, r2.reply[:40])
        tasks_now = repo.list_tasks(pid, limit=999)
        check("任务已创建", len(tasks_now) == before_tasks + 1,
              f"{len(tasks_now)} 个任务")
        newest = max(tasks_now, key=lambda t: t["created_at"]) if tasks_now else {}
        check("任务作业数正确", newest.get("total") == 3, str(newest.get("total")))

        # ------------------------------------------------------------ #
        print("\n[7] 用户拒绝 → 不建任务")
        sid = repo.create_session(pid, "拒绝流程")["id"]
        seed_probe(sid)
        p = ScriptedProvider([
            tool_call("folder_stats", {"path": args.folder}, "c1"),
            tool_call("create_task",
                      {"prompt": "person", "class_name": "行人", "limit": 2}, "c2"),
        ])
        AgentLoop(sid, provider=p).send("标两张")
        n_before = len(repo.list_tasks(pid, limit=999))
        p2 = ScriptedProvider([text("好的，已取消。")])
        r2 = AgentLoop(sid, provider=p2).confirm(approved=False)
        n_after = len(repo.list_tasks(pid, limit=999))
        check("拒绝后没有新建任务", n_after == n_before, f"{n_before} -> {n_after}")
        check("返回了取消说明", "取消" in r2.reply or not r2.paused, r2.reply[:40])

        # ------------------------------------------------------------ #
        print("\n[7b] 计划卡片「其他」→ 不建任务，意见回灌模型")
        sid = repo.create_session(pid, "其他意见")["id"]
        seed_probe(sid)
        p = ScriptedProvider([
            tool_call("folder_stats", {"path": args.folder}, "c1"),
            tool_call("create_task",
                      {"prompt": "person", "class_name": "行人", "limit": 2}, "c2"),
        ])
        AgentLoop(sid, provider=p).send("标两张")
        n_before = len(repo.list_tasks(pid, limit=999))
        feedback = "阈值太高了，改到 0.50 再探测一次"
        p2 = ScriptedProvider([text("好的，我按 0.50 重新探测。")])
        r2 = AgentLoop(sid, provider=p2).confirm(approved=False, answer=feedback)
        n_after = len(repo.list_tasks(pid, limit=999))
        check("自由意见不建任务", n_after == n_before, f"{n_before} -> {n_after}")
        seen = messages_of(0, p2)
        tm = tool_messages(seen)
        check("自由意见进入工具结果",
              any("user_feedback" in m.get("content", "") for m in tm),
              tm[0].get("content", "")[:80] if tm else "无")
        check("自由意见作为用户消息回灌",
              any(m.get("role") == "user" and feedback in m.get("content", "")
                  for m in seen))

        # ------------------------------------------------------------ #
        print("\n[8] ask_human 挂起 → 作答 → 继续")
        sid = repo.create_session(pid, "提问流程")["id"]
        p = ScriptedProvider([
            tool_call("ask_human",
                      {"question": "要标注哪一类物体？",
                       "options": ["船只", "浮标"]}, "c1"),
            text("明白了，标船只。"),
        ])
        r = AgentLoop(sid, provider=p).send("帮我标点东西")
        check("因提问而挂起", r.paused and (r.pending or {}).get("awaiting_human"),
              str((r.pending or {}).get("question")))
        p2 = ScriptedProvider([text("明白了，标船只。")])
        r2 = AgentLoop(sid, provider=p2).confirm(answer="船只")
        check("作答后继续并回复", "船只" in r2.reply, r2.reply[:40])
        # 回答应作为工具结果回灌
        tm = tool_messages(messages_of(0, p2))
        check("回答被回灌给模型", tm and "船只" in tm[0]["content"],
              (tm[0]["content"][:60] if tm else "无"))

        # ------------------------------------------------------------ #
        print("\n[9] 会话与消息持久化（API 重启不丢对话的依据）")
        msgs = repo.list_messages(sid)
        roles = [m["role"] for m in msgs]
        check("消息已落库", len(msgs) >= 4, f"{len(msgs)} 条：{roles}")
        check("包含 user/assistant/tool 三种角色",
              {"user", "assistant", "tool"} <= set(roles), str(set(roles)))
        assistant_with_tools = [m for m in msgs
                                if m["role"] == "assistant" and m.get("tool_calls_json")]
        check("assistant 的工具调用被完整保存", len(assistant_with_tools) >= 1)

        print("\n[10] 工具轮次上限（防止模型陷入死循环）")
        sid = repo.create_session(pid, "轮次上限")["id"]
        p = ScriptedProvider([tool_call("list_tasks", {}, f"c{i}")
                              for i in range(MAX_TOOL_ROUNDS + 5)])
        r = AgentLoop(sid, provider=p).send("一直调工具")
        check("在轮次上限处停下", not r.paused and "上限" in r.reply, r.reply[:60])
        check("调用次数等于上限",
              len(p.calls) == MAX_TOOL_ROUNDS, f"{len(p.calls)} 次")

        # ------------------------------------------------------------ #
        print("\n[11] 探测拼图要能带到确认卡片上（模型看不见图，人得能看见）")
        import httpx

        worker_ok = False
        try:
            worker_ok = httpx.get("http://127.0.0.1:9101/health", timeout=5.0).status_code == 200
        except Exception:  # noqa: BLE001
            worker_ok = False

        if not worker_ok:
            print("  ⚠️  worker 未运行，跳过（该项需要真实探测）")
        else:
            sid = repo.create_session(pid, "探测卡片")["id"]
            p = ScriptedProvider([
                tool_call("folder_stats", {"path": args.folder}, "c1"),
                tool_call("probe_prompt",
                          {"prompt": "person", "n": 2, "confidence": 0.35}, "c2"),
                tool_call("create_task",
                          {"prompt": "person", "class_name": "行人", "limit": 2}, "c3"),
            ])
            r = AgentLoop(sid, provider=p).send("先看看前两张图里的人")

            check("因计划确认而挂起", r.paused, str(r.paused))
            pend = r.pending or {}
            sheet = pend.get("probe_sheet_url")
            check("确认卡片带上了探测拼图 URL", bool(sheet), str(sheet))
            stats = pend.get("probe_stats") or {}
            check("确认卡片带上了探测统计",
                  stats.get("sampled") is not None and "total_detections" in stats,
                  f"sampled={stats.get('sampled')} 检出={stats.get('total_detections')}")
            check("拼图 URL 指向本服务的静态资源",
                  isinstance(sheet, str) and sheet.startswith("/api/sheets/"), str(sheet))

    finally:
        repo.delete_project(pid)

    print("\n" + "=" * 56)
    print(f"  通过 {len(PASS)} 项，失败 {len(FAIL)} 项")
    if FAIL:
        print("  失败项：" + "; ".join(FAIL))
    print("=" * 56)
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
