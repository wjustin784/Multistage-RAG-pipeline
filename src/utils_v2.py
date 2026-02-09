from typing import List
import re

_ANSWER_LINE = re.compile(r"^\s*ANSWER:\s*(.+)\s*$", re.IGNORECASE | re.MULTILINE)

def get_inference_system_prompt_v2() -> str:
    return (
        "You are a STRICT extractive QA system.\n"
        "Use ONLY the provided passages.\n"
        "If the answer is absent, output exactly: ANSWER: CANNOTANSWER\n"
        "Otherwise output exactly one line: ANSWER: <short span>\n"
        "RULES:\n"
        "- Copy a contiguous span from the passages verbatim.\n"
        "- Keep it under 10 words.\n"
        "- Do NOT add words, rephrase, explain, or cite.\n"
        "- If multiple spans match, choose the shortest, most precise one."
    )

def _safe_truncate_by_sentence(text: str, limit: int = 1200) -> str:
    s = text.strip()
    if len(s) <= limit:
        return s
    # 回退到最近的空白或標點，避免切斷實體
    cut = s.rfind(" ", 0, limit)
    if cut < 0:
        cut = limit
    return s[:cut].rstrip() + " ..."

def get_inference_user_prompt(query: str, context_list: List[str]) -> str:
    numbered = "\n".join([f"[P{i+1}] {_safe_truncate_by_sentence(c, 1200)}"
                          for i, c in enumerate(context_list)])
    return (
        f"[QUERY]\n{query.strip()}\n\n"
        f"[PASSAGES]\n{numbered}\n\n"
        "[INSTRUCTIONS]\n"
        "- Answer ONLY from PASSAGES.\n"
        "- Output exactly one line beginning with 'ANSWER:'.\n"
        "- Prefer the shortest exact span that answers the query.\n"
        "- If not answerable from PASSAGES, output 'ANSWER: CANNOTANSWER'."
    )


def parse_generated_answer(pred_ans: str) -> str:
    text = pred_ans.strip()

    # 1) 嚴格抓 ANSWER: 行
    m = _ANSWER_LINE.search(text)
    if m:
        ans = m.group(1).strip()
    else:
        # 2) 後備：抓第一個引號片段，或第一行
        q = re.search(r"\"([^\"]+)\"", text)
        ans = q.group(1).strip() if q else text.splitlines()[0].strip()

    # 3) 正規化：去外層引號與常見標點
    ans = ans.strip(" \"'。．，,;：:。")

    # 4) 不能回答 → 統一標準
    if ans.lower() in {
        "cannotanswer", "cannot answer", "no answer", "unknown",
        "not in context", "not found", "i don't know", "i dont know",
        "i don't know based on the provided context"
    }:
        return "CANNOTANSWER"

    # 5) 長度防呆（避免整段話）
    if len(ans) > 200:
        ans = ans[:200].rstrip()

    return ans or "CANNOTANSWER"
from typing import List
import re

_ANSWER_LINE = re.compile(r"^\s*ANSWER:\s*(.+)\s*$", re.IGNORECASE | re.MULTILINE)

def get_inference_system_prompt() -> str:
    """System-level guidance for generation."""
    return (
        "You are a precise and helpful assistant.\n"
        "Answer the question using ONLY the provided passages.\n"
        "If the answer cannot be found, output exactly: ANSWER: CANNOTANSWER\n"
        "Otherwise, write a clear and complete answer in 1–2 concise sentences.\n"
        "Begin your answer with 'ANSWER:' and avoid unnecessary explanations."
    )

def _safe_truncate_by_sentence(text: str, limit: int = 1200) -> str:
    s = text.strip()
    if len(s) <= limit:
        return s
    cut = s.rfind(" ", 0, limit)
    if cut < 0:
        cut = limit
    return s[:cut].rstrip() + " ..."

def get_inference_user_prompt(query: str, context_list: List[str]) -> str:
    """Create a user prompt for generation given a query and retrieved contexts."""
    numbered = "\n".join(
        [f"[P{i+1}] {_safe_truncate_by_sentence(c, 1200)}" for i, c in enumerate(context_list)]
    )
    return (
        f"[QUESTION]\n{query.strip()}\n\n"
        f"[CONTEXT]\n{numbered}\n\n"
        "[INSTRUCTIONS]\n"
        "- Write your answer using ONLY the information in CONTEXT.\n"
        "- If you cannot find the answer, output exactly: ANSWER: CANNOTANSWER\n"
        "- Otherwise, start your reply with 'ANSWER:' followed by 1–2 concise sentences.\n"
        "- The answer may be paraphrased but should remain faithful to the source."
    )

def parse_generated_answer(pred_ans: str) -> str:
    """Extract final answer text from model output."""
    text = pred_ans.strip()
    m = _ANSWER_LINE.search(text)
    if m:
        ans = m.group(1).strip()
    else:
        # Fallback to first quoted span or first line
        q = re.search(r"\"([^\"]+)\"", text)
        ans = q.group(1).strip() if q else text.splitlines()[0].strip()

    ans = ans.strip(" \"'。．，,;：:。")

    # Normalize unknowns
    if ans.lower() in {
        "cannotanswer", "cannot answer", "no answer", "unknown",
        "not in context", "not found", "i don't know", "i dont know",
        "i don't know based on the provided context"
    }:
        return "CANNOTANSWER"

    # Clip very long generations (> 500 chars)
    if len(ans) > 500:
        ans = ans[:500].rstrip()

    return ans or "CANNOTANSWER"
