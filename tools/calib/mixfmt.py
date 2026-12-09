"""Qwen4's chat and tool-call text, as raw/chat_template.jinja and the gate texts render it."""
import json

SYS = "Reasoning effort is set to high."


def conv(system, turns):
    """Qwen4's chat template (raw/chat_template.jinja, as the gate texts show it). `turns` are
    (role, text, think, calls); a turn before the last user message gets an empty think block."""
    last_user = max(i for i, t in enumerate(turns) if t[0] == "user")
    parts = [f"<|im_start|>system\n{system}<|im_end|>"]
    for i, (role, text, think, calls) in enumerate(turns):
        if role == "assistant":
            th = "<think></think>" if (i < last_user or not think) else f"<think>\n{think.strip()}\n</think>"
            parts.append("<|im_start|>assistant\n" + th + text + calls + "<|im_end|>")
        elif role == "tool":
            parts.append(f"<|im_start|>tool\n{text}\n<|im_end|>")
        else:
            parts.append(f"<|im_start|>user\n{text}<|im_end|>")
    return "\n".join(parts)


def preamble(system, tools):
    js = "\n".join(json.dumps({"type": "function", "function": t}) for t in tools)
    return (f"{system}\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n" + js +
            "\n</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n"
            "<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>")


def call_xml(name, args):
    s = f"<tool_call>\n<function={name}>\n"
    for k, v in args.items():
        s += f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v)}\n</parameter>\n"
    return s + "</function>\n</tool_call>"
