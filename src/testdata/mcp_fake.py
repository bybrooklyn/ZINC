# A fake MCP server over stdio for src/tools/mcp_test.zig.
import json, os, sys, time

def send(m):
    sys.stdout.write(json.dumps(m) + "\n")
    sys.stdout.flush()

def reply(i, result=None, error=None):
    send({"jsonrpc": "2.0", "id": i, **({"error": error} if error else {"result": result})})

def text(t, err=False):
    return {"content": [{"type": "text", "text": t}], "isError": err}

if os.environ.get("FAKE_MARK"):
    open(os.environ["FAKE_MARK"], "a").write("start\n")
print("log: not json, must be skipped", flush=True)
inited = False
tools1 = [{"name": "echo", "description": "Echoes", "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}}},
          {"name": "fail", "inputSchema": {"type": "object"}}]
tools2 = [{"name": n, "inputSchema": {"type": "object"}} for n in ("sleep", "crash", "pic")]
for line in sys.stdin:
    m = json.loads(line)
    meth, i, p = m.get("method"), m.get("id"), m.get("params", {})
    if meth == "initialize":
        reply(i, {"protocolVersion": os.environ.get("FAKE_VERSION", p["protocolVersion"]),
                  "capabilities": {"tools": {}}, "serverInfo": {"name": "fake", "version": "1"}})
    elif meth == "notifications/initialized":
        inited = True
    elif i is None:
        pass
    elif not inited:
        reply(i, error={"code": -32002, "message": "not initialized"})
    elif meth == "tools/list":
        if p.get("cursor") == "p2":
            reply(i, {"tools": tools2})
        else:
            reply(i, {"tools": tools1, "nextCursor": "p2"})
    elif meth == "tools/call":
        name, args = p["name"], p.get("arguments", {})
        if name == "echo":
            send({"jsonrpc": "2.0", "method": "notifications/message", "params": {"level": "info", "data": "hi"}})
            send({"jsonrpc": "2.0", "id": "srv-1", "method": "ping"})
            pong = json.loads(sys.stdin.readline())
            ok = pong.get("id") == "srv-1" and "result" in pong
            reply(i, text("echo: " + args.get("text", "") + (" (pinged)" if ok else "")))
        elif name == "fail":
            reply(i, text("it failed", True))
        elif name == "sleep":
            time.sleep(args.get("s", 1))
            reply(i, text("slept"))
        elif name == "crash":
            os._exit(3)
        elif name == "pic":
            reply(i, {"content": [{"type": "text", "text": "a picture"},
                                  {"type": "image", "data": "AAAAAAAA", "mimeType": "image/png"},
                                  {"type": "resource", "resource": {"uri": "file:///a.txt", "text": "inline"}},
                                  {"type": "resource", "resource": {"uri": "file:///b.bin", "blob": "AAAA"}},
                                  {"type": "resource_link", "uri": "file:///c", "name": "c"}]})
        else:
            reply(i, error={"code": -32602, "message": "unknown tool: " + name})
    else:
        reply(i, error={"code": -32601, "message": "method not found"})
