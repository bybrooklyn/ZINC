# python3 tools_data.py evals/tools
import json, sys
out = sys.argv[1]
def fn(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {"type": "object", "properties": props, "required": req}}}
S = {"type": "string"}
I = {"type": "integer"}
tools = [
    fn("search", "Search the web. Returns a list of results with title, url and snippet.", {"query": S, "max_results": I}, ["query"]),
    fn("fetch", "Fetch a web page by URL and return its text.", {"url": S}, ["url"]),
    fn("run_code", "Run a Python 3 program and return its stdout.", {"code": S}, ["code"]),
    fn("get_weather", "Current weather for a city.", {"city": S, "units": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, ["city"]),
    fn("convert_currency", "Convert an amount between currencies at today's rate.", {"amount": {"type": "number"}, "from": S, "to": S}, ["amount", "from", "to"]),
    fn("read_file", "Read a file from the user's project.", {"path": S}, ["path"]),
    fn("send_email", "Send an email.", {"to": S, "subject": S, "body": S}, ["to", "subject", "body"]),
    fn("mcp__tracker__list_issues", "Issue tracker (MCP server 'tracker'): list issues of a project.", {"project": S, "state": {"type": "string", "enum": ["open", "closed", "all"]}}, ["project"]),
    fn("mcp__tracker__get_issue", "Issue tracker (MCP server 'tracker'): one issue with its comments.", {"project": S, "number": I}, ["project", "number"]),
    fn("mcp__notes__create_note", "Notes (MCP server 'notes'): save a note with a title and text.", {"title": S, "text": S}, ["title", "text"]),
    fn("get_stock_price", "Latest stock price for a ticker symbol.", {"ticker": S}, ["ticker"]),
]
json.dump({t["function"]["name"]: t for t in tools}, open(out + "/tools.json", "w"), separators=(",", ":"))

W = ["search", "fetch", "run_code", "get_weather", "send_email"]
X = []
def sc(id, tools, user, steps, answer):
    X.append({"id": id, "tools": tools, "user": user, "steps": [{"tool": s[0], "args": s[1], "result": s[2]} for s in steps], "answer": answer})

sc("weather", W, "What's the weather like in Lisbon right now, in celsius?",
   [("get_weather", {"city": "~lisbon"}, '{"city":"Lisbon","temp":19,"units":"celsius","sky":"light rain"}')], ["19"])
sc("weather_f", W, "Is it below freezing in Oslo? Give me the temperature in fahrenheit.",
   [("get_weather", {"city": "~oslo", "units": "fahrenheit"}, '{"city":"Oslo","temp":24,"units":"fahrenheit","sky":"clear"}')], ["24"])
sc("search_fact", W, "Search the web: in what year did the Zubrowka Grand Funicular open? Answer with the year.",
   [("search", {"query": "~funicular"}, '[{"title":"Zubrowka Grand Funicular - history","url":"https://example.org/funicular","snippet":"The Grand Funicular opened to passengers in 1897 after six years of construction."}]')], ["1897"])
sc("search_fetch", W, "Find the official page for the Kestrel 9 compiler release notes and tell me which version added the --frob flag.",
   [("search", {"query": "~kestrel"}, '[{"title":"Kestrel 9 release notes","url":"https://kestrel.example.com/notes","snippet":"All release notes for Kestrel 9."}]'),
    ("fetch", {"url": "https://kestrel.example.com/notes"}, "Kestrel 9 release notes\n9.0.0: new parser\n9.1.0: faster linking\n9.2.0: added --frob flag for frobnicated output\n9.3.0: bug fixes")], ["9.2.0"])
sc("fetch_direct", W, "What does https://status.example.net say about the database? Summarize in one sentence.",
   [("fetch", {"url": "https://status.example.net"}, "System status: API operational. Database: degraded performance since 14:05 UTC, engineers investigating. CDN operational.")], ["degraded"])
sc("run_code", W, "Use the code tool to compute the 30th triangular number times 7, and tell me the result.",
   [("run_code", {"code": "~print"}, "3255")], ["3255"])
sc("run_code_sort", W, "Run code to sort these numbers and tell me the median: 41, 7, 19, 88, 3, 56, 23.",
   [("run_code", {"code": "~sort"}, "23")], ["23"])
sc("no_tool_math", W, "What is 12 times 12? Answer directly, no tools needed.", [], ["144"])
sc("no_tool_chat", W, "Say hello in French, one word.", [], ["bonjour"])
sc("currency", ["search", "convert_currency", "get_stock_price"], "How much is 250 US dollars in euros today?",
   [("convert_currency", {"amount": 250, "from": "~usd", "to": "~eur"}, '{"amount":250,"from":"USD","to":"EUR","result":231.75,"rate":0.927}')], ["231.75"])
sc("stock_convert", ["search", "convert_currency", "get_stock_price"], "What is the current price of ACME stock (ticker ACME) in Japanese yen?",
   [("get_stock_price", {"ticker": "ACME"}, '{"ticker":"ACME","price":42.5,"currency":"USD"}'),
    ("convert_currency", {"amount": 42.5, "from": "~usd", "to": "~jpy"}, '{"amount":42.5,"from":"USD","to":"JPY","result":6375,"rate":150}')], ["6375", "6,375"])
sc("read_file", ["read_file", "run_code", "send_email"], "What port does my server listen on? The config is in config/server.toml.",
   [("read_file", {"path": "config/server.toml"}, '[server]\nhost = "0.0.0.0"\nport = 8443\nworkers = 4\n')], ["8443"])
sc("email", ["read_file", "search", "send_email"], "Email bob@example.com with subject 'Lunch' and say I'll be 10 minutes late. Then confirm.",
   [("send_email", {"to": "bob@example.com", "subject": "~lunch", "body": "~10"}, '{"status":"sent","id":"m-7781"}')], ["sent"])
sc("mcp_list", ["search", "mcp__tracker__list_issues", "mcp__tracker__get_issue", "mcp__notes__create_note"], "How many open issues does the project 'zinc' have in the tracker?",
   [("mcp__tracker__list_issues", {"project": "zinc", "state": "open"}, '[{"number":12,"title":"crash on empty prompt"},{"number":15,"title":"slow prefill"},{"number":19,"title":"typo in docs"}]')], ["3", "three"])
sc("mcp_issue", ["search", "mcp__tracker__list_issues", "mcp__tracker__get_issue", "mcp__notes__create_note"], "In project 'zinc', what did the last comment on issue 15 say was the cause?",
   [("mcp__tracker__get_issue", {"project": "zinc", "number": 15}, '{"number":15,"title":"slow prefill","comments":[{"by":"ana","text":"seeing 80 tok/s"},{"by":"lee","text":"cause: the experts were file-mapped, not in RAM"}]}')], ["file-mapped", "file mapped", "mapped"])
sc("mcp_note", ["search", "mcp__tracker__list_issues", "mcp__tracker__get_issue", "mcp__notes__create_note"], "Save a note titled 'groceries' with the text 'milk, eggs, rice'.",
   [("mcp__notes__create_note", {"title": "~groceries", "text": "~eggs"}, '{"ok":true,"id":"n-31"}')], [])
sc("mcp_chain", ["mcp__tracker__list_issues", "mcp__tracker__get_issue", "mcp__notes__create_note"], "Look up issue 12 in project 'zinc' and save a note titled 'issue 12' containing its title.",
   [("mcp__tracker__get_issue", {"project": "zinc", "number": 12}, '{"number":12,"title":"crash on empty prompt","comments":[]}'),
    ("mcp__notes__create_note", {"title": "~12", "text": "~crash on empty prompt"}, '{"ok":true,"id":"n-32"}')], [])
sc("search_then_code", W, "Search for the population of the town of Brindlewick, then use the code tool to compute how many people that is per square km given its area of 12.5 square km. Give the number.",
   [("search", {"query": "~brindlewick"}, '[{"title":"Brindlewick - facts","url":"https://example.org/brindlewick","snippet":"Brindlewick has a population of 4,250 (2024 census)."}]'),
    ("run_code", {"code": "~12.5"}, "340.0")], ["340"])
sc("two_cities", W, "Which is warmer right now, Cairo or Reykjavik? Check both.",
   [("get_weather", {"city": "~cairo"}, '{"city":"Cairo","temp":31,"units":"celsius","sky":"sunny"}'),
    ("get_weather", {"city": "~reykjavik"}, '{"city":"Reykjavik","temp":4,"units":"celsius","sky":"windy"}')], ["cairo"])
sc("tool_error", W, "What's the weather in Atlantis?",
   [("get_weather", {"city": "~atlantis"}, '{"error":"unknown city: Atlantis"}')], ["unknown", "not find", "couldn't", "could not", "no weather", "not available", "unable", "doesn't exist", "does not exist", "not a real", "fictional", "isn't a real"])
sc("search_count", W, "Search for the Velloria Marathon 2025 results and tell me the winning time.",
   [("search", {"query": "~velloria"}, '[{"title":"Velloria Marathon 2025: results","url":"https://example.org/vm25","snippet":"Winner: T. Okafor in 2:07:41, ahead of R. Lind (2:08:03)."}]')], ["2:07:41"])
sc("code_fix", ["read_file", "run_code", "search"], "Read src/util.py and tell me the name of the function defined in it.",
   [("read_file", {"path": "src/util.py"}, "def clamp_ratio(x, lo=0.0, hi=1.0):\n    return max(lo, min(hi, x))\n")], ["clamp_ratio"])

with open(out + "/scenarios.jsonl", "w") as f:
    for x in X: f.write(json.dumps(x, separators=(",", ":")) + "\n")
print(len(tools), len(X))
