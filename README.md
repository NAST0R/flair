# flair 3.0

An **agentic** AI assistant that **writes code and works on your computer** — one agent with every tool, no modes to pick — on **DeepSeek**, **OpenAI** *or a local OpenAI-compatible server* (llama.cpp, vLLM, LM Studio), interchangeable. Runs on **Linux, macOS and Windows**.

It is the professional rewrite of the original project: same idea (an LLM that uses tools to do real things), but with a clean, token-efficient and maintainable architecture.

---

## Why it differs from the previous version

The original project fell into loops and burned tokens (a single analysis consumed ~850k tokens over 28 iterations). The causes, and how they are solved here:

| Original problem | Cause | Fix in flair 3.0 |
|---|---|---|
| Endless "name not found" loops | Indirection `analyze → guess name → read by name` | Direct tools: the model reads files instead of guessing their symbols |
| `cache_hit = 0`, ~20k tokens re-sent every turn | Compression heuristics **mutated** already-sent messages, invalidating the prefix cache | **Append-only** history: the head never changes → cache active on both providers |
| "Frankenstein" architecture (orchestrator + router + gates + budgets...) | Many patches fighting the model | **One** agentic engine and **one** agent, tools with co-located schema |
| Drift between dispatch and tool schemas | Two parallel lists to sync by hand | `Tool` = function **+** schema in the same place (`@tool`) |

---

## Architecture

```
flair/
├── config.py            Config + nested ProviderConfig, loaded from .env
│                        (context window/compaction, streaming, logging, per-model
│                        pricing with time bands, vision flags, background-job caps)
├── llm/                 LLM layer (provider abstraction)
│   ├── base.py          Types (Usage/LLMResponse/ToolCall), robust arg parsing,
│   │                    OpenAI-compatible provider (streaming, retry on transient
│   │                    errors only, normalized usage, overflow detector, HTTP
│   │                    library resolved from the installed SDK: httpx or httpx2)
│   ├── deepseek.py      DeepSeek specifics: first-party protocol on api.deepseek.com
│   │                    (thinking parameter, reasoning passback, banded pricing),
│   │                    standard-compat profile on third-party hosts
│   ├── openai.py        OpenAI: the Responses API on api.openai.com, Chat Completions
│   │                    behind any other host; reasoning models detected by name
│   ├── responses.py     Translation between flair's history and the Responses API
│   ├── local.py         Local OpenAI-compatible servers (llama.cpp, vLLM, LM Studio)
│   └── factory.py       create_provider(cfg)
├── core/                Engine, independent of the concrete tools
│   ├── tool.py          Tool, Toolset, ToolContext, ToolError, @tool
│   ├── agent.py         Append-only agent loop + COMPACTION + anti-loop +
│   │                    self-calibrating context accounting + mid-turn interjection
│   └── prune.py         Stage-0 pruning: superseded tool outputs and image attachments
├── tools/
│   ├── fs.py            Filesystem helpers + resilient edit matcher (apply_edit)
│   ├── coding.py        Files, search and commands: the core, always present
│   ├── system.py        Machine info + the switchable desktop group
│   ├── shell.py         Command execution (cmd/sh, PowerShell via temp file)
│   ├── repomap.py       Codebase outline across ~two dozen languages
│   ├── documents.py     Text extraction from DOCX/XLSX/PPTX/ODT/PDF
│   ├── images.py        Image validation/encoding for vision endpoints
│   ├── post_edit.py     Optional check run on every edited file (FLAIR_POST_EDIT_CMD)
│   ├── jobs.py          Background commands: registry, incremental output,
│   │                    optional stdin channel, process-tree termination
│   ├── subagent.py      `explore`: read-only sub-agent with an isolated context
│   ├── plan.py          Explicit step list for multi-step tasks
│   ├── memory.py        `remember`: durable notes into the system prompt
│   └── web.py           Web search + page fetch (Tavily / ddgs / DuckDuckGo)
├── agents/
│   ├── main.py          Builds THE agent: tool list and system prompt, fixed at startup
│   └── explorer.py      Builds the read-only sub-agent used by `explore`
├── prompts/             System prompt (.md), its optional sections, working-directory
│                        block and project-instructions loader
├── memory.py            Session memory (dedup, secret filtering, hard cap, sidecar)
├── checkpoints.py       Per-turn file snapshots behind /rewind and /diff
├── session_log.py       JSONL session log (per-turn usage, cost, provider/model)
├── session_store.py     Save/resume conversation state across runs
└── cli.py               CLI + REPL (rich): streaming, diff preview, cost, sessions,
                         command table, context counter, approval gate

tools/configurer.py      Standalone .env editor (stdlib + optional Tkinter), with a
                         headless `--check` validator
tests/                   Offline suite, eval harness, shared output helper
```

**One engine, one agent.** `core/agent.py` is generic: it takes a *toolset* and a *prompt*. `agents/main.py` assembles both once, at startup, and they stay the same for the whole session. There is no router and no mode to choose: a refactor, a file to find, a page to open are all requests to the same agent with the same tools. So a change of subject never replaces the system prompt or the tool list, and the **prefix cache holds across the whole conversation**. (Earlier versions had a coding agent and a general one, picked by a router at every turn: every switch sent the conversation again under a different system prompt, uncached, and a misrouted request left the agent without the tools it needed.)

- **Files and search** — `read_file` (also DOCX/XLSX/PPTX/ODT/PDF), `list_directory`, `glob`, `grep` (with optional context lines and a files-only mode), `repo_map`, `view_image` (on vision-capable endpoints).
- **Changes** — `edit_file`, `multi_edit`, `write_file`, `move_path`.
- **Commands** — `run_command`, `run_powershell` (only where PowerShell is installed), `run_background` / `job` (long commands that must not block the turn).
- **Desktop** — `open_url`, `open_path`, `open_application`, `search_files`, `clipboard_get/set`. One switch removes the whole group: `FLAIR_DESKTOP_TOOLS=false` (a server without a desktop, a shorter tool list).
- **Machine** — `system_info`, `get_datetime`.
- **Web** — `web_search`, `web_fetch`.
- **Working method** — `explore`, `plan`, `remember` / `forget`.
Everything is on by default. What is optional is decided once, at startup: a tool that is switched off is not in the list sent to the model, and the part of the prompt that explains it is not there either — the agent is never told about something it cannot use. `/tools` shows the list for the current session and names what is not in it. The agent can also just **converse**: if no tool is needed, it answers.

**Where it reads and where it writes.** A path is relative to the working directory (`--root`, by default the folder you start flair in), absolute, or `~`. **Reading works anywhere** on the computer. **Changes made with the editing tools** (`write_file`, `edit_file`, `multi_edit`, `move_path`) **stay inside the working directory**; `FLAIR_CONFINE_WRITES=false` lifts the limit. In the other direction, `FLAIR_CONFINE_READS=true` keeps the reading tools inside the working directory as well — for unattended runs where the agent should work on the folder it is given and not look around the machine. Both are guard rails against slips — a wrong path that would overwrite something elsewhere — not a security boundary: a shell command can read and write wherever your user can. The real limits are the approval gate, the permission rules and `--read-only`, described below. The agent is told what holds, in its system prompt, and a refused call says which setting lifts the limit.

Where PowerShell is installed (`powershell` on Windows, `pwsh` elsewhere) the agent has `run_powershell`: the script is written to a temporary file, executed with `-File`, and the temp file is **always removed** (success, error, or timeout) — no escaping headaches, no leftovers. Where it is not installed the tool does not exist. On Windows, multi-line commands sent through `run_command` are routed the same way internally, instead of through cmd.exe (which breaks on embedded newlines).

**Safety.** Destructive tools (`edit_file`, `multi_edit`, `write_file`, `move_path`, `run_command`, `run_powershell`, `run_background`) ask for confirmation interactively, with a **diff preview**. `--yes` / `FLAIR_AUTO_APPROVE=true` disables it.

**Three providers, one interface.** DeepSeek, OpenAI and any **local OpenAI-compatible server** sit behind the same `complete()` call; the differences (token parameter, reasoning models without `temperature`, cache fields, CoT, and for OpenAI the API itself) are isolated in minimal subclasses, and the conversation history has one format whichever provider wrote it. The `local` provider is tuned for llama.cpp's `llama-server` and friends: no API key required, honest zero pricing, and `temperature` is **not sent** unless `LOCAL_TEMPERATURE` is set — so the server's own sampling flags (the ones recommended for the model you serve) stay in charge.

---

## Installation

Requires Python ≥ 3.10.

```bash
cd Flair
pip install -e .
# optional extras (detailed RAM/CPU in system_info, portable clipboard):
pip install -e ".[extras]"
```

Then configure your keys:

```bash
cp .env.example .env
# edit .env: pick FLAIR_PROVIDER and set the matching API key
```

---

## Configuration (`.env`)

```env
FLAIR_PROVIDER=deepseek            # or: openai

DEEPSEEK_API_KEY=sk-...
DEEPSEEK_MODEL=deepseek-flash          # fast workhorse for the tool loop (sees images)
DEEPSEEK_THINK_MODEL=deepseek-v4-pro   # reasoner used for --think
DEEPSEEK_REASONING_EFFORT=max          # thinking depth for --think (ships enabled: measured best)

OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-6-luna            # fast model for the tool loop
OPENAI_THINK_MODEL=gpt-6.1-terra   # reasoning model for --think
# OPENAI_REASONING_EFFORT=medium   # depth of the --think steps ('medium' when unset)
# OPENAI_FAST_REASONING_EFFORT=low # depth of the regular loop (unset: the model's default)

FLAIR_PROVIDER=local               # local inference (llama.cpp llama-server, ...)
LOCAL_BASE_URL=http://127.0.0.1:8001/v1
LOCAL_MODEL=qwen3.6-27b            # display name; llama-server ignores it
# LOCAL_TEMPERATURE=               # unset = the server's sampling wins (recommended)
# With a 64K server context, align flair: FLAIR_CONTEXT_WINDOW=60000
# FLAIR_CA_BUNDLE=C:\certs\ca.pem  # PEM trusted for TLS (self-signed HTTPS endpoints)

FLAIR_ROOT=.                       # working directory (same as --root)
FLAIR_CONFINE_WRITES=true          # file changes stay inside it
FLAIR_CONFINE_READS=false          # true = reading stays inside it too (unattended runs)
FLAIR_DESKTOP_TOOLS=true           # open_url, open_path, open_application, search_files, clipboard
FLAIR_AUTO_APPROVE=false           # confirmation for destructive tools
```

All parameters are in `.env.example`, commented one by one — that file is the exhaustive
reference, this is only the minimum to get started. The families it covers:
generation and loop caps, context management (window, compaction ratio, stage-0 pruning
hysteresis, estimate calibration, `FLAIR_CTX_WARN`), **vision** (per-slot flags, image
downscaling, token estimate), **background jobs** (`FLAIR_BG_*`: concurrency, output buffer,
wait cap, grace periods, lifetime, retention of finished jobs), the working directory with
its perimeter and the desktop tool group (`FLAIR_CONFINE_WRITES`, `FLAIR_CONFINE_READS`,
`FLAIR_DESKTOP_TOOLS`),
tool output caps, web search, sessions and memory, safety (`FLAIR_AUTO_APPROVE`, `FLAIR_READ_ONLY`,
`FLAIR_MAX_COST`), TLS (`FLAIR_CA_BUNDLE`) and cost estimation (per-model table, plus
`FLAIR_PRICE_*` / `_PEAK` / `_THINK` overrides).

> `python tools/configurer.py` opens a standalone editor for that file — every parameter with
> its help text, type-aware inputs and validation — and `python tools/configurer.py --check`
> validates an existing `.env` without a GUI (non-zero exit on errors), which also makes it
> usable in CI.

> Model names are only **defaults** and can be overridden from `.env` or the CLI.
>
> **DeepSeek** (primary provider): thinking mode is a *parameter*, not a separate model name — and it is **enabled by default server-side**, so even the fast loop reasons at the server's default depth. The canonical fast model is `deepseek-flash` (served by DeepSeek-V4.1-Flash, and the only one of the two that accepts images); `deepseek-v4-pro` is the reasoner used for `--think`, with `DEEPSEEK_REASONING_EFFORT` (ships as `max`: field-measured to be both the cheapest and the most precise setting) and **no vision**. Flair follows the V4 thinking protocol for tool calls: the reasoning of tool-call turns is passed back to the API in subsequent requests, so the model resumes its chain of thought across steps instead of re-deriving it (providers that don't accept the field get it stripped at request time). Two opt-in deep regimes exist: `FLAIR_THINK_STEPS=all` keeps the reasoner for **every** step of a `--think` turn, and `DEEPSEEK_FAST_REASONING_EFFORT` raises the depth of the fast loop itself. The legacy names — `deepseek-v4-flash`, its vision-exp variant and the `deepseek-chat`/`deepseek-reasoner` aliases — are still accepted, but the models behind them are retired: those requests are served by V4.1-Flash and billed at the Flash price, which is what the built-in price table reflects.
>
> **OpenAI**: on `api.openai.com` Flair speaks the **Responses API**, stateless (`store: false`): it is the only one where the current models take tool calls together with reasoning — from GPT-5.4 on, Chat Completions no longer combines the two, and some GPT-6 models accept no tools there at all. The history keeps its usual format and is translated at request time; what the model produced (its reasoning, encrypted and opaque, and the phase of each message) is saved with the message and sent back unchanged, so the model keeps its thread between tool calls and every request still extends the previous one for the prefix cache. Behind any other `OPENAI_BASE_URL` (a proxy, Azure, a compatible service) Flair stays on Chat Completions; `OPENAI_API=responses|chat` forces either. Reasoning models — the `o` series and every GPT from 5 up — are detected by name, so `temperature` (which they reject) is not sent to them. Reasoning depth has two knobs: `OPENAI_REASONING_EFFORT` for the `--think` steps (`medium` when unset) and `OPENAI_FAST_REASONING_EFFORT` for the regular loop (unset: the model's own default). `OPENAI_REASONING_SUMMARY=auto` shows a summary of the reasoning; it is off by default because OpenAI may ask for organization verification before allowing it. From GPT-5.6 on, writing a prompt prefix to the cache is billed at 1.25× the input price: the cost estimate accounts for it, and `--json` reports the tokens as `cache_write_tokens`.

---

## Usage

### Interactive (REPL)

```bash
flair                          # works in the current folder
flair --provider openai
flair --root ~/projects/my-repo
```

REPL commands:

| Command | Effect |
|---|---|
| `/think <task>` | first step with the thinking model |
| `/tools` | list the tools available in this session |
| `/provider [name]` | show or switch provider (deepseek\|openai\|local) |
| `/model <name>` | switch the fast model at runtime |
| `/think-model <name>` | switch the thinking model at runtime |
| `/compact` | compact the context now |
| `/plan [on\|off]` | plan mode: the agent describes the changes without making them |
| `/permissions` | the permission rules in force for this session |
| `/context` | what is filling the context, by category |
| `/last [n]` | show the agent's last reply in full (or the n-th last) |
| `/rewind [n\|files]` | undo the file edits of the last n turns (and the conversation) |
| `/diff` | everything flair changed on disk in this session |
| `/cost` | token/cost summary for the session |
| `/save [name]` | save the session (default: current name) |
| `/load <name>` | resume a saved session |
| `/sessions` | list saved sessions |
| `/memory [clear\|forget <n>]` | show the session memory, clear it, or forget one note |
| `/remember <note>` | jot a durable note into session memory yourself |
| `/reset` | reset the conversation |
| `/root <path>` | change the working folder (reloads the project instructions) |
| `/img <path> [prompt]` | attach an image to the turn (vision endpoints only) |
| `/jobs [stop <id>]` | background jobs still running (or stop one) |
| `/help` | this help |
| `exit` / `quit` / `q` | leave the REPL |

Commands are matched on the **exact first token**: an unknown one (or a typo) is
rejected with a suggestion instead of being sent to the model as a task.

### One-shot

```bash
flair -p "open youtube for me"
flair -p "find the mp3 files in Music"
flair -p "explain how authentication works" --root ~/app
flair --think -p "refactor the parsing module to reduce complexity"
flair --yes -p "run the tests and fix the errors"        # no confirmations
flair --no-stream -p "..."                                # disable streaming
flair --log ./logs -p "..."                               # write the session log (JSONL)
flair --session my-work                                   # use/create a session (auto-saved)
flair --continue                                          # resume the last saved session
flair --model deepseek-v4-pro -p "..."                    # override the fast model
flair --think-model deepseek-v4-pro --think -p "..."      # override the thinking model
flair --image shot.png -p "what is the error in this screenshot?"   # vision endpoints
flair --version                                           # print version
```

You can always invoke it as `python -m flair ...` too.

### Headless / scheduled (cron, systemd, CI)

Flair stays a one-shot command — the OS scheduler (cron, systemd timers, Task Scheduler, CI) handles *when* to run it; Flair handles *what* to do. The flags below make a `-p` run safe and machine-readable for unattended use; the interactive REPL is unchanged.

```bash
# Read-only report to JSON, with a hard cost ceiling, on a schedule:
flair -p "summarize today's changes under ./src" \
      --read-only --json --max-cost 0.10 --root /data >> out.jsonl

echo "audit the auth module" | flair -p - --read-only --quiet   # task from stdin
```

- **`--json`** prints exactly one JSON object on stdout (and nothing else): `ok`, `stopped_reason`, `response`, `steps`, `truncated`, `usage`, `cost_usd`, `tools`, `files_changed`. On error or interruption it still emits a JSON object, so the contract is reliable. Human-oriented notes go to stderr.
- **Exit codes** reflect the outcome, not just success: `0` done, `2` max-steps, `3` loop, `4` stopped (something needed approval, or was interrupted), `5` budget exceeded, `1` error, `130` interrupted. A scheduler can branch on these.
- **`--read-only`** disables every destructive tool (write / edit / move / `run_command` / `run_powershell` / background jobs) — the agent can read, search, browse and reason, but cannot change anything. It also drops the tools that *act* on the machine without writing: launching an application, opening a file or a URL, setting the clipboard. Ideal for monitoring, reporting and audit jobs. (`FLAIR_READ_ONLY=true`.)
- **Permission rules** sit between "approve everything" and "read-only". A rule is a tool name, or `tool(pattern)` where `*` is a wildcard matched against the command (for tools that run one) or the path (for tools that act on a file). A path stands for the file it designates — relative to the working directory when the file is inside it, absolute otherwise — whatever way the model wrote it: a deny on `edit_file(secrets/*)` also stops the absolute path of the same file, and an allow on `docs/*` does not follow a link that leads out of `docs`. **`--allow RULE`** lets a call run without asking, **`--deny RULE`** forbids it — deny wins over allow and holds even with `--yes`. Both are repeatable and add to `FLAIR_ALLOW` / `FLAIR_DENY`. The rules are enforced by Flair when a tool is about to run, not by the model, and the tool list sent to the model does not change — so the prefix cache is untouched. An allow pattern never covers a command that chains, pipes or redirects: `git status; rm -rf x` does not pass for `run_command(git status*)`. Rules come only from Flair's own configuration or the command line: a cloned project cannot grant itself permissions. `/permissions` shows the ones in force.
- **`--unattended`** is for runs where nobody can answer a confirmation: a call that no allow rule covers is refused — the agent is told, goes on and reports what it could not do — instead of stopping the whole run at the first question. (`FLAIR_UNATTENDED=true`.) Typical combination: `--unattended --allow "run_command(git status*)" --deny web_fetch`.
- **`--max-cost <usd>`** is a hard ceiling on the **session** cost: when the cumulative spend reaches it, the run stops (`stopped_reason: "budget"`) before the next paid call — no surprise bills. (`FLAIR_MAX_COST`.) Combined with the existing `--max-steps` (60 by default), runaway loops are bounded both ways.
- **`--events`** is `--json` with progress: one JSON line per tool as it happens — `{"type": "tool_start", "name": …, "args": …}` and `{"type": "tool_result", "name": …, "ok": …, "output": …}` — and at the end the same object `--json` emits, marked `"type": "result"`. Whatever drives Flair can show what the agent is doing instead of waiting in silence.
- **Hooks** run your own commands at fixed points of the loop, with the event as JSON on stdin: `FLAIR_HOOK_PRE_TOOL` before every tool call (exit code 2 **blocks** it, and what the command prints is the reason given to the model), `FLAIR_HOOK_POST_TOOL` after every tool that ran, `FLAIR_HOOK_STOP` at the end of every turn. Use them for an audit log, a notification when a long turn ends, or a check a permission rule cannot express. A hook that fails or exceeds 30 seconds is logged and ignored. Like permission rules, hooks come only from Flair's own configuration.
- **`--quiet`** (`-q`) prints only the final answer. **`-p -`** reads the task from stdin.

For unattended runs prefer **stateless** invocations (no `--session`): two scheduled runs sharing one session file would race on it.

---

## Professional features

**Streaming.** The answer (and intermediate text) appears as it arrives. Disable it with `--no-stream` or `FLAIR_STREAM=false`.

**Parallel tool execution.** When the model requests several tools in one turn and they are **all read-only** (reads, searches, `repo_map`, `web_fetch`/`web_search`, `explore`), Flair runs them concurrently instead of one after another — a real latency win when the batch is I/O-bound (e.g. five 200 ms fetches finish in ~200 ms, not ~1 s). Safety is preserved by construction: batches containing any **destructive** tool (write / edit / `run_command`), or a single tool, stay strictly sequential, so the approval gate and write-ordering are never raced. The output is identical to sequential execution — same results, appended in the original tool-call order — only faster; workers run pure tool logic with an isolated context (no shared state, no interleaved output, exact usage accounting). Disable with `FLAIR_PARALLEL_TOOLS=false`; cap the worker count with `FLAIR_PARALLEL_TOOLS_MAX`.

**Session persistence.** Close Flair and pick up exactly where you left off. `--session <name>` uses (or creates) a named session that auto-saves after every turn; `--continue` resumes the most recent one. In the REPL, `/save`, `/load`, and `/sessions` manage them by hand. A session stores the full conversation plus cumulative usage, as JSON under `FLAIR_SESSION_DIR` (default `~/.flair/sessions`). Writes are **atomic** (temp file + rename), so a crash mid-write or two concurrent runs never leave a truncated file. Secrets are never saved — only chat messages.

**Session memory.** Durable facts, orthogonal to the conversation: the agent jots down non-obvious, long-lived knowledge (the project's test command, conventions, constraints, user preferences) with the `remember` tool — one concise line per note. Notes live in the **system prompt** next to the project instructions, i.e. in the stable, **cached** prefix: after the first call they cost cache-hit prices, and an empty memory injects nothing at all. Because compaction and pruning only ever touch the message history, memory is **lossless by construction** — a fact survives any number of compactions verbatim, and `/reset` keeps it too. Notes follow the session: `/save` persists them as a human-editable sidecar (`<name>.memory.md`) next to the session JSON, `/load` restores them. Guardrails are deterministic (no LLM calls): duplicate notes are refused, obvious credential patterns are rejected, and a **hard cap** (`FLAIR_MEMORY_MAX_CHARS`, ~1k tokens by default) refuses further notes instead of silently evicting — pruning is the user's call via `/memory` (list) and `/memory clear`, or by editing the sidecar. Disable everything with `FLAIR_MEMORY=false` (the tool is not even registered).

**Runtime switching.** Change provider or model mid-conversation without restarting: `/provider openai`, `/model <name>`, `/think-model <name>`. Histories are preserved; pricing re-aligns automatically.

**Context counter + manual compaction.** The estimated context travels with the output you already see: appended to every tool line, in the reasoning spinner and in the REPL prompt (`45k/65k`), and summarized after each turn (`context · 68% of the compaction threshold (45k/65k, window 80k)`). The reference is the **compaction threshold**, not the window — with a 0.82 ratio on 80K, compaction starts at 65K, and showing 80K would make an imminent limit look far away. Past `FLAIR_CTX_WARN` (85% of the threshold by default, 0 disables it) Flair says so once per turn, in time to interrupt and ask for a summary yourself before the automatic compaction — which on a local model can take minutes. `/compact` compacts on demand.

**Codebase map.** `repo_map` returns a compact outline of the project — for every source file, its top-level definitions (functions, classes and signatures) — in a single call. The model uses it to orient itself cheaply instead of issuing many `list_directory`/`grep`/`read_file` calls, which both **lowers token usage** on real repositories and improves navigation. It is always generated fresh from the current files (never stale) and size-capped. Python is parsed with `ast` (accurate); around twenty other languages — JS/TS, Go, Rust, Java, C#, C/C++, Ruby, PHP, Swift, Kotlin, Scala, shell, Lua, Dart, Elixir, and more — are covered with per-language patterns, so it works on virtually any codebase.

**Read-only explorer sub-agent.** `explore` delegates a research question ("where and how is X implemented?", "which files handle Y?") to a **sub-agent with its own isolated context** and a **read-only** toolset (`repo_map`, `list_directory`, `glob`, `grep`, `read_file`, `view_image`, plus web — no background jobs: the registry belongs to the parent). The sub-agent does the heavy reading in its own conversation and returns only a concise synthesis, so the parent agent's context stays lean — **lowering token usage** on large tasks while adding a focused-investigation capability. It is safe by construction: it cannot edit files or run commands, it cannot recurse (it does not have `explore` itself) and it is bounded by `FLAIR_EXPLORER_MAX_STEPS`. Its token usage is rolled into the session total, so cost stays accurate. If the model never calls it, behaviour is unchanged.

**Explicit plan (`plan`).** For multi-step tasks the model opens with a short, structured TODO list and rewrites it as it goes (`da_fare` / `in_corso` / `fatto`). A visible plan is the standard countermeasure to *flailing* — the real token killer, where a task takes 25 steps instead of 12 — and improves reliability on long tasks. The tool is stateless (each call rewrites the full list), tolerant of model quirks (plain strings, English statuses, JSON-string arrays), capped in size, and shown in full in the CLI. The compaction summarizer is instructed to preserve the current plan and step states.

**Robust tool arguments.** Beyond coercing wrong types from each tool's schema and tolerantly dropping invented keys, a missing **required** argument now yields an *actionable* error instead of an opaque failure: it names what's missing and any ignored keys, and when one looks like the intended parameter it suggests it (e.g. `filename` → `path`). It only flags arguments the function genuinely requires (no default), so there are no false positives. This shortens the recovery when a model omits `path` or uses the wrong key name on a long edit — fewer wasted round-trips.

**Resilient `edit_file` / `multi_edit`.** Matching `old_string` is not purely literal: it cascades through *exact → outer whitespace ignored → line-ending tolerant → indentation tolerant* (re-indenting the new block to the correct level automatically). If the match is not unique it returns a clear error inviting a re-read of the file, instead of failing opaquely. When it uses a fallback it says so (`[match: indentation tolerant]`). `multi_edit` applies several edits to one file in a single, **atomic** call (if any edit fails, the file is left untouched) — fewer round-trips and tokens.

**Document reading.** `read_file` also extracts the text of the most common document formats — **DOCX, XLSX, PPTX, ODT** (pure stdlib: they are ZIP+XML) and **PDF** via **pypdf** (a light, pure-Python dependency with no transitive packages — PDF is a minefield of edge cases and reinventing it is not worth it). A quality gate still refuses scanned/image-only or unreliable extractions, and encrypted PDFs, with an honest, actionable message instead of feeding garbage to the model; any unexpected extractor failure degrades to a clean tool error, never a stack trace. Extraction feeds the standard `read_file` pipeline, so paging (`offset`/`limit`), the honest header (which declares the format) and the continuation hint work unchanged. Text **edits on document files are refused** with an explanation — they would corrupt the binary.

**File creation.** `write_file` creates whole files and intermediate folders; `edit_file` makes targeted changes. The agent can therefore both **create** and **modify**.

**Diff preview + "always allow".** Before every destructive operation (when confirmations are on) Flair shows a **colored diff** of what will change (for `edit_file`/`write_file`) or the command (`run_command`). At the `[y]es / [n]o / [a]lways / [s]top` prompt, `a` stops asking **for that tool** for the rest of the session (so a long run of commands isn't interrupted at every step), and `s` **stops the whole agentic flow** and returns control to you — the interruption is recorded in the conversation, so the agent knows exactly where it was stopped and can pick up from there on your next message. You can also answer with a sentence («no, use port 8080»): the decision *and* your message reach the model as the tool result (see *Talk to the agent while it works*). If an `edit_file` match would fail, the preview says so up front instead of showing an empty diff.

**Project instructions.** If the root contains an `AGENTS.md` (or `FLAIR.md`, `CLAUDE.md`, `.flair.md`) file, its content is loaded into the agent's prompt: conventions, build/test commands, constraints. `/root` reloads it on the fly.

**Web search & fetch.** The `web_search` tool works out of the box: the **`ddgs`** metasearch library is a bundled dependency, so key-free web search is available right after `pip install -e .` (it handles search engines' anti-bot protections — the most reliable key-free option). If `TAVILY_API_KEY` is set, Tavily is used first (most reliable overall). The tool also falls back to a best-effort DuckDuckGo scrape and the Instant Answer JSON API. Keyless engines can occasionally rate-limit automated requests; if a search returns empty, retry after a few seconds or set a Tavily key. The companion `web_fetch` tool downloads a page and returns its readable text, so the agent can actually **read** a result, not just list it. The agent uses them for everyday lookups and, when it works on code, to fill the gaps it cannot infer from the project's files (the codebase stays the source of truth). On error both return a clear message — never an exception.

**Session logging.** With `--log <folder>` (or `FLAIR_LOG_DIR`) every turn is written to `session-<timestamp>.jsonl` (task, response, tools used, usage) and internal events to `flair.log` — useful to analyze where tokens go.

**Two SDK generations, one code path.** The openai SDK moved from `httpx` to `httpx2` in 3.0 — separate exception hierarchies — so flair resolves the HTTP library the *installed* SDK actually uses (for the custom-CA client) and treats the raw `TransportError` of both as transient. The suite is verified green on openai 1.90 (the minimum: the oldest SDK whose Responses API types match), on the last 1.x, on 2.x and on 3.x. After a `git pull` that raises the minimum, run `pip install -e .` again: flair says so at startup if the installed SDK is too old.

**DeepSeek on any host.** The deepseek slot is endpoint-agnostic: point `DEEPSEEK_BASE_URL` at the official API or at any OpenAI-compatible host serving the open weights (OpenRouter, DeepInfra, ...) and flair adapts the dialect automatically — full first-party protocol (reasoning passback, thinking parameter, peak/off-peak billing) on `api.deepseek.com`, standard-compat profile elsewhere (reasoning stripped at request time, no proprietary extras, flat pricing via `FLAIR_PRICE_*`); vendor slugs like `deepseek-ai/DeepSeek-V4-Flash-0731` are recognized for thinking and pricing. Detection is by exact hostname with an explicit override (`FLAIR_DEEPSEEK_FIRST_PARTY=true|false`, default auto), the compat profile is announced at startup (never a silent downgrade), and a one-shot retry drops the reasoning passback if an unknown endpoint rejects it.

**Vision on capable endpoints.** Flip the per-slot flag (`LOCAL_VISION` / `DEEPSEEK_VISION` / `OPENAI_VISION`) when the endpoint accepts images — e.g. llama-server with its mmproj projector — and flair becomes multimodal both ways: you attach with `/img <path> [prompt]` (or `-p "..." --image path.png` in one-shot), and the **agent itself** can look at files with the `view_image` tool (screenshots, diagrams, UI mockups) whenever a task calls for it. Tool results are text-only by protocol, so the image travels as a user message attached right after the tool confirmation — append-only, prefix cache intact. Every image is validated BEFORE it enters the conversation (extension, size cap, content magic bytes, and — with Pillow — real decodability), and if a valid image still gets rejected by the endpoint, the poisoned attachment is neutralized to a text placeholder so the session self-heals instead of dead-ending. Images are counted at a fixed token estimate for the context meter (`FLAIR_IMAGE_TOKENS`), summarized as placeholders during compaction, and downscaled before sending when Pillow is installed (`FLAIR_IMAGE_MAX_SIDE`, optional dependency). On blind endpoints everything degrades explicitly: tool and command refuse with an actionable message, never a silent failure.

**`.env` configurator (optional GUI).** `python tools/configurer.py` opens a standalone editor for the `.env` file — every parameter with its help text, type-aware widgets, validation (bounds, unknown providers, cross-field checks) and a preview of the exact text that will be written; comments, layout and line endings are preserved byte for byte, and unknown keys are never touched. `python tools/configurer.py --check [path]` runs the same validation headless (non-zero exit on errors) and needs no Tkinter. Stdlib only.

**A context counter you can act on.** The estimated context travels with the output you already see — appended to each tool line, in the reasoning spinner and in the REPL prompt — measured against the **compaction threshold**, not the window (with a 0.82 ratio on 80K, compaction starts at 65K, and showing 80K would make an imminent limit look far away). Past `FLAIR_CTX_WARN` (85% of the threshold by default) flair says so once per turn, in time to interrupt and ask for a summary yourself — which matters on local models, where automatic compaction can take minutes.

**Undo, review, and know what fills the context.** Before every write made by its own tools, Flair snapshots the previous content of the file — once per file per turn — so `/rewind` puts the files back as they were before the last turn (`/rewind 3` for the last three, `/rewind files` to leave the conversation alone), and `/diff` shows everything Flair changed on disk in this session. Rewinding the conversation *shortens* it rather than rewriting it, so what remains is a prefix of what was sent and the prefix cache still holds; if a compaction happened in between, only the files are rewound, and Flair says so. The limits are stated, not hidden: only files written through Flair's tools are tracked (not what a `run_command` changes), and checkpoints live in the process. `/context` breaks the context down — system prompt, tool schemas, messages by role, and the heaviest tool results — against the compaction threshold, so you can see *what* to free, not only how much.

**Check every edit.** Set `FLAIR_POST_EDIT_CMD` (for example `ruff check --quiet {path}`) and Flair runs it on every file the agent edits; the output reaches the model **only when the command fails**, appended to the tool result, so a syntax or lint error is seen in the same step it was introduced — and a clean file costs nothing.

**Your own commands.** A Markdown file in `.flair/commands/` (project) or `~/.flair/commands/` (personal) becomes a REPL command: `review.md` is `/review`, and `$ARGUMENTS` in the file receives the rest of the line. Built-in commands always win, and `/help` lists the custom ones it finds.

**Forget one note, not all of them.** `/memory forget 3` (the number shown by `/memory`) or `/memory forget staging` (a fragment matching a single note) removes one note; an ambiguous fragment is refused with the candidates listed, never resolved by guessing. The agent can do the same with the `forget` tool when a note turns out to be obsolete or wrong — by text only, because the notes in its instructions are not numbered and, after a removal mid-session, no longer match the real list. As with `/remember`, the system prompt is never rewritten mid-session (the **prefix cache is untouched**): the removal reaches the model in your next message or in the tool result, telling it to disregard the note until the next session boundary refreshes its instructions.

**When the prompt is processed again, Flair shows the measurement.** Every request should extend the previous one, so the endpoint only processes what is new. The endpoint itself reports how many prompt tokens it reused from its cache, and Flair watches that number: when most of a prompt had to be processed again, a line after the turn says how many tokens and in how many requests — `cache · 78k prompt tokens were processed again in 1 request (…)`. In brackets, as a hint, what had changed on Flair's side (the system prompt changed, the conversation was rewritten, a side request ran in between); if nothing had, it says so — the endpoint simply did not reuse its cache. Nothing is reported on inference alone: a request that differs from the previous one but is served from cache stays silent, and an endpoint that never reports cache figures is never accused.

**Plan mode.** `/plan` puts the session in plan mode: the agent can read, search and explore, but edits and commands are refused, and it answers with a precise plan instead. `/plan` again (or `/plan off`) lets it execute. The refusal happens when a tool is about to run — the tool list and the system prompt do not change, so the **prefix cache is untouched** — and the model is told in your next message, so it does not waste a step trying. The prompt shows `plan` while it is on, and it holds regardless of `FLAIR_AUTO_APPROVE`.

**The agent knows where it is.** The agent (and the `explore` sub-agent) is told the working directory in its system prompt, and that "this folder" or "here" means that directory — so "there is a manual in this folder" makes it list the folder instead of searching the whole computer. Every file tool accepts paths relative to it (`.` is the folder itself), and the same block says what can be read and where changes are allowed. The path is stable for the whole session, so it costs nothing in cache; `/root` updates it, and the rebuilt agent keeps the session state — memory, background jobs, checkpoints, plan mode.

**Slot pinning for llama-server.** A slot keeps the evaluated prompt in its KV cache. A request with a different prompt on the same slot — the `explore` sub-agent, the fallback summary — replaces it, and the next step of the conversation starts from zero. With `LOCAL_SLOT_MAIN` and `LOCAL_SLOT_SIDE` set to two different slots, Flair sends the conversation and the side requests to separate ones (`id_slot`). The server must have at least two slots (`--parallel 2`, and `--kv-unified` so they share the context instead of halving it); with a single slot every id selects the same one. Unset, nothing is sent.

**Long command output is kept, not lost.** When a command prints more than `FLAIR_CMD_MAX`, the result is truncated as before, but the full output is saved under `.flair/cmd-output/` in the working directory, and the result says where. The agent reads the range it needs or greps the file instead of running the test suite again. The folder ignores itself in git, keeps the last 20 outputs, and is skipped by project-wide searches.

**Multi-line messages and history.** A line containing only `"""` opens a block: everything you type or paste after it belongs to the same message, until a closing `"""`. It works the same on every platform, and `Ctrl-C` inside a block cancels it without leaving the REPL. On Linux and macOS the prompt also has line editing and a history that survives across sessions (arrow keys; kept in `~/.flair/history`, readable only by you). That part relies on Python's `readline`, which does not exist on Windows: there the console keeps offering its own in-session history, as before. No dependency is added, and none of this is loaded in headless runs.

**Read past replies in full.** When a session is resumed, the recap shows the last few exchanges shortened to one line each. `/last` shows the agent's last reply in full, `/last 3` the third from the end — only the replies, not the intermediate messages that accompany a tool call. It is read-only: no model call, conversation and cache untouched. Replies already compacted into the summary cannot be expanded, and `/last` says so.

**`/remember` reaches the model at once.** A note you add with `/remember` is stored in the session memory *and* delivered to the model in your **next message**, prefixed to what you type — so it is visible in the same session, not only after a reload. The system prompt is never rewritten mid-session and the note travels inside a new message, so the **prefix cache is untouched**; it is a prefix rather than a separate message because two consecutive user messages are rejected by some local chat templates. At the next session boundary (start, `/load`, `/root`) the note moves into the system prompt as before, without being delivered twice. In a session that was never saved, the confirmation says plainly that the note lasts until you exit — `/save <name>` keeps it.

**The counter can talk to the model too.** With `FLAIR_CTX_TELL_MODEL=true` the same figures (and the threshold warning, once per turn) are appended to the **last tool result of each step**, so the agent can decide by itself when to write down what matters instead of discovering it after the compaction summarized it. The placement is the whole design: that message has just been produced and not yet sent, so nothing the endpoint already saw is rewritten and the **prefix cache is untouched** — putting the figure in the system prompt, or in a message regenerated every round, would cost a full cache miss per step. In turns without tool calls there is nothing to append to and the line does not appear. Off by default. When a compaction happens, the notes written before it are removed from the messages it keeps — they describe a context that no longer exists — and the summary says the compaction just happened, with the current figure; without this, the first step after a compaction still read «18k of 16k» and kept behaving as if the context were full. Compaction rewrites everything after the system prompt anyway, so this costs nothing in cache.

**Talk to the agent while it works.** At the approval gate you are not limited to yes/no: answer with a sentence («no, use port 8080») and the decision *plus your message* reach the model as the tool result — the place it reads anyway, so a refusal becomes a course correction instead of a wall. And a `Ctrl-C` mid-turn no longer only aborts: it offers **stop / continue / type a message**, and your message is appended as a user message right after the tool results — append-only, tool pairing intact, prefix cache untouched. In headless runs (`-p`, pipes) nothing is asked and `Ctrl-C` keeps its old meaning.

**Preserve thinking on local models.** A reasoning model that cannot see its own earlier reasoning starts every step from scratch — it sees the tool calls it made but not why, and re-derives the task each time (“the user is asking X…”). Flair now sends the reasoning of the previous steps back to a local server, exactly as it was received (`LOCAL_KEEP_REASONING`, on by default), including that of final answers. The server must keep it as well: start llama-server with `--reasoning-preserve`, or pass `preserve_thinking:true` in the template kwargs — otherwise it is dropped there. It costs context, since the reasoning stays in the conversation; in exchange each prompt continues from what the server just generated. An endpoint that rejects the field gets one retry without it, and Flair stops sending it for the session.

**An interrupted turn can be continued cheaply.** When `Ctrl-C` stops the model while it is still generating, Flair records a one-line reply on its behalf before whatever comes next. The interrupted prompt ended with the header of the agent's reply, which is where the endpoint has its saved state; a user message placed right after the question would make the next prompt diverge a few characters *before* that point. Hybrid-attention models (the Qwen 27B family on llama.cpp) cannot step back without a saved state, so they would process the whole prompt again — 90k tokens instead of one or two thousand. With the short reply in between, the next prompt has the same shape as after a turn that ended on its own. It also keeps the roles alternating, which strict chat templates require. Whether the endpoint keeps its state after a cancelled request is up to the endpoint; the `cache ·` line after the turn shows the measured outcome.

**Long commands in the background.** A scan, a full build or a long test suite no longer blocks the turn: `run_background` starts it and returns a job id, the agent keeps working, and reads the output when it wants with `job(action="check")` — which returns **only what is new** since the last check (add `wait_seconds` to block briefly instead of polling in a loop). `job(action="list")` shows every job, `job(action="stop")` terminates one, and a command that must READ from stdin can be started with `stdin=true` and then fed with `job(action="write")` / `job(action="close_stdin")` — opt-in on purpose, because with the channel open a program waiting for input keeps waiting, while by default it gets end-of-input immediately and proceeds, and `/jobs` gives you the same view when the turn comes back to you. Jobs are session-scoped and flair terminates the whole **process tree** of every job on exit — normal exit, one-shot, unhandled error or `atexit` — so nothing is left running behind; finished jobs are reaped (no zombies, no leaked pipes). Finished jobs stay in the list only for a while — the most recent ones are kept (`FLAIR_BG_KEEP_FINISHED`), older ones are dropped and counted, and a job's buffer is freed as soon as its output has been read in full: a long session accumulates neither stale rows in the context nor megabytes of old output. Output is capped per job (`FLAIR_BG_*` knobs), the management tool is exempt from the repeated-call loop detector (polling a job is its job), and the whole family disappears in `FLAIR_READ_ONLY` mode. Not for interactive or full-screen programs (top, vim): they get a pipe instead of a terminal — the agent is told so in its own instructions.

**Self-calibrating context accounting.** The part of the context already sent is measured exactly (the `prompt_tokens` of the last reply); only the suffix appended since is estimated, and flair learns the real chars-to-tokens ratio of the current session from the requests themselves — dense code tokenizes worse than prose, and a static estimate makes the compaction threshold look further away than it is. The learned factor is bounded and can be turned off (`FLAIR_CTX_CALIBRATION=false`). Stage-0 pruning also drops superseded image attachments (same files attached again later), the heaviest thing a context can carry.

**Model-aware cost tracking + budget warning.** Every request is priced with the rates of the model that actually served it (fast and thinking steps in the same turn are each billed correctly — validated against the provider dashboard) and accumulated into the displayed cost; since DeepSeek's 2026-08 peak/off-peak billing, each request is also priced in its own time band (peak = 01:00-04:00 and 06:00-10:00 UTC at 2x). The price table is overridable via `FLAIR_PRICE_*` (plus `FLAIR_PRICE_*_PEAK` for the peak band, and `FLAIR_PRICE_*_THINK` for the requests served by the thinking model — needed when fast and thinking sit on different third-party hosts), and the `FLAIR_MAX_COST` hard cap brakes on this real spend. Set `FLAIR_COST_WARN=<usd>` to get a one-time warning when a session's estimated cost crosses that threshold.

---

## Token efficiency (without being stingy)

- **Prefix cache** always active (append-only history) → repeated input costs ~1/10 on both providers. The status line shows the cache-hit %.
- **Context compaction**: when the context exceeds a threshold (a fraction of the model window, default 75%), the older part is summarized into **one** message and the run continues with a new, stable prefix. You pay the cache miss **once per compaction**, not every turn — unlike naive agent loops that invalidate the cache every turn. Context size is measured exactly from the API's `prompt_tokens` (no tokenizer to install). Before summarizing, a free deterministic **stage 0** prunes provably-superseded tool outputs — duplicates of identical calls, reads of files later overwritten by a full `write_file`, and partial reads covered by a later full read — replacing them with a short stub (tool-call pairing stays intact, the freshest occurrence always survives). If pruning alone brings the context back under the threshold **with real margin** (`FLAIR_PRUNE_HYSTERESIS`, default 10% of the window), the LLM summary is skipped entirely: space is reclaimed **without** trading detail for a summary — while a borderline prune proceeds straight to compaction, so the (already paid) prefix-cache break is paid **once**, not twice in a few steps. Disable with `FLAIR_COMPACT_PRUNE=false`. The summarization call itself is **cache-friendly**: the summarize instruction is appended to the conversation as-is (same system prompt, same byte-identical history, same tool schemas), so the provider reuses the cached prefix and the whole history is billed at cache-hit rates instead of being re-sent as a fresh prompt (~5-30x cheaper per compaction depending on how much the legacy render would have truncated, and the summarizer sees full tool outputs instead of truncated stubs); the summarize call also sends `tool_choice="none"`, so a thinking model cannot answer the instruction with a tool call — the failure mode that used to push every local-model compaction onto the lossy fallback; on an anomalous reply or overflow it still falls back to the legacy compressed render. If the provider still reports an overflow, Flair prunes, compacts aggressively and retries once. Prefix-cache breaks are counted per session (`/cost`, JSONL log), and the forced final answer (step cap / loop) keeps the tool schemas in the request while forbidding calls, so it no longer pays a full cache miss just to ask for text.
- **Targeted thinking**: with `--think`, the reasoning model is used on the **first** step (planning); the tool loop continues with the fast, cheap model, **inheriting the preserved reasoning chain** (V4 passback) instead of re-deriving it. Opt-in: `FLAIR_THINK_STEPS=all` keeps the reasoner for the whole turn.
- **Targeted tool output**: files read with `offset`/`limit`, grep/commands truncated with a hint to narrow down.
- **One agent, one prefix**: there is no router and no second agent. A change of subject ("fix this test" → "open the docs page" → "ok, go on") is one more message on the same system prompt and tool list: nothing is processed again because of *what* you asked, and no model call is spent deciding who should answer.
- **Resilient edit_file**: no "old_string not found" loops caused by whitespace/indentation (see above) → fewer wasted attempts.
- No aggressive budget: the only brake is the repeated-identical-call detector, which leads to a **clean finish** instead of a loop.

---

## Extending

**Add a tool** — a decorated function; the schema sits right next to it:

```python
from flair.core.tool import ToolContext, tool

@tool(
    "screenshot",
    "Capture a screenshot and save it.",
    {"type": "object",
     "properties": {"path": {"type": "string", "description": "Where to save the PNG."}},
     "required": ["path"]},
    destructive=False,
)
def screenshot(ctx: ToolContext, path: str) -> str:
    ...
    return f"✓ Saved {path}"
```

Then add it to the `TOOLS` list of the right module (`tools/coding.py`, `tools/system.py` or
`tools/web.py`; `DESKTOP_TOOLS` in `tools/system.py` for the switchable desktop group). Nothing
else to touch: dispatch and schema are automatic. The decorator takes
three flags that the engine acts on: `destructive` (approval gate, and the tool disappears in
`--read-only`), `stages_media` (the tool hands an image to the loop, so it runs on the shared
context and never in a parallel worker) and `background` (the tool manages long-running
processes: the whole family drops in `--read-only`, and the non-destructive member is exempt
from the repeated-call loop detector, since polling a job is its job).

**Add a configuration knob** — read it in `config.py` and add it to the catalogue in
`tools/configurer.py`: a test checks the two in **both** directions, so a variable read by
`config.py` but missing from the catalogue (or the reverse) fails the suite. Document it in
`.env.example` too — that is where users look.

**Add a REPL command** — one entry in the `_COMMANDS` table in `cli.py` (name, how it is
written in the help, what it does, handler method). Dispatch, `/help` and the README table all
derive from that single source.

**Add a provider** — subclass `OpenAICompatProvider` (set `token_param` and `reasoning_regex`) and register it in `llm/factory.py`. A provider that does not speak Chat Completions overrides the transport, as `llm/openai.py` does for the Responses API: `_build_params`, `_send`, `_normalize`, `_complete_stream`.

---

## Tests

Offline suite (no network, fake provider) with **1300+ assertions**, run as a plain script or
under pytest. It covers, beyond the obvious: the **real provider request path** (parameters
actually sent: `max_tokens` vs `max_completion_tokens`, `temperature` omitted on reasoning
models, DeepSeek V4 thinking via parameter, `tool_choice="none"` on text-only completions,
retry on transient errors only, both HTTP libraries of the SDK), **endpoint profiles** of the
deepseek slot (first-party vs third-party, hostname detection, override, one-shot retry),
**streaming assembly** and the fallback that never duplicates emitted output, **compaction**
(summary on the cached prefix with its fallbacks, stage-0 pruning with hysteresis, mechanical
read-inventory, prefix-break counting) and overflow recovery, the **self-calibrating context
estimate**, **pricing** (per-model attribution, DeepSeek time bands, `_PEAK`/`_THINK`
overrides), the resilient `edit_file` matcher and **atomic `multi_edit`** (including invisible
characters and typographic folding), **actionable missing-argument errors**, **parallel tool
execution** (ordered append, exact delegated-usage accounting, destructive batches sequential,
shared registries by reference), `repo_map` across ~two dozen languages, the read-only
**`explore`** sub-agent, `plan`, web **search**/**fetch**, **session persistence** and
**session memory** (dedup, secret filtering, hard cap, prompt injection only at boundaries),
the **single agent** (one prompt and one tool list whatever is asked, the read and write
perimeters with their switches, tool groups that leave the prompt together with their tools),
`grep` context/files-only modes, root-confined `move_path`, **honest `read_file` headers**,
**document extraction**, **vision** (multipart content, staged attachments, pre-send
validation, poisoned-attachment neutralization, image pruning), **background jobs** (dispatch,
incremental output with a read cursor, bounded waits, process-tree termination with SIGKILL
escalation, no orphans on any exit path, retention, opt-in stdin channel), the **approval gate
with messages** and **mid-turn interjection**, the **context counter and its warning**, the
**REPL command table** (exact-token dispatch, unknown-command suggestions, help derived from
the same source), **headless execution** (exit codes, `--json` contract, read-only filtering,
hard cost budget), the **`tools/configurer.py`** catalogue kept in parity with `config.py` in
both directions, and guards that keep the **English surface** honest (tool outputs, log
messages, prompts) and the platform-specific branches type-safe.

Discipline that keeps it green on every platform: the environment of the machine is not part of
the test (run it from a directory without a `.env`), child processes are single-line
`sys.executable -c` scripts synchronized on sentinels rather than sleeps, no assertion depends
on *where* a job's output lands or on line endings, and temp roots are always resolved.

```bash
python tests/test_smoke.py        # direct runner
pytest -q                         # alternatively (dev extra)
```

For lint and type-check (`dev` extra):

```bash
ruff check flair tests tools
mypy flair tools
mypy --platform win32 flair tools    # the POSIX/Windows branches are checked both ways
```

CI runs all of the above on **ubuntu-latest** (Python 3.10 and 3.12) and on **windows-latest**:
a good part of the code has `os.name == "nt"` branches (cmd quoting, PowerShell via temp file,
process-tree kill, terminal encoding) that Linux never executes.

### Eval harness

`tests/evals/` runs end-to-end tasks against a **real** agent and checks the outcome deterministically, reporting pass/fail, steps, tokens and cache-hit per task — so a change can be measured rather than guessed. It needs the same API keys as flair.

```bash
python tests/evals/run_evals.py              # run all tasks (live)
python tests/evals/run_evals.py --list       # list tasks
python tests/evals/run_evals.py --self-test  # exercise the runner with no network
```

> Note: comments, docstrings and test labels are intentionally in Italian (a documented maintainer choice); everything user- and model-facing — system prompts, tool schemas and outputs, the CLI and runtime messages — is in English. The agent always replies in the user's language.

---

## License

Released under the MIT License. See [`LICENSE`](LICENSE) for details.
