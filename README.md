# Tele AI Agent

A Telegram assistant backed by a local model. It keeps a per-user conversation in SQLite so a
restart does not lose context, and answers two kinds of lookup through code, not through the
model: current weather for a city, and a stock symbol that is still a placeholder.

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Version](https://img.shields.io/badge/version-0.3.0-blue)](https://github.com/Varun-ai07/tele-ai-agent/releases)
[![Tests](https://img.shields.io/badge/tests-offline%20suite-brightgreen)](tests/)
[![Models](https://img.shields.io/badge/models-local%20Ollama-black)](https://ollama.com)

```
Telegram -> dispatcher -> routing
   weather -> OpenWeatherMap API
   stock   -> placeholder
   chat    -> SQLite history -> Ollama
```

This is a small project on purpose. The README describes what the code does today, including the
parts that are placeholders.

## At a glance

| Part | Choice |
| --- | --- |
| Bot framework | `python-telegram-bot` 22.8, async end to end |
| Chat model | any Ollama model, `llama3.2` by default |
| State | one SQLite file, per-user history |
| Lookups | OpenWeatherMap (needs a key), stock (placeholder) |
| Python | 3.12 |

## Quickstart

This README documents version 0.3.0, which is published on the `release/0.3.0` branch. `main`
still holds the earlier build, without the fixes described below, so clone the branch rather
than `main`:

```bash
git clone -b release/0.3.0 https://github.com/Varun-ai07/tele-ai-agent.git
cd tele-ai-agent
```

Check `pyproject.toml` says `version = "0.3.0"`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and put your bot token in it. In a second terminal,
start Ollama and pull the model. Then run the bot:

```bash
ollama serve
ollama pull llama3.2
python main.py
```

Message the bot, send `/start`, then anything.

### Run it with no credentials

Both of these work with no token, no model server and no weather key:

```bash
python main.py --check   # validate config and handler wiring, then exit
python main.py --demo    # replay a scripted conversation, print a transcript
```

`--demo` drives the real `Application`, the real handlers and a real SQLite file. It stubs only
the three network edges: the Telegram bot, the model and the weather API. It runs the
conversation twice against the same database file to show that state survives a restart.

## What it does

Every text message is routed by its leading keyword.

| Message looks like | What happens |
| --- | --- |
| `weather in <city>`, or "what's the weather in Paris?" | Calls OpenWeatherMap, replies with condition, temperature and humidity. Needs `WEATHER_API_KEY`. |
| `stock ... <symbol>` | Replies `Stock lookup for '<SYMBOL>' is not configured yet.` A placeholder, not a quote. |
| anything else | Sends the message plus stored history to the model and replies with the answer. |

`/start` clears the user's history and greets them. `/help` lists the commands.

The routing is code, and the model never chooses a tool. Weather routing understands plain
phrasing on purpose: asked "what's the weather in Paris?", the 0.5B test model produced a
refusal, a paragraph of Parisian climate averages, and an invented "sunny, 15-25C" on three
consecutive runs, and never the actual weather. Routing that sentence to the weather client
makes the answer real and repeatable.

## Configuration

Everything comes from the environment, optionally loaded from `.env`. Missing or malformed
values fail at startup with the variable named, instead of at the first request.

| Variable | Default |
| --- | --- |
| `TELEGRAM_BOT_TOKEN` | required to run, not needed for `--check` or `--demo` |
| `WEATHER_API_KEY` | unset, weather then answers "not configured" |
| `OLLAMA_BASE_URL` | `http://localhost:11434` |
| `OLLAMA_MODEL` | `llama3.2` |
| `LLM_TEMPERATURE` | `0.4` |
| `OLLAMA_NUM_PREDICT` | `512` |
| `MAX_HISTORY_MESSAGES` | `6` |
| `STATE_DB_PATH` | `data/state.sqlite3` |
| `LOG_LEVEL` / `LOG_FORMAT` | `INFO` / `text` |

`OLLAMA_NUM_PREDICT` is a hard cap on reply tokens, so a small model cannot ramble for minutes.

## How a message flows

```
Telegram -> python-telegram-bot dispatcher
              handle_message (tele_ai_agent/handlers.py)
                parse_intent (tele_ai_agent/intents.py)
                  weather -> OpenWeatherClient   (httpx, async, 10 s timeout)
                  stock   -> UnconfiguredStockClient
                  chat    -> SQLiteConversationStore.history()
                             -> OllamaChatModel.reply()
                             -> SQLiteConversationStore.append()
                reply_text
```

- Async end to end. No blocking HTTP or model call runs on the event loop, and SQLite work is
  pushed to a worker thread.
- A `typing...` action is sent before each answer, so a slow local model does not look dead.
- Replies over Telegram's 4096-character limit are split on paragraph, line or word boundaries
  and sent in order, instead of failing with a BadRequest.
- Weather and stock answers are stored in the conversation too, so "what was the humidity there?"
  has something to work from.
- Only new messages in private chats and groups are handled. Edited messages, channel posts and
  messages from other bots are ignored.
- A blank model answer becomes "I don't have an answer for that one" instead of an empty message
  Telegram rejects.
- A broken or read-only state file costs the user their history, not their answers: the bot logs
  it and keeps replying without memory.
- A per-user lock keeps two messages from the same person in order, and is dropped when nobody
  holds it.
- If the model is unreachable the user gets a short apology, the failure is logged with a
  traceback, and the handler stays alive.

## What changed in 0.3.0

Four defects found in a 31-scenario verification round, fixed and re-tested:

1. **Edited messages produced a second answer.** The filter matched `edited_message` as well as
   new messages, so fixing a typo produced two replies and two stored turns. Now filtered with
   `filters.UpdateType.MESSAGE`.
2. **Channel posts got answered.** The bot tried to reply in a channel, which fails on a real bot
   without admin rights and leaves an error in the log. Channel posts are now ignored.
3. **An empty model reply left the user with silence.** A blank completion is now replaced with a
   short reply instead of an empty message.
4. **A broken state file muted the bot.** It now keeps answering without memory.

## What was measured

31 scenarios, each run against 0.2.0 and 0.3.0, on a 1 CPU / 2 GB machine. Real `qwen2.5:0.5b`
on Ollama 0.40.22, real handlers, real dispatcher, real SQLite, real weather client. Telegram
updates are synthesised because there is no bot token, and the weather HTTP response is canned
while still going through the real client. Everything else is real.

| Area | Covered |
| --- | --- |
| Sources | commands, private text, group chat, channel post, edited message, photo |
| Concurrency | two users in one process, five messages at once |
| State | restart, 1229-character input |
| Language | Hindi text, Devanagari city name |
| Weather failures | 404, 401, timeout, HTML body, missing key |
| Model failures | Ollama down, model not pulled, empty reply |
| Other | prompt-injection attempt, unwritable state directory, corrupt SQLite |

Result: 27 of 31 pass on 0.2.0, all 31 pass on 0.3.0.

Six answers in that matrix are poor because the model is 0.5B, not because of the code. They are
counted as model quality, not as passes.

To reproduce the multi-turn proof against a real model:

```bash
python scripts/live_demo.py --model qwen2.5:0.5b
```

That runs the real application, real handlers, real SQLite and a real Ollama client across two
sessions with a restart in between. Telegram updates are synthesised and the weather response is
canned, and the transcript says so.

## Model quality

The prompt is written for a small local model: short, one instruction per sentence, and it says
outright that the assistant has no live data.

Measured on `qwen2.5:0.5b`, the largest model that fits in 2 GB:

- Works: identity, short factual answers, recall of earlier turns, pulling a number out of a
  weather answer earlier in the conversation.
- Does not work: reliable arithmetic, and any instruction it decides to ignore.

A 1B model needs about 1.25 GB for the weights alone and was killed by the OOM killer on a 2 GB
box. On a normal machine use a 3B or larger model; nothing in the code assumes a small one.

## Tests

```bash
pip install -e ".[dev]"
pytest          # no network, no token, no Ollama
ruff check .
ruff format --check .
```

The suite drives the real `Application` with a recording bot, so filters, handler registration and
reply text are exercised. The model wrapper is tested against the real `langchain-ollama` client
with `httpx.MockTransport`, so the request body (system prompt, history, new message) is asserted
without a server.

This build ships no pytest summary, so no test count is quoted here. The
31-scenario verification round below is the recorded result for 0.3.0.

## Docker

```bash
docker build -t tele-ai-agent .

docker run --rm --env-file .env \
  -v "$PWD/data:/app/data" \
  --add-host=host.docker.internal:host-gateway \
  tele-ai-agent
```

The image runs as a non-root user and writes state to `/app/data`. If Ollama runs on the host,
point `OLLAMA_BASE_URL` at `http://host.docker.internal:11434`.

## Project layout

```
main.py                  run, --check, --demo
scripts/live_demo.py     the same conversation against a real Ollama model
tele_ai_agent/
  config.py              settings from env, validation, .env support
  intents.py             keyword routing (weather / stock / chat)
  llm.py                 ChatModel protocol, OllamaChatModel, system prompt
  memory.py              ChatTurn, SQLite and in-memory stores
  tools.py               OpenWeatherClient, UnconfiguredStockClient
  handlers.py            /start, /help, message handler, per-user lock
  app.py                 wiring, handler registration, polling
  stubs.py               offline fakes used by --demo and the tests
  demo.py                the scripted --demo conversation
tests/                   pytest suite, fully offline
```

## Limitations

- Stock lookup is a placeholder and always answers "not configured yet".
- Routing is keyword matching. The model never decides to call a tool.
- One process, one SQLite file: fine for personal use, not for a fleet of bots. If the file
  becomes unusable the bot keeps answering but forgets everything, and says so only in the log.
- Voice notes, photos, stickers and documents are ignored silently.
- No rate limiting, no admin commands, no message editing, no streaming replies.
- Weather needs a third-party key and its free tier limits apply.

## Troubleshooting

**`configuration error: TELEGRAM_BOT_TOKEN ...`** Copy `.env.example` to `.env` and fill the
token from [@BotFather](https://t.me/BotFather). `--check` and `--demo` do not need it.

**The bot replies "Weather API key not configured."** Set `WEATHER_API_KEY`, or accept that
weather answers are unavailable.

**"I could not reach the model just now."** Ollama is not running or the model is not pulled:
`ollama serve`, then `ollama pull llama3.2`.

**The bot is silent in a channel.** Channel posts are ignored on purpose.

**History resets on its own.** Check the log for a state-file error. The bot keeps answering
without memory when the database cannot be opened or written.

## License

MIT. See [LICENSE](LICENSE).
