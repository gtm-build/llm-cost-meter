# llm-cost-meter

Shows what each part of your program spends on Claude. It is one Python dispatcher for every Claude call, with a meter that prices each call at Anthropic API rates.

- `llm_backend.py` sends the call. Your code calls one function, `complete()`, and never calls the Anthropic SDK directly.
- `llm_meter.py` records the tokens in a local SQLite file and prints a cost report by feature and by day.

This project was built with Claude Code.

## Why it exists

Calls to Claude end up spread across a program. Each one is a few lines, and none of them says what it cost.

The Claude Console can export usage by API key and model ([Model deprecations](https://platform.claude.com/docs/en/about-claude/model-deprecations), as of 2026-11-04). It does not know your features. A summary job and a classifier that share a key and a model look the same there.

One function at one point fixes that, because every call passes through it with a label. It also gives every failure the same shape. Without it, each call site invents its own handling.

These choices are on purpose:

- A broken meter never blocks a call. It loses one row, prints a line to stderr, and the caller still gets its answer.
- A price is never guessed. A model that is not in the table stays unpriced, and the report names it.
- A failed call says why. A malformed response reads differently from a missing key, and only a malformed response is retried.
- A response that came back and could not be used is still metered, because it was still billed.

## Install

You need Python 3.11 or later. As of 2026-11-04, `anthropic` 2.5.0 needs Python 3.10 ([PyPI](https://pypi.org/project/anthropic/)) and its `httpx2` dependency needs 3.11 ([PyPI](https://pypi.org/project/httpx2/)).

Copy `llm_backend.py` and `llm_meter.py` into your project, then install the one dependency:

```bash
pip install -r requirements.txt
```

Everything is set through environment variables. There is no config file.

| Variable | Needed | What it does |
| :- | :- | :- |
| `ANTHROPIC_API_KEY` | Yes | Your API key from the [Claude Console](https://platform.claude.com/). |
| `LLM_METER_DB` | No | Path of the SQLite file. The default is `llm_usage.db` next to `llm_meter.py`. |
| `LLM_BACKEND` | No | Name of the backend to try first. The default is `api`. |
| `LLM_BACKEND_OVERRIDE_FILE` | No | Path of a JSON file such as `{"backend": "api"}`. It beats `LLM_BACKEND` and is read on every call, so a running program can change route without a restart. |

## How to use it

### Make a call

```python
import llm_backend

result = llm_backend.complete(
    "Summarize this note in one line: the build failed on Tuesday.",
    model="claude-haiku-5-5",
    feature="summarize",
)
if result is None:
    print(llm_backend.last_failure_reason())
else:
    print(result["text"])
```

`feature` is your own label. Use short names such as `summarize`, `classify` or `extract`. The report groups by this label.

`complete()` never raises. It returns `None` when the call failed, so your code can use its own fallback. `last_failure_reason()` gives the reason in words, and `last_failure_classes()` gives the failure kinds: `malformed`, `unavailable`, `refused` or `timeout`.

### Get structured output

Pass a JSON schema and you get the parsed object back:

```python
schema = {
    "type": "object",
    "properties": {"label": {"type": "string"}},
    "required": ["label"],
    "additionalProperties": False,
}
result = llm_backend.complete("Is this spam? Win a prize now.", model="claude-haiku-5-5", schema=schema)
```

### Cache a long system prompt

```python
llm_backend.complete(
    question,
    model="claude-sonnet-5-5",
    system=long_stable_prompt,
    cache_system=True,
    cache_ttl="1h",
)
```

`cache_ttl` is `"5m"` or `"1h"`. The two have different write prices, and the meter prices each one at its own rate.

### Read the report

```bash
python llm_meter.py report
```

To measure one stretch of time on its own, start a window first. Earlier calls stay in the file and drop out of the report:

```bash
python llm_meter.py start-window --days 14
```

You can see the report with no key and no API call. This records two made-up calls, one of them on a model that is not in the price table:

```python
import llm_meter

llm_meter.record("summarize", "api", "claude-haiku-5-5", {"input_tokens": 2000, "output_tokens": 100})
llm_meter.record("classify", "api", "claude-invented-9", {"input_tokens": 500, "output_tokens": 20})
print(llm_meter.report())
```

It prints this, with your own date:

```text
LLM cost report
Prices as of 2026-11-04, from https://platform.claude.com/docs/en/about-claude/pricing
Check that page before you rely on these figures. Prices change.
Window: none started, so this covers every recorded call

Calls: 2
Input tokens: 2,500
Output tokens: 120
Cache read tokens: 0
Cache write tokens: 0
Cost at API rates: $0.000250 (leaves out the unpriced calls listed below)
Projected 30 days at this rate: $0.01 (leaves out the unpriced calls listed below)

By feature
  summarize: 1 call, $0.000250
  classify: 1 call, $0.000000 (1 UNPRICED)

By day
  2026-11-04: 2 calls, $0.000250 (1 UNPRICED)

UNPRICED: 1 call not in any cost figure above.
  claude-invented-9: 1 call, 500 input tokens, 20 output tokens
Add the model to PRICES, using the vendor's published price.
```

### Update the prices

Prices, plans and vendor features change. Check the vendor's own page before you rely on anything here.

Edit `PRICES` and `PRICES_AS_OF` at the top of `llm_meter.py`. Then copy the same rows into `PUBLISHED` in `tests/test_llm_cost_meter.py`. The test stores the dollar columns from the page and the code stores multipliers, so a wrong entry fails the test.

Cost is worked out when the report runs. A price change therefore applies to every recorded call, and a model you add gets priced for its earlier calls too.

### Add another backend

A backend is a function that makes the call. Only `api` ships. You can add a route of your own, for example through a cloud provider:

```python
def my_route(prompt, *, model, schema, system, max_tokens, cache_system, cache_ttl, timeout):
    response = call_my_provider(prompt, model)
    return {"text": response.text}, {"input_tokens": response.tokens_in, "output_tokens": response.tokens_out}

llm_backend.register_backend("cloud", my_route)
```

`call_my_provider` stands in for your own code. Set `LLM_BACKEND=cloud` to try that route first. The other registered backends are then the fallbacks. The docstring of `register_backend()` lists the three values a backend can return.

### Run the tests

```bash
python -m unittest discover -s tests -v
```

The tests use the standard library only. They need no key and no installed packages. A fake client stands in for the SDK, and any attempt to open a network connection fails the run.

### Vendor facts in this repo

These were read from Anthropic's live pages on the date shown. If something fails, check the linked page first.

| Fact | As of | Source |
| :- | :- | :- |
| Every model, price and cache multiplier in `llm_meter.py`, including the cache read rate that differs by model and the higher Claude Haiku 5.5 price for prompts over 100,000 tokens. | 2026-11-04 | [Pricing](https://platform.claude.com/docs/en/about-claude/pricing) |
| Model IDs, and which models are retired, so the retired ones stay out of the table. | 2026-11-04 | [Model deprecations](https://platform.claude.com/docs/en/about-claude/model-deprecations) |
| `temperature`, `top_p` and `top_k` are removed in API version `2026-10-21`, so `complete()` does not offer them. | 2026-11-04 | [Model deprecations](https://platform.claude.com/docs/en/about-claude/model-deprecations) |
| A refusal before any output is billed only in the categories `bio`, `frontier_llm` and `reasoning_extraction`. Anthropic says this list can change. | 2026-11-04 | [Refusals and fallback](https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback) |

## Limits

- It runs on an API key only. There is no route for a Claude subscription. As of 2026-11-04, the [Claude Code legal page](https://code.claude.com/docs/en/legal-and-compliance) says: "Developers building products or services that interact with Claude's capabilities, including those using the Agent SDK, should use API key authentication through Claude Console or a supported cloud provider."
- It has not been run against the live API or with a real key. The tests use a fake client. The request and response handling was also driven once, offline, through the real `anthropic` 2.5.0 package with a mock transport.
- The prices are a copy from one date. The report prints that date. Compare the report with your bill in the Claude Console before you trust it.
- The meter prices standard requests on the Claude API. It does not model the Batch API discount, fast mode, the US inference multiplier, server tools such as web search, or cloud platform pricing. `complete()` uses none of these itself. All of them are on the [Pricing](https://platform.claude.com/docs/en/about-claude/pricing) page, as of 2026-11-04.
- Every backend is priced at Anthropic API rates. A route you add that bills differently shows its API-rate figure, which is not its bill.
- A retired model, or any model the pricing page does not list, shows as unpriced until you add it.
- `complete()` sends one user message and waits for the whole answer. There is no streaming, no tool use and no conversation history.
- The SDK's own retries are off, so a rate limit or a server error comes back as `None` straight away. Only a malformed response is retried.
- The projection scales the run-rate so far to 30 days. It assumes nothing changes.
- A failed call that returned no response records nothing, because there is no token count to record.
- It writes to one local SQLite file. It keeps every row and has no clean-up step.

## Licence

MIT. See [LICENSE](LICENSE).

Last updated: 2026-12-02
