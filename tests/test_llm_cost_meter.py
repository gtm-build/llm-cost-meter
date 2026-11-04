"""Tests for llm_meter and llm_backend. Standard library only: no network, no real key, no SDK.

A fake client stands in for the Anthropic SDK, and any attempt to open a socket fails the run.

Run from the repo folder:

  python -m unittest discover -s tests -v
"""
import contextlib
import io
import json
import os
import pathlib
import socket
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import llm_backend  # noqa: E402
import llm_meter  # noqa: E402

FAKE_KEY = "fake-key-for-tests"
MTOK = 1_000_000
# The published rows are checked with a prompt of this size, scaled up to a million tokens, because
# a prompt of a million tokens would be over the limit where Claude Haiku 5.5 changes price.
ROW_TOKENS = 100_000
ROW_SCALE = MTOK / ROW_TOKENS

# Copied by hand from the pricing page on the date in llm_meter.PRICES_AS_OF, one row per model:
# base input, 5-minute cache write, 1-hour cache write, cache hit, output, in USD per million tokens.
# The code stores multipliers and this table stores the published dollar columns, so a wrong
# multiplier or a wrong rate cannot pass by agreeing with itself.
PUBLISHED = {
    "claude-fable-5-1": (10, 12.50, 20, 0.25, 50),
    "claude-mythos-5-1": (10, 12.50, 20, 0.25, 50),
    "claude-fable-5": (10, 12.50, 20, 1, 50),
    "claude-mythos-5": (10, 12.50, 20, 1, 50),
    "claude-opus-5-5": (4, 5, 8, 0.20, 20),
    "claude-opus-5": (5, 6.25, 10, 0.50, 25),
    "claude-opus-4-8": (5, 6.25, 10, 0.50, 25),
    "claude-opus-4-7": (5, 6.25, 10, 0.50, 25),
    "claude-opus-4-6": (5, 6.25, 10, 0.50, 25),
    "claude-opus-4-5-20251101": (5, 6.25, 10, 0.50, 25),
    "claude-opus-4-5": (5, 6.25, 10, 0.50, 25),
    "claude-sonnet-5-5": (2, 2.50, 4, 0.10, 10),
    "claude-sonnet-5": (2, 2.50, 4, 0.20, 10),
    "claude-sonnet-4-6": (3, 3.75, 6, 0.30, 15),
    "claude-sonnet-4-5-20250929": (3, 3.75, 6, 0.30, 15),
    "claude-sonnet-4-5": (3, 3.75, 6, 0.30, 15),
    "claude-haiku-5-5": (0.10, 0.125, 0.20, 0.01, 0.50),
    "claude-haiku-4-5-20251001": (1, 1.25, 2, 0.10, 5),
    "claude-haiku-4-5": (1, 1.25, 2, 0.10, 5),
}


_network_attempts = []


def _no_network(*args, **kwargs):
    # Noted as well as raised, because the code under test catches exceptions from a call.
    _network_attempts.append(args[1:])
    raise AssertionError("a test tried to open a network connection")


_socket_guard = mock.patch.object(socket.socket, "connect", _no_network)


def setUpModule():
    _socket_guard.start()


def tearDownModule():
    _socket_guard.stop()
    if _network_attempts:
        raise AssertionError(f"tests tried to use the network: {_network_attempts}")


def fake_response(text="hello", stop_reason="end_turn", input_tokens=10, output_tokens=5,
                  cache_read=0, cache_write=0, cache_write_1h=0, stop_details=None):
    content = [] if text is None else [types.SimpleNamespace(type="text", text=text)]
    usage = types.SimpleNamespace(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_input_tokens=cache_read,
        cache_creation_input_tokens=cache_write,
        cache_creation=types.SimpleNamespace(
            ephemeral_5m_input_tokens=cache_write - cache_write_1h,
            ephemeral_1h_input_tokens=cache_write_1h,
        ),
    )
    return types.SimpleNamespace(content=content, stop_reason=stop_reason, usage=usage,
                                 stop_details=stop_details)


class FakeClient:
    """Stands in for anthropic.Anthropic. Plays back the given responses, or raises an exception."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []
        self.messages = self

    def with_options(self, **kwargs):
        return self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class MeterCase(unittest.TestCase):
    """Gives each test its own empty database and a clean environment."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.folder = pathlib.Path(folder.name)
        env = mock.patch.dict(os.environ, {"LLM_METER_DB": str(self.folder / "usage.db")})
        env.start()
        self.addCleanup(env.stop)
        for name in ("ANTHROPIC_API_KEY", "LLM_BACKEND", "LLM_BACKEND_OVERRIDE_FILE"):
            os.environ.pop(name, None)
        client = mock.patch.object(llm_backend, "_api_client", None)
        client.start()
        self.addCleanup(client.stop)

    def use_client(self, *responses):
        os.environ["ANTHROPIC_API_KEY"] = FAKE_KEY
        llm_backend._api_client = FakeClient(*responses)
        return llm_backend._api_client

    def add_backend(self, name, runner):
        self.addCleanup(llm_backend._RUNNERS.pop, name, None)
        llm_backend.register_backend(name, runner)


class PricingMaths(unittest.TestCase):
    def test_input_and_output_add_up(self):
        self.assertAlmostEqual(llm_meter.price("claude-opus-5-5", MTOK, MTOK), 4 + 20)

    def test_small_call(self):
        # 1,500 input and 200 output tokens on Claude Sonnet 4.6: 0.0045 + 0.003.
        self.assertAlmostEqual(llm_meter.price("claude-sonnet-4-6", 1500, 200), 0.0075)

    def test_every_token_type_is_counted(self):
        cost = llm_meter.price("claude-haiku-4-5", 1000, 1000, cache_read=1000, cache_creation=1000,
                               cache_creation_1h=1000)
        self.assertAlmostEqual(cost, (1 + 5 + 0.10 + 1.25 + 2) * 1000 / MTOK)

    def test_table_and_published_rows_list_the_same_models(self):
        self.assertEqual(set(llm_meter.PRICES), set(PUBLISHED))

    def test_input_and_output_match_the_published_rows(self):
        for model, (base, _, _, _, output) in PUBLISHED.items():
            with self.subTest(model=model):
                self.assertAlmostEqual(llm_meter.price(model, ROW_TOKENS, 0) * ROW_SCALE, base)
                self.assertAlmostEqual(llm_meter.price(model, 0, MTOK), output)

    def test_prices_have_a_date_and_a_source(self):
        time.strptime(llm_meter.PRICES_AS_OF, "%Y-%m-%d")
        self.assertTrue(llm_meter.PRICES_SOURCE.startswith("https://"))


class CacheRates(unittest.TestCase):
    def test_multipliers(self):
        self.assertEqual(llm_meter.CACHE_WRITE_5M_MULT, 1.25)
        self.assertEqual(llm_meter.CACHE_WRITE_1H_MULT, 2.0)
        self.assertEqual(llm_meter.CACHE_READ_MULT, 0.1)

    def test_cache_columns_match_the_published_rows(self):
        for model, (_, write_5m, write_1h, hit, _) in PUBLISHED.items():
            with self.subTest(model=model):
                self.assertAlmostEqual(
                    llm_meter.price(model, 0, 0, cache_creation=ROW_TOKENS) * ROW_SCALE, write_5m)
                self.assertAlmostEqual(
                    llm_meter.price(model, 0, 0, cache_creation_1h=ROW_TOKENS) * ROW_SCALE, write_1h)
                self.assertAlmostEqual(
                    llm_meter.price(model, 0, 0, cache_read=ROW_TOKENS) * ROW_SCALE, hit)

    def test_a_cache_read_multiple_differs_by_model(self):
        self.assertAlmostEqual(llm_meter.price("claude-fable-5-1", 0, 0, cache_read=MTOK), 10 * 0.025)
        self.assertAlmostEqual(llm_meter.price("claude-opus-5-5", 0, 0, cache_read=MTOK), 4 * 0.05)
        self.assertAlmostEqual(llm_meter.price("claude-opus-5", 0, 0, cache_read=MTOK), 5 * 0.1)


class LongPromptPrice(unittest.TestCase):
    MODEL = "claude-haiku-5-5"

    def test_a_prompt_of_exactly_the_limit_pays_the_lower_price(self):
        self.assertAlmostEqual(llm_meter.price(self.MODEL, 100_000, 0), 100_000 * 0.10 / MTOK)

    def test_a_prompt_over_the_limit_pays_the_higher_price(self):
        self.assertAlmostEqual(llm_meter.price(self.MODEL, 100_001, 0), 100_001 * 0.50 / MTOK)

    def test_output_also_pays_the_higher_price(self):
        self.assertAlmostEqual(llm_meter.price(self.MODEL, 100_001, MTOK),
                               100_001 * 0.50 / MTOK + 2.50)

    def test_cached_tokens_count_towards_the_limit(self):
        # 60,000 cache reads and 50,000 fresh tokens is a 110,000-token prompt.
        cost = llm_meter.price(self.MODEL, 50_000, 0, cache_read=60_000)
        self.assertAlmostEqual(cost, 50_000 * 0.50 / MTOK + 60_000 * 0.05 / MTOK)

    def test_published_higher_cache_prices(self):
        over = dict(input_tokens=0, output_tokens=0)
        self.assertAlmostEqual(llm_meter.price(self.MODEL, cache_read=MTOK, **over), 0.05)
        self.assertAlmostEqual(llm_meter.price(self.MODEL, cache_creation=MTOK, **over), 0.625)
        self.assertAlmostEqual(llm_meter.price(self.MODEL, cache_creation_1h=MTOK, **over), 1.0)


class UnknownModel(MeterCase):
    NEW = "claude-invented-9"

    def test_price_is_none_and_never_zero(self):
        self.assertIsNone(llm_meter.price(self.NEW, 1000, 1000))

    def test_a_listed_id_is_not_guessed_from_a_near_match(self):
        for model in ("claude-opus-5-5-20270101", "CLAUDE-OPUS-5-5", "claude-opus"):
            with self.subTest(model=model):
                self.assertIsNone(llm_meter.price(model, 1000, 1000))

    def test_a_model_the_pricing_page_does_not_list_stays_unpriced(self):
        self.assertIsNone(llm_meter.price("claude-mythos-preview", 1000, 1000))

    def test_a_retired_model_stays_unpriced(self):
        self.assertIsNone(llm_meter.price("claude-opus-4-1-20250805", 1000, 1000))

    def test_summary_counts_it_and_keeps_it_out_of_the_cost(self):
        llm_meter.record("summarize", "api", "claude-opus-5-5", {"input_tokens": MTOK})
        llm_meter.record("summarize", "api", self.NEW, {"input_tokens": 700, "output_tokens": 300})
        s = llm_meter.summary()
        self.assertEqual(s["rows"], 2)
        self.assertEqual(s["unpriced_calls"], 1)
        self.assertAlmostEqual(s["total_cost"], 4.0)
        self.assertEqual(s["unpriced_models"][0]["model"], self.NEW)
        self.assertEqual(s["unpriced_models"][0]["input"], 700)
        self.assertEqual(s["per_feature"][0]["unpriced_calls"], 1)

    def test_report_names_it(self):
        llm_meter.record("summarize", "api", self.NEW, {"input_tokens": 700})
        text = llm_meter.report()
        self.assertIn("UNPRICED: 1 call not in any cost figure above.", text)
        self.assertIn(self.NEW, text)

    def test_no_report_line_shows_it_as_a_free_call(self):
        llm_meter.record("classify", "api", self.NEW, {"input_tokens": 700})
        llm_meter.record("summarize", "api", "claude-opus-5-5", {"input_tokens": MTOK})
        text = llm_meter.report()
        self.assertIn("classify: 1 call, $0.000000 (1 UNPRICED)", text)
        self.assertIn(": 2 calls, $4.000000 (1 UNPRICED)", text)
        self.assertIn("Cost at API rates: $4.000000 (leaves out the unpriced calls", text)
        self.assertIn("(leaves out the unpriced calls listed below)", text.split("Projected")[1])

    def test_adding_the_model_prices_its_earlier_calls(self):
        llm_meter.record("summarize", "api", self.NEW, {"input_tokens": MTOK})
        self.assertEqual(llm_meter.summary()["unpriced_calls"], 1)
        with mock.patch.dict(llm_meter.PRICES, {self.NEW: {"in": 7.0, "out": 9.0}}):
            s = llm_meter.summary()
        self.assertEqual(s["unpriced_calls"], 0)
        self.assertAlmostEqual(s["total_cost"], 7.0)


class Report(MeterCase):
    def test_report_prints_the_prices_date_and_source(self):
        text = llm_meter.report()
        self.assertIn(f"Prices as of {llm_meter.PRICES_AS_OF}", text)
        self.assertIn(llm_meter.PRICES_SOURCE, text)

    def test_report_with_no_calls_says_so(self):
        self.assertIn("No calls recorded yet.", llm_meter.report())

    def test_report_totals_by_feature_and_day(self):
        llm_meter.record("summarize", "api", "claude-opus-5-5", {"input_tokens": MTOK})
        llm_meter.record("classify", "api", "claude-haiku-4-5", {"output_tokens": MTOK})
        text = llm_meter.report()
        self.assertIn("Calls: 2", text)
        self.assertIn("Cost at API rates: $9.000000", text)
        self.assertIn("summarize: 1 call, $4.000000", text)
        self.assertIn("classify: 1 call, $5.000000", text)
        self.assertIn(time.strftime("%Y-%m-%d") + ": 2 calls, $9.000000", text)
        self.assertNotIn("UNPRICED", text)

    def test_cache_writes_of_both_lifetimes_are_counted(self):
        llm_meter.record("summarize", "api", "claude-opus-5-5",
                         {"cache_read": 3, "cache_creation": 5, "cache_creation_1h": 7})
        s = llm_meter.summary()
        self.assertEqual(s["total_cache_read"], 3)
        self.assertEqual(s["total_cache_write"], 12)

    def test_a_window_hides_earlier_rows(self):
        llm_meter.record("summarize", "api", "claude-opus-5-5", {"input_tokens": MTOK})
        with mock.patch("time.time", return_value=time.time() + 10):
            llm_meter.start_window(7)
            s = llm_meter.summary()
        self.assertEqual(s["rows"], 0)
        self.assertEqual(s["window"]["target_days"], 7)

    def test_projection_scales_the_run_rate_to_30_days(self):
        llm_meter.record("summarize", "api", "claude-opus-5-5", {"input_tokens": MTOK})
        self.assertAlmostEqual(llm_meter.summary()["projected_monthly"], 4.0 * 30)

    def test_a_broken_database_is_reported_and_never_shown_as_zero(self):
        os.environ["LLM_METER_DB"] = str(self.folder)  # a folder is not a database
        with contextlib.redirect_stderr(io.StringIO()):
            s = llm_meter.summary()
            text = llm_meter.report()
        self.assertIsNotNone(s["error"])
        self.assertIn("could not read its database", text)
        self.assertNotIn("Cost at API rates", text)

    def test_command_line_report(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = llm_meter.main(["report"])
        self.assertEqual(code, 0)
        self.assertIn(llm_meter.PRICES_AS_OF, out.getvalue())

    def test_command_line_report_fails_on_a_broken_database(self):
        os.environ["LLM_METER_DB"] = str(self.folder)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(llm_meter.main(["report"]), 1)


class BrokenMeter(MeterCase):
    def test_record_does_not_raise_and_says_a_row_was_lost(self):
        os.environ["LLM_METER_DB"] = str(self.folder)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            llm_meter.record("summarize", "api", "claude-opus-5-5", {"input_tokens": 1})
        self.assertIn("not recorded", err.getvalue())

    def test_a_bad_usage_value_does_not_raise(self):
        with contextlib.redirect_stderr(io.StringIO()):
            llm_meter.record("summarize", "api", "claude-opus-5-5", {"input_tokens": "not a number"})
        self.assertEqual(llm_meter.summary()["rows"], 0)

    def test_call_succeeds_on_an_unwritable_database(self):
        os.environ["LLM_METER_DB"] = str(self.folder)
        self.use_client(fake_response("still here"))
        with contextlib.redirect_stderr(io.StringIO()):
            result = llm_backend.complete("hi", model="claude-opus-5-5")
        self.assertEqual(result, {"text": "still here"})

    def test_call_succeeds_when_record_raises(self):
        self.use_client(fake_response("still here"))
        with mock.patch.object(llm_meter, "record", side_effect=RuntimeError("meter is broken")):
            result = llm_backend.complete("hi", model="claude-opus-5-5")
        self.assertEqual(result, {"text": "still here"})

    def test_call_succeeds_with_no_meter_module(self):
        self.use_client(fake_response("still here"))
        with mock.patch.object(llm_backend, "_llm_meter", None):
            result = llm_backend.complete("hi", model="claude-opus-5-5")
        self.assertEqual(result, {"text": "still here"})


class BackendSwitch(MeterCase):
    def good_runner(self, name):
        def runner(prompt, **kwargs):
            return {"text": name}, {"input_tokens": 1}
        return runner

    def write_override(self, text):
        path = self.folder / "override.json"
        path.write_text(text, encoding="utf-8")
        os.environ["LLM_BACKEND_OVERRIDE_FILE"] = str(path)

    def test_default_is_the_metered_api(self):
        self.assertEqual(llm_backend.resolve_backend(), "api")

    def test_only_the_metered_api_ships(self):
        self.assertEqual(list(llm_backend._RUNNERS), ["api"])

    def test_the_environment_variable_selects_a_registered_backend(self):
        self.add_backend("cloud", self.good_runner("cloud"))
        os.environ["LLM_BACKEND"] = "cloud"
        self.assertEqual(llm_backend.resolve_backend(), "cloud")
        self.assertEqual(llm_backend.complete("hi", model="m"), {"text": "cloud"})

    def test_an_unknown_name_falls_back_to_the_default(self):
        os.environ["LLM_BACKEND"] = "nothing-by-this-name"
        self.assertEqual(llm_backend.resolve_backend(), "api")

    def test_the_override_file_beats_the_environment_variable(self):
        self.add_backend("cloud", self.good_runner("cloud"))
        self.add_backend("other", self.good_runner("other"))
        os.environ["LLM_BACKEND"] = "cloud"
        self.write_override(json.dumps({"backend": "other"}))
        self.assertEqual(llm_backend.resolve_backend(), "other")

    def test_a_bad_override_file_is_ignored(self):
        self.add_backend("cloud", self.good_runner("cloud"))
        os.environ["LLM_BACKEND"] = "cloud"
        for text in ("not json", json.dumps(["a list"]), json.dumps({"backend": "unregistered"})):
            with self.subTest(text=text):
                self.write_override(text)
                self.assertEqual(llm_backend.resolve_backend(), "cloud")

    def test_a_missing_override_file_is_ignored(self):
        os.environ["LLM_BACKEND_OVERRIDE_FILE"] = str(self.folder / "absent.json")
        self.assertEqual(llm_backend.resolve_backend(), "api")

    def test_a_failed_backend_falls_through_to_the_next_one(self):
        self.add_backend("cloud", self.good_runner("cloud"))
        self.assertEqual(llm_backend.complete("hi", model="m"), {"text": "cloud"})
        self.assertIn("api: unavailable", llm_backend.last_failure_reason())

    def test_the_meter_records_the_backend_that_answered(self):
        self.add_backend("cloud", self.good_runner("cloud"))
        os.environ["LLM_BACKEND"] = "cloud"
        llm_backend.complete("hi", model="claude-opus-5-5", feature="summarize")
        with contextlib.closing(llm_meter._conn()) as c:
            row = c.execute("SELECT backend, feature FROM llm_usage").fetchone()
        self.assertEqual((row["backend"], row["feature"]), ("cloud", "summarize"))

    def test_a_backend_that_raises_does_not_reach_the_caller(self):
        def runner(prompt, **kwargs):
            raise RuntimeError("backend blew up")
        self.add_backend("cloud", runner)
        os.environ["LLM_BACKEND"] = "cloud"
        self.assertIsNone(llm_backend.complete("hi", model="m"))
        self.assertIn("RuntimeError: backend blew up", llm_backend.last_failure_reason())


class ApiBackend(MeterCase):
    def rows(self):
        return llm_meter.summary()["rows"]

    def test_no_key_returns_none_with_a_reason(self):
        self.assertIsNone(llm_backend.complete("hi", model="claude-opus-5-5"))
        self.assertIn("ANTHROPIC_API_KEY", llm_backend.last_failure_reason())
        self.assertEqual(llm_backend.last_failure_classes(), {llm_backend.UNAVAILABLE})
        self.assertFalse(llm_backend.available())

    def test_plain_text_call(self):
        client = self.use_client(fake_response("hello"))
        result = llm_backend.complete("hi", model="claude-opus-5-5", system="be brief", feature="chat")
        self.assertEqual(result, {"text": "hello"})
        self.assertEqual(llm_backend.last_failure_reason(), "")
        self.assertEqual(client.calls[0]["system"], "be brief")
        self.assertEqual(client.calls[0]["messages"], [{"role": "user", "content": "hi"}])

    def test_schema_call_returns_the_parsed_object(self):
        client = self.use_client(fake_response('{"label": "spam"}'))
        schema = {"type": "object", "properties": {"label": {"type": "string"}}}
        result = llm_backend.complete("hi", model="claude-opus-5-5", schema=schema)
        self.assertEqual(result, {"label": "spam"})
        self.assertEqual(client.calls[0]["output_config"],
                         {"format": {"type": "json_schema", "schema": schema}})

    def test_no_sampling_parameter_is_sent(self):
        client = self.use_client(fake_response())
        llm_backend.complete("hi", model="claude-opus-5-5", system="s", cache_system=True)
        self.assertFalse({"temperature", "top_p", "top_k"} & set(client.calls[0]))

    def test_cached_system_prompt_sends_the_chosen_lifetime(self):
        for ttl in ("5m", "1h"):
            with self.subTest(ttl=ttl):
                client = self.use_client(fake_response())
                llm_backend.complete("hi", model="m", system="s", cache_system=True, cache_ttl=ttl)
                self.assertEqual(client.calls[0]["system"][0]["cache_control"],
                                 {"type": "ephemeral", "ttl": ttl})

    def test_usage_splits_cache_writes_by_lifetime(self):
        self.use_client(fake_response(input_tokens=0, output_tokens=0, cache_write=MTOK + MTOK,
                                      cache_write_1h=MTOK))
        llm_backend.complete("hi", model="claude-opus-5-5")
        self.assertAlmostEqual(llm_meter.summary()["total_cost"], 5 + 8)

    def test_usage_without_a_split_counts_as_5_minute_writes(self):
        usage = types.SimpleNamespace(input_tokens=0, output_tokens=0, cache_read_input_tokens=None,
                                      cache_creation_input_tokens=MTOK)
        resp = types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text="x")],
                                     stop_reason="end_turn", usage=usage)
        self.use_client(resp)
        llm_backend.complete("hi", model="claude-opus-5-5")
        self.assertAlmostEqual(llm_meter.summary()["total_cost"], 5.0)

    def test_truncated_response_names_the_cap_and_is_still_metered(self):
        self.use_client(*[fake_response('{"a": ', stop_reason="max_tokens")] * 3)
        self.assertIsNone(llm_backend.complete("hi", model="m", schema={}, max_tokens=64))
        self.assertIn("max_tokens=64", llm_backend.last_failure_reason())
        self.assertEqual(self.rows(), 3)

    def test_malformed_response_is_retried_and_every_try_is_metered(self):
        client = self.use_client(fake_response("not json"), fake_response('{"ok": true}'))
        self.assertEqual(llm_backend.complete("hi", model="m", schema={}), {"ok": True})
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(self.rows(), 2)

    def test_malformed_retries_stop_at_the_limit(self):
        client = self.use_client(*[fake_response("not json")] * 9)
        self.assertIsNone(llm_backend.complete("hi", model="m", schema={}))
        self.assertEqual(len(client.calls), 1 + llm_backend.MALFORMED_RETRIES)
        self.assertFalse(llm_backend.last_failure_was_outage())

    def test_retries_argument_overrides_the_default(self):
        client = self.use_client(*[fake_response("not json")] * 9)
        self.assertIsNone(llm_backend.complete("hi", model="m", schema={}, retries=0))
        self.assertEqual(len(client.calls), 1)

    def test_an_unbilled_refusal_is_not_retried_or_metered(self):
        refusal = fake_response(None, stop_reason="refusal", output_tokens=0,
                                stop_details=types.SimpleNamespace(category="cyber"))
        client = self.use_client(refusal, fake_response())
        self.assertIsNone(llm_backend.complete("hi", model="m"))
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(self.rows(), 0)
        self.assertEqual(llm_backend.last_failure_classes(), {llm_backend.REFUSED})

    def test_a_refusal_in_a_billed_category_is_metered(self):
        refusal = fake_response(None, stop_reason="refusal", output_tokens=0,
                                stop_details=types.SimpleNamespace(category="bio"))
        self.use_client(refusal)
        self.assertIsNone(llm_backend.complete("hi", model="m"))
        self.assertEqual(self.rows(), 1)

    def test_a_refusal_after_some_output_is_metered(self):
        refusal = fake_response("partial", stop_reason="refusal", output_tokens=40,
                                stop_details=types.SimpleNamespace(category="cyber"))
        self.use_client(refusal)
        self.assertIsNone(llm_backend.complete("hi", model="m"))
        self.assertEqual(self.rows(), 1)

    def test_exceptions_are_classified_and_not_retried(self):
        cases = {"APITimeoutError": llm_backend.TIMEOUT, "APIConnectionError": llm_backend.UNAVAILABLE,
                 "RateLimitError": llm_backend.REFUSED}
        for name, kind in cases.items():
            with self.subTest(name=name):
                client = self.use_client(type(name, (Exception,), {})("boom"), fake_response())
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertIsNone(llm_backend.complete("hi", model="m"))
                self.assertEqual(llm_backend.last_failure_classes(), {kind})
                self.assertEqual(len(client.calls), 1)
                self.assertTrue(llm_backend.last_failure_was_outage())

    def test_a_failure_reason_stays_on_its_own_thread(self):
        import threading
        self.assertIsNone(llm_backend.complete("hi", model="m"))
        seen = []
        thread = threading.Thread(target=lambda: seen.append(llm_backend.last_failure_reason()))
        thread.start()
        thread.join()
        self.assertEqual(seen, [""])
        self.assertNotEqual(llm_backend.last_failure_reason(), "")


if __name__ == "__main__":
    unittest.main()
