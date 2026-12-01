import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


SCRIPT = Path(__file__).resolve().parents[1] / ".github/scripts/render_stickman.py"
SPEC = importlib.util.spec_from_file_location("render_stickman", SCRIPT)
render_stickman = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(render_stickman)


def catalog_model(model_id, input_modalities):
    return {
        "id": model_id,
        "architecture": {
            "input_modalities": input_modalities,
            "output_modalities": ["text"],
        },
        "endpoints": ["/api/v1/chat/completions"],
    }


class FreeModelFallbackTests(unittest.TestCase):
    def setUp(self):
        render_stickman._last_openrouter_request = 0.0
        render_stickman._rate_limit_streak = 0
        self.interval_patch = patch.object(
            render_stickman, "OPENROUTER_MIN_REQUEST_INTERVAL", 0
        )
        self.interval_patch.start()
        self.addCleanup(self.interval_patch.stop)

    def test_discovery_keeps_only_free_chat_models(self):
        response = io.BytesIO(
            json.dumps(
                {
                    "data": [
                        catalog_model("vendor/text:free", ["text"]),
                        catalog_model("vendor/vision:free", ["text", "image"]),
                        catalog_model("vendor/paid", ["text"]),
                        {
                            **catalog_model("vendor/other:free", ["text"]),
                            "endpoints": ["/api/v1/completions"],
                        },
                    ]
                }
            ).encode()
        )
        with patch.object(render_stickman, "urlopen", return_value=response):
            found = render_stickman.discover_free_models()

        self.assertEqual(
            [item["id"] for item in found],
            ["vendor/text:free", "vendor/vision:free"],
        )

    def test_image_requests_only_fall_back_to_vision_models(self):
        available = [
            catalog_model("vendor/text:free", ["text"]),
            catalog_model("vendor/vision:free", ["text", "image"]),
        ]
        messages = [{"role": "user", "content": [{"type": "image_url"}]}]

        self.assertEqual(
            render_stickman.fallback_models("preferred:free", available, messages),
            ["preferred:free", "vendor/vision:free"],
        )

    def test_fallback_chain_includes_every_eligible_free_model(self):
        available = [catalog_model(render_stickman.NVIDIA_FALLBACK_MODEL, ["text", "image"])]
        available.extend(
            catalog_model(f"vendor/model-{number}:free", ["text"])
            for number in range(10)
        )

        candidates = render_stickman.fallback_models(
            "preferred:free", available, [{"role": "user", "content": "question"}]
        )

        self.assertEqual(len(candidates), 12)
        self.assertEqual(candidates[0], "preferred:free")
        self.assertEqual(candidates[1], render_stickman.NVIDIA_FALLBACK_MODEL)
        self.assertEqual(
            candidates[2:],
            [f"vendor/model-{number}:free" for number in range(10)],
        )

    def test_fallback_chain_excludes_toolcall_models(self):
        available = [
            catalog_model("scaledown/toolcall:free", ["text"]),
            catalog_model("vendor/ToolCall-model:free", ["text"]),
            catalog_model("vendor/chat:free", ["text"]),
        ]

        self.assertEqual(
            render_stickman.fallback_models(
                "scaledown/toolcall:free",
                available,
                [{"role": "user", "content": "question"}],
            ),
            ["vendor/chat:free"],
        )

    def test_ask_sends_discovered_models_to_openrouter(self):
        client = Mock()
        client.chat.completions.create.return_value = SimpleNamespace(
            model="preferred:free",
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content="answer"),
                )
            ],
        )
        available = [
            catalog_model(render_stickman.NVIDIA_FALLBACK_MODEL, ["text", "image"]),
            catalog_model("vendor/fallback:free", ["text"]),
        ]

        result = render_stickman.ask(
            client,
            "preferred:free",
            "system prompt",
            [{"role": "user", "content": "question"}],
            available,
        )

        self.assertEqual(result, "answer")
        self.assertEqual(client.chat.completions.create.call_count, 1)
        self.assertEqual(
            client.chat.completions.create.call_args.kwargs["model"],
            "preferred:free",
        )

    def test_ask_retries_next_model_when_response_has_no_text(self):
        client = Mock()
        client.chat.completions.create.side_effect = [
            SimpleNamespace(
                model="preferred:free",
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(content=None),
                    )
                ],
            ),
            SimpleNamespace(
                model=render_stickman.NVIDIA_FALLBACK_MODEL,
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(content="answer"),
                    )
                ],
            ),
        ]
        available = [
            catalog_model(render_stickman.NVIDIA_FALLBACK_MODEL, ["text", "image"]),
            catalog_model("vendor/fallback:free", ["text"]),
        ]

        with patch("sys.stderr", new_callable=io.StringIO):
            result = render_stickman.ask(
                client,
                "preferred:free",
                "system prompt",
                [{"role": "user", "content": "question"}],
                available,
            )

        self.assertEqual(result, "answer")
        self.assertEqual(client.chat.completions.create.call_count, 2)
        self.assertEqual(
            client.chat.completions.create.call_args_list[1].kwargs["model"],
            render_stickman.NVIDIA_FALLBACK_MODEL,
        )

    def test_ask_falls_back_when_provider_rate_limits_a_model(self):
        class FakeRateLimitError(Exception):
            pass

        client = Mock()
        client.chat.completions.create.side_effect = [
            FakeRateLimitError("429"),
            SimpleNamespace(
                model=render_stickman.NVIDIA_FALLBACK_MODEL,
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(content="answer"),
                    )
                ],
            ),
        ]
        available = [
            catalog_model(render_stickman.NVIDIA_FALLBACK_MODEL, ["text", "image"])
        ]

        with (
            patch.object(render_stickman, "RATE_LIMIT_EXCEPTIONS", (FakeRateLimitError,)),
            patch("sys.stderr", new_callable=io.StringIO),
            patch.object(render_stickman.time, "sleep"),
        ):
            result = render_stickman.ask(
                client,
                "preferred:free",
                "system prompt",
                [{"role": "user", "content": "question"}],
                available,
            )

        self.assertEqual(result, "answer")
        self.assertEqual(client.chat.completions.create.call_count, 2)
        self.assertEqual(
            client.chat.completions.create.call_args_list[1].kwargs["model"],
            render_stickman.NVIDIA_FALLBACK_MODEL,
        )

    def test_ask_falls_back_when_model_rejects_chat_request(self):
        class FakeBadRequestError(Exception):
            status_code = 400

        client = Mock()
        client.chat.completions.create.side_effect = [
            FakeBadRequestError("tools are required"),
            SimpleNamespace(
                model="vendor/fallback:free",
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(content="answer"),
                    )
                ],
            ),
        ]
        available = [
            catalog_model("vendor/incompatible:free", ["text"]),
            catalog_model("vendor/fallback:free", ["text"]),
        ]

        with (
            patch.object(render_stickman, "BAD_REQUEST_EXCEPTIONS", (FakeBadRequestError,)),
            patch("sys.stderr", new_callable=io.StringIO),
        ):
            result = render_stickman.ask(
                client,
                "vendor/incompatible:free",
                "system prompt",
                [{"role": "user", "content": "question"}],
                available,
            )

        self.assertEqual(result, "answer")
        self.assertEqual(
            [
                call.kwargs["model"]
                for call in client.chat.completions.create.call_args_list
            ],
            ["vendor/incompatible:free", "vendor/fallback:free"],
        )

    def test_ask_tries_omni_router_before_openrouter(self):
        class FakeAPIError(Exception):
            status_code = 503

        omni_client = Mock()
        omni_client.chat.completions.create.side_effect = FakeAPIError("unavailable")
        openrouter = Mock()
        openrouter.chat.completions.create.return_value = SimpleNamespace(
            model="vendor/fallback:free",
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content="answer"),
                )
            ],
        )

        with (
            patch.object(render_stickman, "API_ERROR_EXCEPTIONS", (FakeAPIError,)),
            patch("sys.stderr", new_callable=io.StringIO),
        ):
            result = render_stickman.ask(
                openrouter,
                "vendor/fallback:free",
                "system prompt",
                [{"role": "user", "content": "question"}],
                [catalog_model("vendor/fallback:free", ["text"])],
                primary_client=omni_client,
                primary_model="auto",
            )

        self.assertEqual(result, "answer")
        self.assertEqual(
            omni_client.chat.completions.create.call_args.kwargs["model"],
            "auto",
        )
        self.assertEqual(openrouter.chat.completions.create.call_count, 1)

    def test_ask_skips_omni_router_without_a_configured_model(self):
        omni_client = Mock()
        openrouter = Mock()
        openrouter.chat.completions.create.return_value = SimpleNamespace(
            model="vendor/fallback:free",
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content="answer"),
                )
            ],
        )

        with patch("sys.stderr", new_callable=io.StringIO) as stderr:
            result = render_stickman.ask(
                openrouter,
                "vendor/fallback:free",
                "system prompt",
                [{"role": "user", "content": "question"}],
                [catalog_model("vendor/fallback:free", ["text"])],
                primary_client=omni_client,
            )

        self.assertEqual(result, "answer")
        omni_client.chat.completions.create.assert_not_called()
        self.assertIn("OMNI_ROUTER_MODEL is empty", stderr.getvalue())

    def test_rate_limit_delay_honors_retry_after_header(self):
        error = Exception("429")
        error.response = SimpleNamespace(headers={"Retry-After": "12"})

        self.assertEqual(render_stickman.rate_limit_delay(error), 12.0)

    def test_ask_continues_truncated_output_with_nvidia_model(self):
        client = Mock()
        client.chat.completions.create.side_effect = [
            SimpleNamespace(
                model="preferred:free",
                choices=[
                    SimpleNamespace(
                        finish_reason="length",
                        message=SimpleNamespace(content="partial output"),
                    )
                ],
            ),
            SimpleNamespace(
                model=render_stickman.NVIDIA_FALLBACK_MODEL,
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(content=" continued"),
                    )
                ],
            ),
        ]

        with patch("sys.stderr", new_callable=io.StringIO):
            result = render_stickman.ask(
                client,
                "preferred:free",
                "system prompt",
                [{"role": "user", "content": "question"}],
                [catalog_model(render_stickman.NVIDIA_FALLBACK_MODEL, ["text", "image"])],
            )

        self.assertEqual(result, "partial output continued")
        next_request = client.chat.completions.create.call_args_list[1].kwargs
        self.assertEqual(next_request["model"], render_stickman.NVIDIA_FALLBACK_MODEL)
        self.assertEqual(next_request["messages"][-2]["content"], "partial output")
        self.assertIn("Continue exactly", next_request["messages"][-1]["content"])

    def test_ask_saves_partial_output_before_continuing(self):
        client = Mock()
        partial_response = SimpleNamespace(
            model="preferred:free",
            choices=[
                SimpleNamespace(
                    finish_reason="length",
                    message=SimpleNamespace(content="partial output"),
                )
            ],
        )
        with patch("sys.stderr", new_callable=io.StringIO):
            with tempfile.TemporaryDirectory() as directory:
                checkpoint = Path(directory) / "progress" / "partial.txt"

                continuation = SimpleNamespace(
                    model=render_stickman.NVIDIA_FALLBACK_MODEL,
                    choices=[
                        SimpleNamespace(
                            finish_reason="stop",
                            message=SimpleNamespace(content=" continued"),
                        )
                    ],
                )

                def complete_request(**_request):
                    if checkpoint.exists():
                        self.assertEqual(
                            checkpoint.read_text(encoding="utf-8"),
                            "partial output",
                        )
                        return continuation
                    return partial_response

                client.chat.completions.create.side_effect = complete_request
                result = render_stickman.ask(
                    client,
                    "preferred:free",
                    "system prompt",
                    [{"role": "user", "content": "question"}],
                    [catalog_model(render_stickman.NVIDIA_FALLBACK_MODEL, ["text", "image"])],
                    progress_path=checkpoint,
                )
                self.assertEqual(result, "partial output continued")
                self.assertEqual(checkpoint.read_text(encoding="utf-8"), result)

    def test_ask_visits_all_models_until_one_completes(self):
        client = Mock()
        model_ids = [
            "vendor/model-1:free",
            "vendor/model-2:free",
            "vendor/model-3:free",
            "vendor/model-4:free",
        ]
        client.chat.completions.create.side_effect = [
            *[
                SimpleNamespace(
                    model="preferred:free" if index == 0 else model_ids[index - 1],
                    choices=[
                        SimpleNamespace(
                            finish_reason="stop",
                            message=SimpleNamespace(content=None),
                        )
                    ],
                )
                for index in range(len(model_ids))
            ],
            SimpleNamespace(
                model=model_ids[-1],
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(content="answer"),
                    )
                ],
            ),
        ]
        available = [catalog_model(model_id, ["text"]) for model_id in model_ids]

        with patch("sys.stderr", new_callable=io.StringIO):
            result = render_stickman.ask(
                client,
                "preferred:free",
                "system prompt",
                [{"role": "user", "content": "question"}],
                available,
            )

        self.assertEqual(result, "answer")
        self.assertEqual(
            [
                call.kwargs["model"]
                for call in client.chat.completions.create.call_args_list
            ],
            ["preferred:free", *model_ids],
        )

    def test_ask_retries_length_response_with_maximum_token_limit(self):
        client = Mock()
        client.chat.completions.create.side_effect = [
            SimpleNamespace(
                model="preferred:free",
                choices=[
                    SimpleNamespace(
                        finish_reason="length",
                        message=SimpleNamespace(content=None),
                    )
                ],
            ),
            SimpleNamespace(
                model="preferred:free",
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(content="answer"),
                    )
                ],
            ),
        ]
        available = [catalog_model("vendor/fallback:free", ["text"])]

        with patch("sys.stderr", new_callable=io.StringIO):
            result = render_stickman.ask(
                client,
                "preferred:free",
                "system prompt",
                [{"role": "user", "content": "question"}],
                available,
                max_tokens=16000,
            )

        self.assertEqual(result, "answer")
        self.assertEqual(client.chat.completions.create.call_count, 2)
        retry_request = client.chat.completions.create.call_args_list[1].kwargs
        self.assertEqual(retry_request["model"], "preferred:free")
        self.assertEqual(retry_request["max_tokens"], 32000)
        self.assertNotIn("extra_body", retry_request)


if __name__ == "__main__":
    unittest.main()
