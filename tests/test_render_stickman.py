import importlib.util
import io
import json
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

    def test_fallback_chain_stays_within_openrouter_limit(self):
        available = [catalog_model(render_stickman.NVIDIA_FALLBACK_MODEL, ["text", "image"])]
        available.extend(
            catalog_model(f"vendor/model-{number}:free", ["text"])
            for number in range(10)
        )

        candidates = render_stickman.fallback_models(
            "preferred:free", available, [{"role": "user", "content": "question"}]
        )

        self.assertEqual(len(candidates), 3)
        self.assertEqual(candidates[0], "preferred:free")
        self.assertEqual(candidates[1], render_stickman.NVIDIA_FALLBACK_MODEL)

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
