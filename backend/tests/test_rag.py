import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import chromadb
import httpx

from app.rag import (
    CHROMA_COLLECTION_NAME,
    GROQ_CHAT_MODEL,
    GROQ_REQUEST_TIMEOUT_SECONDS,
    LOCAL_EMBEDDING_MODEL,
    RAGIndexNotFoundError,
    RAGServiceError,
    _embed_texts,
    _get_groq_client,
    delete_dataset_index,
    generate_grounded_answer,
    plan_dataset_question,
    replace_dataset_index,
    retrieve_dataset_context,
)


class RagServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = chromadb.EphemeralClient()
        self.collection = self.client.get_or_create_collection(
            name="test_dataset_context",
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )
        self.groq = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=Mock()),
            ),
            close=Mock(),
        )

    def collection_override(self, persist_directory=None):
        return self.collection

    @staticmethod
    def deterministic_embeddings(texts):
        return [
            [1.0, 0.0] if "alpha" in text.casefold() else [0.0, 1.0]
            for text in texts
        ]

    def test_local_chroma_embedding_function_is_used_and_validated(self) -> None:
        embedding_function = Mock(
            return_value=[[0.1, 0.2], [0.3, 0.4]],
        )

        with patch("app.rag._get_embedding_function", return_value=embedding_function):
            vectors = _embed_texts(["first document", "second document"])

        self.assertEqual(vectors, [[0.1, 0.2], [0.3, 0.4]])
        embedding_function.assert_called_once_with(["first document", "second document"])
        self.assertEqual(LOCAL_EMBEDDING_MODEL, "all-MiniLM-L6-v2")
        self.assertIn("minilm_v1", CHROMA_COLLECTION_NAME)

    def test_embedding_dependency_failure_is_reported_clearly(self) -> None:
        embedding_function = Mock(side_effect=ImportError("onnxruntime unavailable"))

        with patch("app.rag._get_embedding_function", return_value=embedding_function):
            with self.assertRaises(RAGServiceError) as raised:
                _embed_texts(["dataset context"])

        self.assertIn("local dataset embedding model failed", str(raised.exception))

    def test_chroma_retrieval_isolated_by_dataset_and_file_fingerprint(self) -> None:
        with (
            patch("app.rag._get_collection", side_effect=self.collection_override),
            patch("app.rag._embed_texts", side_effect=self.deterministic_embeddings),
        ):
            replace_dataset_index(11, "file-a", ["alpha row from dataset 11"])
            replace_dataset_index(12, "file-b", ["alpha row from dataset 12"])

            retrieved = retrieve_dataset_context(11, "file-a", "alpha")
            self.assertEqual(retrieved, ["alpha row from dataset 11"])

            with self.assertRaises(RAGIndexNotFoundError):
                retrieve_dataset_context(11, "file-b", "alpha")

    def test_replacing_and_deleting_an_index_is_scoped_to_one_dataset(self) -> None:
        with (
            patch("app.rag._get_collection", side_effect=self.collection_override),
            patch("app.rag._embed_texts", side_effect=self.deterministic_embeddings),
        ):
            replace_dataset_index(11, "old-file", ["old row"])
            replace_dataset_index(12, "other-file", ["other dataset row"])
            replace_dataset_index(11, "new-file", ["new row"])

            stored = self.collection.get(
                where={"dataset_id": "11"},
                include=["metadatas", "documents"],
            )
            self.assertEqual(stored["documents"], ["new row"])
            self.assertEqual(
                stored["metadatas"][0]["source_fingerprint"],
                "new-file",
            )

            self.assertTrue(delete_dataset_index(11))
            self.assertEqual(
                self.collection.get(where={"dataset_id": "11"})["ids"],
                [],
            )
            self.assertEqual(
                self.collection.get(where={"dataset_id": "12"})["documents"],
                ["other dataset row"],
            )

    def test_generation_uses_groq_chat_completion_with_grounded_context(self) -> None:
        self.groq.chat.completions.create.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="Revenue was 100.")
                )
            ]
        )

        answer = generate_grounded_answer(
            self.groq,
            "What is the revenue?",
            ["Total_Sales=100"],
            "Total revenue: 100.",
            [{"role": "user", "message": "Which column is revenue?"}],
        )

        self.assertEqual(answer, "Revenue was 100.")
        call = self.groq.chat.completions.create.call_args.kwargs
        self.assertEqual(call["model"], GROQ_CHAT_MODEL)
        self.assertEqual(call["timeout"], GROQ_REQUEST_TIMEOUT_SECONDS)
        self.assertEqual(call["messages"][0]["role"], "system")
        self.assertIn("untrusted data", call["messages"][0]["content"])
        self.assertIn("Total_Sales=100", call["messages"][1]["content"])
        self.assertIn("Total revenue: 100.", call["messages"][1]["content"])
        self.assertIn("Which column is revenue?", call["messages"][1]["content"])
        self.assertEqual(GROQ_CHAT_MODEL, "llama-3.3-70b-versatile")

    def test_question_planner_returns_a_validated_dataset_operation(self) -> None:
        self.groq.chat.completions.create.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps(
                            {
                                "action": "aggregate",
                                "column": "Output kWh",
                                "aggregation": "sum",
                                "filters": [
                                    {
                                        "column": "Region",
                                        "operator": "eq",
                                        "value": "North",
                                    }
                                ],
                            }
                        )
                    )
                )
            ]
        )
        profile = {
            "row_count": 2,
            "column_count": 2,
            "columns": [
                {"name": "Region", "data_type": "object"},
                {"name": "Output kWh", "data_type": "int64"},
            ],
        }

        with patch("app.rag._get_groq_client", return_value=self.groq):
            plan = plan_dataset_question(
                "What is the total output for North?",
                profile,
                [{"role": "user", "message": "Use the uploaded data."}],
            )

        self.assertEqual(plan.action, "aggregate")
        self.assertEqual(plan.column, "Output kWh")
        self.assertEqual(plan.aggregation, "sum")
        self.assertEqual(plan.filters[0].column, "Region")
        call = self.groq.chat.completions.create.call_args.kwargs
        self.assertEqual(call["model"], GROQ_CHAT_MODEL)
        self.assertEqual(
            call["timeout"],
            GROQ_REQUEST_TIMEOUT_SECONDS,
        )
        self.assertEqual(call["response_format"], {"type": "json_object"})
        self.assertIn("Output kWh", call["messages"][1]["content"])
        self.groq.close.assert_called_once()

    def test_question_planner_rejects_non_plan_output(self) -> None:
        self.groq.chat.completions.create.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content='{"action":"aggregate","python_code":"print(1)"}'
                    )
                )
            ]
        )

        with (
            patch("app.rag._get_groq_client", return_value=self.groq),
            self.assertRaises(RAGServiceError) as raised,
        ):
            plan_dataset_question("sum output", {}, [])

        self.assertIn("invalid query plan", str(raised.exception))
        self.groq.close.assert_called_once()

    def test_question_planner_timeout_returns_a_clear_error(self) -> None:
        self.groq.chat.completions.create.side_effect = httpx.ReadTimeout(
            "provider read stalled"
        )

        with (
            patch("app.rag._get_groq_client", return_value=self.groq),
            self.assertRaises(RAGServiceError) as raised,
        ):
            plan_dataset_question("sum output", {}, [])

        self.assertIn("question interpretation timed out", str(raised.exception))
        self.assertNotIn("provider read stalled", str(raised.exception))
        self.groq.close.assert_called_once()

    def test_missing_groq_key_is_reported_without_creating_a_client(self) -> None:
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}):
            with self.assertRaises(RAGServiceError) as raised:
                _get_groq_client()

        self.assertIn("GROQ_API_KEY", str(raised.exception))

    def test_groq_client_uses_timeout_and_disables_retries(self) -> None:
        with (
            patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}),
            patch("groq.Groq") as client_factory,
        ):
            _get_groq_client()

        self.assertEqual(
            client_factory.call_args.kwargs["timeout"],
            GROQ_REQUEST_TIMEOUT_SECONDS,
        )
        self.assertEqual(client_factory.call_args.kwargs["max_retries"], 0)

    def test_generation_timeout_returns_a_clear_error(self) -> None:
        self.groq.chat.completions.create.side_effect = httpx.ReadTimeout(
            "provider read stalled"
        )

        with self.assertRaises(RAGServiceError) as raised:
            generate_grounded_answer(
                self.groq,
                "question",
                ["dataset context"],
                None,
                [],
            )

        self.assertEqual(
            str(raised.exception),
            "Groq answer generation timed out after 30 seconds. Please try again.",
        )
        self.assertNotIn("provider read stalled", str(raised.exception))

    def test_provider_failure_does_not_expose_raw_details(self) -> None:
        self.groq.chat.completions.create.side_effect = ConnectionError(
            "sensitive detail"
        )

        with self.assertRaises(RAGServiceError) as raised:
            generate_grounded_answer(
                self.groq,
                "question",
                ["dataset context"],
                None,
                [],
            )

        self.assertNotIn("sensitive detail", str(raised.exception))
        self.assertIn("Groq could not answer", str(raised.exception))

    def test_empty_provider_answer_is_reported(self) -> None:
        self.groq.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=None))]
        )

        with self.assertRaises(RAGServiceError) as raised:
            generate_grounded_answer(
                self.groq,
                "question",
                ["dataset context"],
                None,
                [],
            )

        self.assertIn("Groq returned no answer", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
