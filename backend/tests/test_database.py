import unittest
from unittest.mock import MagicMock, patch

from app import database


class DatabaseConfigurationTests(unittest.TestCase):
    def test_boolean_setting_accepts_common_true_and_false_values(self) -> None:
        for value in ("true", "1", "yes", "on"):
            with self.subTest(value=value):
                self.assertTrue(database._parse_boolean_setting(value, "SETTING"))
        for value in ("false", "0", "no", "off"):
            with self.subTest(value=value):
                self.assertFalse(database._parse_boolean_setting(value, "SETTING"))

    def test_boolean_setting_rejects_ambiguous_values(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "SETTING must be set to true or false"):
            database._parse_boolean_setting("sometimes", "SETTING")

    def test_managed_database_mode_skips_database_creation(self) -> None:
        with (
            patch.object(database, "MYSQL_USER", "managed-user"),
            patch.object(database, "MYSQL_PASSWORD", "test-password"),
            patch.object(database, "MYSQL_CREATE_DATABASE", False),
            patch("app.database.create_engine") as create_engine,
        ):
            database.create_database_if_not_exists()

        create_engine.assert_not_called()

    def test_local_mode_creates_the_configured_database_name(self) -> None:
        server_engine = MagicMock()
        server_engine.dialect.identifier_preparer.quote.return_value = (
            "`analytics_prod`"
        )
        connection = server_engine.begin.return_value.__enter__.return_value

        with (
            patch.object(database, "MYSQL_USER", "local-user"),
            patch.object(database, "MYSQL_PASSWORD", "test-password"),
            patch.object(database, "MYSQL_HOST", "127.0.0.1"),
            patch.object(database, "MYSQL_PORT", 3306),
            patch.object(database, "MYSQL_CREATE_DATABASE", True),
            patch.object(database, "DATABASE_NAME", "analytics_prod"),
            patch("app.database.create_engine", return_value=server_engine) as create_engine,
        ):
            expected_url = database._mysql_url(None)
            database.create_database_if_not_exists()

        create_engine.assert_called_once_with(
            expected_url,
            connect_args={},
            pool_pre_ping=True,
            pool_recycle=300,
        )
        server_engine.dialect.identifier_preparer.quote.assert_called_once_with(
            "analytics_prod"
        )
        statement = str(connection.execute.call_args.args[0])
        self.assertIn("CREATE DATABASE IF NOT EXISTS", statement)
        self.assertIn("`analytics_prod`", statement)
        self.assertIn("CHARACTER SET utf8mb4", statement)
        self.assertIn("COLLATE utf8mb4_unicode_ci", statement)
        server_engine.dispose.assert_called_once_with()
