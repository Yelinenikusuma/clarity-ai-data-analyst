import unittest
from unittest.mock import patch

from app.database import engine
from app.main import (
    DEFAULT_CORS_ORIGINS,
    _parse_cors_origins,
    app,
    lifespan,
)


class CorsConfigurationTests(unittest.TestCase):
    def test_default_origins_preserve_local_development(self) -> None:
        self.assertEqual(
            _parse_cors_origins(None),
            list(DEFAULT_CORS_ORIGINS),
        )

    def test_configured_origins_are_trimmed_and_trailing_slashes_removed(self) -> None:
        self.assertEqual(
            _parse_cors_origins(
                " https://clarity.example/, https://preview.example "
            ),
            ["https://clarity.example", "https://preview.example"],
        )

    def test_empty_origin_setting_disables_cross_origin_access(self) -> None:
        self.assertEqual(_parse_cors_origins(" , "), [])


class StartupInitializationTests(unittest.IsolatedAsyncioTestCase):
    async def test_startup_creates_database_then_existing_tables(self) -> None:
        with (
            patch("app.main.create_database_if_not_exists") as create_database,
            patch("app.main.Base.metadata.create_all") as create_tables,
        ):
            async with lifespan(app):
                pass

        create_database.assert_called_once_with()
        create_tables.assert_called_once_with(bind=engine)
