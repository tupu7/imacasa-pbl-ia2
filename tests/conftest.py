"""Configuración compartida de pytest para forzar backend asyncio en anyio."""
import pytest


@pytest.fixture
def anyio_backend():
    return "asyncio"
