"""Требовать подтверждения тревоги для потоков с преобладанием данных ответа сервера."""

from __future__ import annotations

import numpy as np

from ids_http_context import FEATURES, WebFlows

MIN_SERVER_BYTES = 8 * 1024
MIN_RESPONSE_RATIO = 256


def needs_confirmation(flows: WebFlows) -> np.ndarray:
    client_bytes = flows.features[:, FEATURES.index("client_bytes")]
    server_bytes = flows.features[:, FEATURES.index("server_bytes")]
    return ((client_bytes > 0) & (server_bytes >= MIN_SERVER_BYTES)
            & (server_bytes >= MIN_RESPONSE_RATIO * client_bytes))
