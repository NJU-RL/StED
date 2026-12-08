# Copyright 2025 starVLA community. All rights reserved.

import logging
import os
import time
from typing import Dict, Optional, Tuple

import websockets.sync.client
from typing_extensions import override

from . import msgpack_numpy

class WebsocketClientPolicy:

    def __init__(self, host: str = "127.0.0.1", port: Optional[int] = 10093, api_key: Optional[str] = None) -> None:
        self._uri = f"ws://{host}"
        if port is not None:
            self._uri += f":{port}"
        self._packer = msgpack_numpy.Packer()
        self._api_key = api_key
        self._ws, self._server_metadata = self._wait_for_server()

    def get_server_metadata(self) -> Dict:
        return self._server_metadata

    def _wait_for_server(self, timeout: float = 300) -> Tuple[websockets.sync.client.ClientConnection, Dict]:
        logging.info(f"Waiting for server at {self._uri}...")
        start_time = time.time()

        for k in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
            os.environ.pop(k, None)

        while True:
            if time.time() - start_time > timeout:
                raise TimeoutError(f"Failed to connect to server within {timeout} seconds")

            try:
                headers = {"Authorization": f"Api-Key {self._api_key}"} if self._api_key else None
                ping_interval_env = os.getenv("STARVLA_WS_PING_INTERVAL", "")
                ping_timeout_env = os.getenv("STARVLA_WS_PING_TIMEOUT", "")
                ping_interval = None if ping_interval_env == "" else float(ping_interval_env)
                ping_timeout = None if ping_timeout_env == "" else float(ping_timeout_env)
                conn = websockets.sync.client.connect(
                    self._uri,
                    compression=None,
                    max_size=None,
                    additional_headers=headers,
                    open_timeout=150,
                    ping_interval=ping_interval,
                    ping_timeout=ping_timeout,
                )
                metadata = msgpack_numpy.unpackb(conn.recv())
                return conn, metadata
            except (ConnectionRefusedError, TimeoutError, OSError):
                logging.info(f"Still waiting for server {self._uri} ...")
                time.sleep(2)

    def close(self) -> None:
        try:
            self._ws.close()
        except Exception:
            pass

    def _send_request(self, query_info: Dict) -> Dict:
        data = self._packer.pack(query_info)
        self._ws.send(data)
        response = self._ws.recv()
        if isinstance(response, str):
            raise RuntimeError(f"Error in inference server:\n{response}")
        return msgpack_numpy.unpackb(response)

    @override
    def predict_action(self, query_info: Dict) -> Dict:
        return self._send_request(query_info)

    def infer(self, query_info: Dict, **kwargs) -> Dict:
        request = dict(query_info)
        request.update(kwargs)
        response = self._send_request(request)
        if isinstance(response, dict) and response.get("ok") is False:
            raise RuntimeError(f"Policy server returned error: {response}")
        return response.get("data", response) if isinstance(response, dict) else response

    def infer_candidates(
        self,
        query_info: Dict,
        *,
        num_samples: int,
        sampling_mode: str = "sequential",
        sampling_seed: int | None = None,
        **kwargs,
    ) -> Dict:
        request = dict(query_info)
        request.update(kwargs)
        request["num_samples"] = int(num_samples)
        request["sampling_mode"] = str(sampling_mode)
        if sampling_seed is not None:
            request["sampling_seed"] = int(sampling_seed)
        return self.infer(request)
