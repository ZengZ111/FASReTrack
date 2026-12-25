import requests
import time
from tinyrpc import RPCClient
from tinyrpc.protocols.msgpackrpc import MSGPACKRPCProtocol
from tinyrpc.transports.http import HttpPostClientTransport

from .utils import deserialize_results, serialize_args, serialize_kwargs


class PerformanceTimer:
    """Small dependency-free timer for the PC gateway RPC client."""

    def __init__(self):
        self.time_history = []

    def __enter__(self):
        self.started_at = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.time_history.append(time.perf_counter() - self.started_at)
        return False

    def __str__(self):
        if not self.time_history:
            return "not measured"
        return f"{sum(self.time_history) / len(self.time_history):.6f}s"


class RpcWrapper:
    """Forwards inference requests to the RPC server."""

    def __init__(self, ip: str, port: int) -> None:

        if not "http://" in ip:
            raise ValueError(
                "Please provide the full URL, including the protocol"
                " e.g. http://."
            )

        # fix to reuse session in tinyrpc. If not we run out of ports.
        endpoint = f"{ip}:{port}"
        session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_maxsize=50)
        session.mount(endpoint, adapter)
        transport = HttpPostClientTransport(
            endpoint,
            post_method=session.post,
        )

        rpc_client = RPCClient(MSGPACKRPCProtocol(), transport)
        self.backend = rpc_client.get_proxy()

        self.encoding_timer = PerformanceTimer()
        self.decoding_timer = PerformanceTimer()

    def run_inference(self, *args, **kwargs):
        # serialize the arguments
        with self.encoding_timer:
            args = serialize_args(args)
            kwargs = serialize_kwargs(kwargs)

        # call the RPC server
        result = self.backend.run_inference(*args, **kwargs)

        # deserialize the result
        with self.decoding_timer:
            result = deserialize_results(result)

        return result

    def run_vlm_only_batch(self, *args, **kwargs):
        args = serialize_args(args)
        kwargs = serialize_kwargs(kwargs)
        result = self.backend.run_vlm_only_batch(*args, **kwargs)
        return deserialize_results(result)

    def run_embedding_match(self, *args, **kwargs):
        args = serialize_args(args)
        kwargs = serialize_kwargs(kwargs)
        result = self.backend.run_embedding_match(*args, **kwargs)
        return deserialize_results(result)

    def run_inference_profiled(self, *args, **kwargs):
        args = serialize_args(args)
        kwargs = serialize_kwargs(kwargs)
        started = time.perf_counter()
        result = self.backend.run_inference_profiled(*args, **kwargs)
        pc_cloud_rpc_ms = (time.perf_counter() - started) * 1000.0
        result = deserialize_results(result)
        profile = dict(result.get("profile", {}))
        profile["pc_cloud_rpc_ms"] = float(pc_cloud_rpc_ms)
        result["profile"] = profile
        return result

    def run_vlm_only_batch_profiled(self, *args, **kwargs):
        args = serialize_args(args)
        kwargs = serialize_kwargs(kwargs)
        started = time.perf_counter()
        result = self.backend.run_vlm_only_batch_profiled(*args, **kwargs)
        pc_cloud_rpc_ms = (time.perf_counter() - started) * 1000.0
        result = deserialize_results(result)
        profile = dict(result.get("profile", {}))
        profile["pc_cloud_rpc_ms"] = float(pc_cloud_rpc_ms)
        result["profile"] = profile
        return result

    def run_fullframe_ecct_profiled(self, *args, **kwargs):
        """Cloud detector + ECCT binary semantic verification."""
        args = serialize_args(args)
        kwargs = serialize_kwargs(kwargs)
        started = time.perf_counter()
        result = self.backend.run_fullframe_ecct_profiled(*args, **kwargs)
        pc_cloud_rpc_ms = (time.perf_counter() - started) * 1000.0
        result = deserialize_results(result)
        profile = dict(result.get("profile", {}))
        profile["pc_cloud_rpc_ms"] = float(pc_cloud_rpc_ms)
        result["profile"] = profile
        return result

    def get_stats(self):
        return f"RPC Statistics:\nEncoding Time: {self.encoding_timer}s\nDecoding Time: {self.decoding_timer}s"


# from https://github.com/raiden-network/raiden/pull/350/commits/e3b9a32aa95cd925ad9118a011f51a88e50e9b1b
def patch_send_message(client, pool_maxsize=50):
    """Monkey patch fix for issue #253. This makes the underlying `tinyrpc`
    transport class use a `requests.session` instead of regenerating sessions
    for each request.
    See also: https://github.com/mbr/tinyrpc/pull/31 for a proposed upstream
    fix.
    Args:
        client (pyethapp.rpc_client.JSONRPCClient): the instance to patch
        pool_maxsize: the maximum poolsize to be used by the `requests.Session()`
    """
    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_maxsize=pool_maxsize)
    session.mount(client.transport.endpoint, adapter)

    def send_message(message, expect_reply=True):
        if not isinstance(message, str):
            raise TypeError("str expected")

        r = session.post(
            client.transport.endpoint,
            data=message,
            **client.transport.request_kwargs,
        )

        if expect_reply:
            return r.content

    client.transport.send_message = send_message
