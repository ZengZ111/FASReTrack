import gevent
import json
import os
import time
import threading
import gevent.pywsgi
import gevent.queue
import tinyrpc
import tinyrpc.transports
from loguru import logger
from tinyrpc.dispatch import public
from tinyrpc.protocols.msgpackrpc import MSGPACKRPCProtocol
from tinyrpc.server.gevent import RPCServerGreenlets
from tinyrpc.transports.wsgi import WsgiServerTransport

from cloud_track.foundation_model_wrappers import WrapperBase

from .utils import deserialize_args, deserialize_kwargs, serialize_results


class FmBackend:
    def __init__(self, model: WrapperBase):
        self.model = model
        self.dispatcher = tinyrpc.dispatch.RPCDispatcher()
        self.transport = WsgiServerTransport(
            queue_class=gevent.queue.Queue,
            max_content_length=99999999,
            allow_origin="*",
        )

        self.dispatcher.register_instance(self)
        self.metrics_log_path = os.environ.get("ECCT_CLOUD_METRICS_LOG")
        self._metrics_lock = threading.Lock()

    @public
    def run_inference(self, *args, **kwargs):
        # deserialize the arguments
        args = deserialize_args(args)
        kwargs = deserialize_kwargs(kwargs)

        results = self.model.run_inference(*args, **kwargs)

        # serialize the results
        results = serialize_results(results)

        return results

    @public
    def run_vlm_only_batch(self, *args, **kwargs):
        # 反序列化参数
        args = deserialize_args(args)
        kwargs = deserialize_kwargs(kwargs)
        logger.info(f"run_vlm_only_batch received args: {len(args)}, kwargs: {kwargs.keys()}")
        if args:
            logger.info(f"First arg type: {type(args[0])}")
        # 调用模型方法并保持与其他 RPC 接口相同的序列化约定
        results = self.model.run_vlm_only_batch(*args, **kwargs)
        return serialize_results(results)

    def _append_metrics(self, method, profile):
        if not self.metrics_log_path:
            return
        record = {
            "timestamp_unix": time.time(),
            "method": method,
            **dict(profile or {}),
        }
        os.makedirs(os.path.dirname(os.path.abspath(self.metrics_log_path)), exist_ok=True)
        with self._metrics_lock:
            with open(self.metrics_log_path, "a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    @public
    def run_inference_profiled(self, *args, **kwargs):
        args = deserialize_args(args)
        kwargs = deserialize_kwargs(kwargs)
        started = time.perf_counter()
        result = self.model.run_inference_profiled(*args, **kwargs)
        profile = dict(result.get("profile", {}))
        profile["rpc_server_total_ms"] = (time.perf_counter() - started) * 1000.0
        result["profile"] = profile
        self._append_metrics("run_inference_profiled", profile)
        return serialize_results(result)

    @public
    def run_vlm_only_batch_profiled(self, *args, **kwargs):
        args = deserialize_args(args)
        kwargs = deserialize_kwargs(kwargs)
        started = time.perf_counter()
        result = self.model.run_vlm_only_batch_profiled(*args, **kwargs)
        profile = dict(result.get("profile", {}))
        profile["rpc_server_total_ms"] = (time.perf_counter() - started) * 1000.0
        result["profile"] = profile
        self._append_metrics("run_vlm_only_batch_profiled", profile)
        return serialize_results(result)

    @public
    def run_fullframe_ecct_profiled(self, *args, **kwargs):
        """Full-frame detector + ECCT binary semantic verification RPC."""
        args = deserialize_args(args)
        kwargs = deserialize_kwargs(kwargs)
        started = time.perf_counter()
        result = self.model.run_fullframe_ecct_profiled(*args, **kwargs)
        profile = dict(result.get("profile", {}))
        profile["rpc_server_total_ms"] = (
            time.perf_counter() - started
        ) * 1000.0
        result["profile"] = profile
        self._append_metrics("run_fullframe_ecct_profiled", profile)
        return serialize_results(result)

    @public
    def run_embedding_match(self, *args, **kwargs):
        args = deserialize_args(args)
        kwargs = deserialize_kwargs(kwargs)
        result = self.model.run_embedding_match(*args, **kwargs)
        return serialize_results(result)
        
    def start(self, ip: str, port: int):
        wsgi_server = gevent.pywsgi.WSGIServer(
            (ip, port), self.transport.handle
        )
        gevent.spawn(wsgi_server.serve_forever)
        rpc_server = RPCServerGreenlets(
            self.transport, MSGPACKRPCProtocol(), self.dispatcher
        )
        logger.info(f"RPC Server started at {ip}:{port}")
        logger.info(f"Model: {self.model.get_name()}")
        rpc_server.serve_forever()

    def get_model_name(self):
        return self.model.get_name()
