#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RPC serialization helpers for ECCT.

Fixes the original top-level-only serialization: run_vlm_only_batch receives a
list of PIL images, so nested lists/tuples/dicts must be traversed recursively.
"""

import base64
import io
import pickle

from PIL import Image
import torch

SERIALIZABLE = (Image.Image, torch.Tensor)
has_cuda = False


class CPU_Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "torch.storage":
            return lambda b: torch.load(io.BytesIO(b), map_location="cpu")
        return super().find_class(module, name)


def is_pickled(obj):
    return isinstance(obj, dict) and set(obj.keys()) == {"pickle"}


def serialize(obj):
    raw = pickle.dumps(obj)
    return {"pickle": base64.b64encode(raw).decode("utf-8")}


def deserialize(obj):
    raw = base64.b64decode(obj["pickle"])
    if has_cuda:
        return pickle.loads(raw)
    return CPU_Unpickler(io.BytesIO(raw)).load()


def _serialize_tree(obj):
    if isinstance(obj, SERIALIZABLE):
        return serialize(obj)
    if isinstance(obj, list):
        return [_serialize_tree(x) for x in obj]
    if isinstance(obj, tuple):
        return [_serialize_tree(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _serialize_tree(v) for k, v in obj.items()}
    return obj


def _deserialize_tree(obj):
    if is_pickled(obj):
        return deserialize(obj)
    if isinstance(obj, list):
        return [_deserialize_tree(x) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_deserialize_tree(x) for x in obj)
    if isinstance(obj, dict):
        return {k: _deserialize_tree(v) for k, v in obj.items()}
    return obj


def serialize_kwargs(kwargs):
    return _serialize_tree(kwargs)


def deserialize_kwargs(kwargs):
    return _deserialize_tree(kwargs)


def serialize_args(args):
    return _serialize_tree(list(args))


def deserialize_args(args):
    return _deserialize_tree(args)


def serialize_results(results):
    return _serialize_tree(results)


def deserialize_results(results):
    return _deserialize_tree(results)


# Compatibility with existing imports.
def serialize_list(lst):
    return _serialize_tree(lst)


def deserialize_list(lst):
    return _deserialize_tree(lst)
