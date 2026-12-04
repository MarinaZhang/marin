# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shrink the block sizes of tpu-inference's ragged paged attention in every process that imports it.

OLMo 3 7B (32 KV heads, head_dim 128, page size 256) on one TPU v5p chip fails to compile with the
kernel's default block sizes: the KV double buffer (bkv_sz 1024) and its register spills need 94 MB of
the 64 MB VMEM. Halving the KV block fixes that error, but halving alone moved the overflow to the next
query block (bq_sz 512: Q and output double buffers of 16 MB each plus spills, 106 MB), so query
blocks are also capped at :data:`Q_BLOCK_CAP`. ``vllm serve`` runs the model in subprocesses, so
this module is put on the worker's ``PYTHONPATH`` (Python imports ``sitecustomize`` at startup) and
patches ``get_default_block_sizes`` when the kernel module is first imported.
"""

import importlib.abc
import importlib.machinery
import sys

TARGET = "tpu_inference.kernels.ragged_paged_attention.v3.kernel"
PAGE_SIZE_ARG = 5  # position of ``page_size`` in get_default_block_sizes
Q_BLOCK_CAP = 128


def _halve(size: int, page_size: int) -> int:
    return max(page_size, size // 2 // page_size * page_size)


def _patch(module) -> None:
    original = module.get_default_block_sizes

    def get_default_block_sizes(*args, **kwargs):
        sizes = original(*args, **kwargs)
        page_size = args[PAGE_SIZE_ARG] if len(args) > PAGE_SIZE_ARG else kwargs["page_size"]
        bkv_sz = _halve(sizes["bkv_sz"], page_size)
        bkv_csz = min(_halve(sizes["bkv_csz"], page_size), bkv_sz)
        if bkv_sz % bkv_csz:
            bkv_csz = page_size
        bq_sz = min(sizes["bq_sz"], Q_BLOCK_CAP)
        bq_csz = min(sizes["bq_csz"], bq_sz)
        if bq_sz % bq_csz:
            bq_csz = bq_sz
        patched = {"bq_sz": bq_sz, "bkv_sz": bkv_sz, "bq_csz": bq_csz, "bkv_csz": bkv_csz}
        print(f"[cr-rpa-patch] RPA block sizes {sizes} -> {patched}", file=sys.stderr, flush=True)
        return patched

    module.get_default_block_sizes = get_default_block_sizes
    print(f"[cr-rpa-patch] patched {TARGET}.get_default_block_sizes", file=sys.stderr, flush=True)


class _PatchOnImport(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname != TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def exec_and_patch(module):
            exec_module(module)
            _patch(module)

        spec.loader.exec_module = exec_and_patch
        return spec


sys.meta_path.insert(0, _PatchOnImport())
