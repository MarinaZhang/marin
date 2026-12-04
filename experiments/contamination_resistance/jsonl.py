# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import Iterable

import fsspec


def write_jsonl_gz(path: str, rows: Iterable[dict]) -> None:
    with fsspec.open(path, "wt", compression="gzip") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def read_jsonl_gz(path: str) -> list[dict]:
    with fsspec.open(path, "rt", compression="gzip") as f:
        return [json.loads(line) for line in f]
