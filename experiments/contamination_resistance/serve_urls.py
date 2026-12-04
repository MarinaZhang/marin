# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Mint capability URLs for running `marin-serve iris` jobs and write them to a JSON file.

Each server registers the endpoint ``/serve/<job name>``. The URL carries a scoped token, so any OpenAI client can
call ``<base_url>/chat/completions`` or ``<base_url>/completions`` with any non-empty API key.

\b
  uv run --no-sync python -m experiments.contamination_resistance.serve_urls \\
      --jobs cr-serve-clean cr-serve-c1a cr-serve-c1b cr-serve-rewriter --out /path/endpoints.json
"""

import argparse
import json

from iris.cli.connect import connect_controller
from iris.client.client import IrisClient
from rigging.config_discovery import find_project_root
from rigging.connect import capability_path
from rigging.timing import Duration

CLUSTER = "marin"


def endpoint_urls(jobs: list[str], ttl_hours: float) -> dict[str, str | None]:
    """Base URL (ending in /v1) per job, or None if its endpoint has not registered yet."""
    urls: dict[str, str | None] = {}
    with connect_controller(cluster_name=CLUSTER, controller_url=None) as info:
        dashboard_url = info.config.dashboard_url if info.config else None
        with IrisClient.remote(info.url, workspace=find_project_root(), credentials=info.credentials) as client:
            for job in jobs:
                endpoint = f"/serve/{job}"
                if not client.list_endpoint_instances(endpoint):
                    urls[job] = None
                    continue
                resp = client.mint_endpoint_token(endpoint, ttl=Duration.from_hours(ttl_hours))
                origin = resp.capability_url or f"{dashboard_url.rstrip('/')}{capability_path(endpoint, resp.token)}"
                urls[job] = f"{origin}/v1"
    return urls


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--ttl-hours", type=float, default=24.0)
    args = parser.parse_args()
    urls = endpoint_urls(args.jobs, args.ttl_hours)
    with open(args.out, "w") as f:
        json.dump(urls, f, indent=2)
    for job, url in urls.items():
        print(f"{job}: {'ready' if url else 'not registered yet'}")


if __name__ == "__main__":
    main()
