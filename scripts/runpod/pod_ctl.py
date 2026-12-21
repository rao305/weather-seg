#!/usr/bin/env python3
"""RunPod GraphQL pod and Network Volume control CLI (dry-run by default).

Uses https://api.runpod.io/graphql with Authorization: Bearer $RUNPOD_API_KEY.
No paid cloud resources are created unless --execute is explicitly passed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from typing import Any

RUNPOD_GRAPHQL_URL = "https://api.runpod.io/graphql"

GPU_PRESETS: dict[str, dict[str, Any]] = {
    "rtx3090": {
        "gpu_type_id": "NVIDIA GeForce RTX 3090",
        "hourly_usd": 0.50,
        "vram_gb": 24,
    },
    "a40": {
        "gpu_type_id": "NVIDIA A40",
        "hourly_usd": 0.59,
        "vram_gb": 48,
    },
}

DEFAULT_IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"


def build_graphql_payload(args: argparse.Namespace) -> dict[str, Any]:
    """Build the GraphQL query/mutation payload for the requested RunPod action."""
    if args.command == "create-volume":
        return {
            "query": (
                "mutation CreateNetworkVolume($input: CreateNetworkVolumeInput!) { "
                "createNetworkVolume(input: $input) { id name size dataCenterId } }"
            ),
            "variables": {
                "input": {
                    "name": args.name,
                    "size": args.size_gb,
                    "dataCenterId": args.datacenter,
                }
            },
        }

    if args.command == "create-pod":
        preset = GPU_PRESETS[args.gpu]
        pod_input: dict[str, Any] = {
            "cloudType": "SECURE",
            "gpuCount": 1,
            "gpuTypeId": preset["gpu_type_id"],
            "name": args.name,
            "imageName": args.image,
            "containerDiskInGb": args.container_disk_gb,
            "volumeMountPath": "/workspace",
            "ports": "22/tcp",
            "startSsh": True,
        }
        if args.volume_id:
            pod_input["networkVolumeId"] = args.volume_id
        else:
            pod_input["volumeInGb"] = args.volume_gb
        return {
            "query": (
                "mutation CreatePod($input: PodFindAndDeployOnDemandInput!) { "
                "podFindAndDeployOnDemand(input: $input) { id name desiredStatus machine { gpuDisplayName } } }"
            ),
            "variables": {"input": pod_input},
        }

    if args.command == "list-pods":
        return {
            "query": "query ListPods { myself { pods { id name desiredStatus costPerHr runtime { uptimeInSeconds } } } }",
            "variables": {},
        }

    if args.command == "stop-pod":
        return {
            "query": "mutation StopPod($input: PodStopInput!) { podStop(input: $input) { id desiredStatus } }",
            "variables": {"input": {"podId": args.pod_id}},
        }

    if args.command == "terminate-pod":
        return {
            "query": "mutation TerminatePod($input: PodTerminateInput!) { podTerminate(input: $input) }",
            "variables": {"input": {"podId": args.pod_id}},
        }

    raise ValueError(f"Unsupported command: {args.command}")


def execute_graphql(payload: dict[str, Any], api_key: str) -> dict[str, Any]:
    """Send a GraphQL request to https://api.runpod.io/graphql."""
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        RUNPOD_GRAPHQL_URL,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "weather-seg-pod-ctl/0.1",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if "errors" in data:
        raise RuntimeError(f"RunPod GraphQL error: {data['errors']}")
    return data


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Manage RunPod Network Volumes and Secure Cloud pods via GraphQL (dry-run by default)."
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Send live GraphQL API request using $RUNPOD_API_KEY (default is dry-run).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_vol = sub.add_parser(
        "create-volume", help="Create a persistent Network Volume (default 30 GB)."
    )
    p_vol.add_argument("--name", default="weather-seg-vol")
    p_vol.add_argument("--size-gb", type=int, default=30)
    p_vol.add_argument("--datacenter", default="US-TX-3")

    p_pod = sub.add_parser("create-pod", help="Create an on-demand Secure Cloud GPU pod.")
    p_pod.add_argument("--name", default="weather-seg-gpu")
    p_pod.add_argument("--gpu", choices=tuple(GPU_PRESETS), default="rtx3090")
    p_pod.add_argument(
        "--volume-id", default=None, help="Existing Network Volume ID to mount at /workspace"
    )
    p_pod.add_argument("--volume-gb", type=int, default=30)
    p_pod.add_argument("--container-disk-gb", type=int, default=20)
    p_pod.add_argument("--image", default=DEFAULT_IMAGE)

    sub.add_parser("list-pods", help="List active RunPod pods.")

    p_stop = sub.add_parser("stop-pod", help="Stop a running pod without deleting it.")
    p_stop.add_argument("--pod-id", required=True)

    p_term = sub.add_parser("terminate-pod", help="Terminate a pod to stop GPU billing.")
    p_term.add_argument("--pod-id", required=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    payload = build_graphql_payload(args)

    if not args.execute:
        output = {
            "mode": "dry_run",
            "endpoint": RUNPOD_GRAPHQL_URL,
            "command": args.command,
            "payload": payload,
        }
        print(json.dumps(output, indent=2))
        return 0

    api_key = os.environ.get("RUNPOD_API_KEY", "").strip()
    if not api_key:
        print(
            "Error: RUNPOD_API_KEY environment variable is required with --execute.",
            file=sys.stderr,
        )
        return 1

    response = execute_graphql(payload, api_key=api_key)
    print(
        json.dumps(
            {"mode": "executed", "endpoint": RUNPOD_GRAPHQL_URL, "response": response}, indent=2
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
