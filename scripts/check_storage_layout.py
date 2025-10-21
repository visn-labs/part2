"""Quick diagnostic script to verify that environment variable driven
path logic for keyframes & metadata resolves as expected.

Usage (after setting env vars):
  python -m scripts.check_storage_layout --video-id my_video_001 --frame-id 0001

It will:
  1. Instantiate storage via AzureKeyframeStorage.from_env() (or local fallback)
  2. Attempt to load the keyframe bytes and metadata JSON
  3. Print which variant (image subdir / metadata subdir or aggregate) succeeded
  4. Exit with non-zero code if neither image nor metadata was found.

Optional:
  --list-aggregate  : show summary of aggregated metadata keys if loaded
  --dry-run         : only print the candidate paths (no network/file reads)

Environment variables of interest:
  AZURE_BLOB_CONNECTION_STRING / AZURE_STORAGE_CONNECTION_STRING
  AZURE_BLOB_CONTAINER
    AZURE_KEYFRAME_PREFIX
    AZURE_KEYFRAME_VIDEO_ROOT
    AZURE_IMAGE_SUBDIRS
    AZURE_METADATA_SUBDIRS
  AZURE_METADATA_AGGREGATES
  LOCAL_KEYFRAMES_PATH (for local fallback)
"""
from __future__ import annotations
import argparse
import os
import sys
from typing import List

from src.storage.azure_client import AzureKeyframeStorage, LocalKeyframeStorage, BlobServiceClient  # type: ignore


def build_candidate_paths(video_id: str, frame_id: str) -> dict:
    prefix = (os.getenv("AZURE_KEYFRAME_PREFIX") or "").strip("/")
    image_subdirs = [p.strip() for p in (os.getenv("AZURE_IMAGE_SUBDIRS") or "images,keyframes").split(",") if p.strip()]
    metadata_subdirs = [p.strip() for p in (os.getenv("AZURE_METADATA_SUBDIRS") or "metadata,keyframes_metadata").split(",") if p.strip()]
    video_root = (os.getenv("AZURE_KEYFRAME_VIDEO_ROOT") or "keyframes").strip("/")
    base_parts = []
    if prefix:
        base_parts.append(prefix)
    if video_root:
        base_parts.append(video_root)
    base_parts.append(video_id)
    base = "/".join(base_parts)
    image_paths = [f"{base}/{sub}/{frame_id}.jpg" for sub in image_subdirs]
    metadata_paths = [f"{base}/{sub}/{frame_id}.json" for sub in metadata_subdirs]
    return {
        "image_candidates": image_paths,
        "metadata_candidates": metadata_paths,
        "base": base,
        "image_subdirs": image_subdirs,
        "metadata_subdirs": metadata_subdirs,
        "video_root": video_root,
    }


def _list_all_video_ids_local(base_path: str, prefix: str, video_root: str) -> list[str]:
    vids = []
    # local path scheme: base/(prefix?)/keyframes/<video_id>/...
    segs = [base_path]
    if prefix:
        segs.append(prefix)
    if video_root:
        segs.append(video_root)
    root = os.path.join(*segs)
    if not os.path.isdir(root):
        return vids
    for name in os.listdir(root):
        full = os.path.join(root, name)
        if os.path.isdir(full):
            vids.append(name)
    return vids

def main():
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--video-id", help="Specific video id to probe")
    group.add_argument("--find-frame", help="Globally search for this frame (without extension) across videos")
    ap.add_argument("--frame-id", help="Frame id (no extension)", required=False)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--list-aggregate", action="store_true")
    ap.add_argument("--limit", type=int, default=200, help="Max videos to scan during --find-frame")
    ap.add_argument("--all-candidates", action="store_true", help="Show all candidate paths instead of only the primary one")
    args = ap.parse_args()

    if args.find_frame and args.frame_id:
        print("[WARN] --frame-id ignored when using --find-frame; the target is taken from --find-frame")
    target_frame = args.find_frame or args.frame_id
    if not target_frame:
        print("ERROR: Need --frame-id (with --video-id) or --find-frame.")
        sys.exit(2)

    storage = AzureKeyframeStorage.from_env()
    is_local = isinstance(storage, LocalKeyframeStorage)
    prefix = (os.getenv("AZURE_KEYFRAME_PREFIX") or "").strip("/")
    video_root = (os.getenv("AZURE_KEYFRAME_VIDEO_ROOT") or "keyframes").strip("/")

    if args.find_frame:
        # Enumerate videos (local only; for Azure we would need a list API which we skip here)
        if not is_local:
            print("Global search (--find-frame) currently only supported in local mode.")
            sys.exit(3)
        base_path = os.getenv("LOCAL_KEYFRAMES_PATH", "./data/keyframes")
        videos = _list_all_video_ids_local(base_path, prefix, video_root)
        print(f"Scanning {len(videos)} video(s) for frame '{target_frame}.jpg' (limit {args.limit})")
        import asyncio
        found = []
        async def scan():
            for vid in videos[:args.limit]:
                img = await storage.get_keyframe(vid, target_frame)
                if img:
                    meta = await storage.get_metadata(vid, target_frame)
                    found.append((vid, bool(meta), len(img)))
        asyncio.run(scan())
        if not found:
            print("Frame not located in scanned videos.")
            sys.exit(1)
        print("Found in:")
        for vid, has_meta, size in found:
            print(f"  - {vid} (image bytes={size}, metadata={'yes' if has_meta else 'no'})")
        sys.exit(0)
    else:
        # single video probe
        video_id = args.video_id
        frame_id = target_frame
        info = build_candidate_paths(video_id, frame_id)
        print("Base logical path:", info["base"])
        print("Configured video root:", info["video_root"] or "<none>")
        # Echo configured lists for clarity
        print("Configured image subdirs:", ",".join(info["image_subdirs"]))
        print("Configured metadata subdirs:", ",".join(info["metadata_subdirs"]))
        if args.all_candidates:
            print("Image candidate blob paths (relative to container):")
            for p in info["image_candidates"]:
                print("  -", p)
            print("Metadata candidate blob paths (relative to container):")
            for p in info["metadata_candidates"]:
                print("  -", p)
        else:
            # Only primary path (first candidate) to reduce noise
            print("Image path:")
            print("  -", info["image_candidates"][0])
            print("Metadata path:")
            print("  -", info["metadata_candidates"][0])
        if args.dry_run:
            return 0
        import asyncio
        async def probe():
            img = await storage.get_keyframe(video_id, frame_id)
            meta = await storage.get_metadata(video_id, frame_id)
            if img:
                print(f"Image FOUND (bytes={len(img)})")
            else:
                print("Image NOT found.")
            if meta:
                print("Metadata FOUND keys=", list(meta.keys())[:8])
            else:
                print("Metadata NOT found.")
            if not img or not meta:
                return 1
            return 0
        rc = asyncio.run(probe())
        if args.list_aggregate and hasattr(storage, "_aggregate_cache"):
            cache = getattr(storage, "_aggregate_cache", {})
            vid_cache = cache.get(video_id) if isinstance(cache, dict) else None
            if vid_cache:
                print(f"\nAggregate cache entries for {video_id}: {len(vid_cache)} (showing up to 10)")
                for i, k in enumerate(list(vid_cache.keys())[:10]):
                    print("  ", k)
            else:
                print("No aggregate cache entries loaded.")
        sys.exit(rc)

if __name__ == "__main__":  # pragma: no cover
    main()
