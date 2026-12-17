"""Build the P1-P8 virtual project suite as file manifests."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from PIL import Image

from . import core

SYNONYMS = {
    "person": ["pedestrian", "people", "行人", "pedestrians"],
    "car": ["automobile", "vehicle", "汽车", "轿车"],
    "boat": ["ship", "vessel", "船", "船只"],
}


def _base_meta(project_id: str, group: str, split: str, cls: str, prompt: str,
               description: str, images: list[dict[str, Any]], source: str) -> dict[str, Any]:
    return {
        "project_id": project_id,
        "group": group,
        "split": split,
        "class_name": cls,
        "prompt": prompt,
        "class_vocabulary": {"name": cls, "name_en": cls,
                             "synonyms": SYNONYMS.get(cls, [])},
        "description": description,
        "source": source,
        "seed": core.SEED,
        "images": images,
    }


def build(out: Path = core.OUT) -> None:
    base = core.load_base_projects()
    projects: list[dict[str, Any]] = []

    # P1-P4 full suites.
    specs = [
        ("P1_visible_person", "dev", "P1"),
        ("P2_infrared_person", "test", "P2"),
        ("P3_city_person", "dev", "P3"),
        ("P4_city_car", "test", "P4"),
        ("P4b_yz_boat", "dev", "P4"),
    ]
    for pid, split, group in specs:
        src = base[pid]
        projects.append(_base_meta(pid, group, split, src["class_name"], src["prompt"],
                                   src["description"], src["images"], "official-gt"))

    # P5 deterministic image transforms, sampled from P1-P4.
    p5_root = out / "projects/P5/images"
    for pid, src in base.items():
        if pid not in ("P1_visible_person", "P2_infrared_person",
                       "P3_city_person", "P4_city_car", "P4b_yz_boat"):
            continue
        sample = core.stratified_sample(src["images"], 32, f"P5:{pid}")
        for kind in core.TRANSFORMS:
            images = []
            tdir = p5_root / kind / pid
            tdir.mkdir(parents=True, exist_ok=True)
            for im in sample:
                dst = tdir / f"{Path(im['name']).stem}_{kind}.png"
                if not dst.exists():
                    img = core.transform_image(core.load_rgb(im["image_path"]), kind)
                    img.save(dst)
                row = dict(im)
                row["name"] = dst.name
                row["image_path"] = str(dst)
                row["transform"] = kind
                images.append(row)
            split = "dev" if kind in core.DEV_TRANSFORMS else "test"
            projects.append(_base_meta(
                f"P5_{kind}_{pid}", "P5", split, src["class_name"], src["prompt"],
                src["description"] + f" (transform={kind})", images,
                f"P5:{pid}:{kind}",
            ))

    # P6 metadata/description noise, no image changes.
    p6_sample = core.stratified_sample(base["P1_visible_person"]["images"], 32, "P6")
    p6_variants = [
        ("empty_desc", "dev", "", "person", ["person"]),
        ("short_desc", "test", "night", "person", ["person"]),
        ("synonym", "dev", "pedestrian detection at night on the street",
         "pedestrian", ["person", "pedestrian"]),
        ("typo_mixed", "test", "nigth street 行人 person detection",
         "person", ["person", "行人"]),
        ("partial_vocab", "dev", "city scene with people",
         "person", ["person", "people"]),
        ("long_noise", "test",
         "low light visible camera street surveillance footage with many walking people "
         "and some bicycles, recorded at night, changed camera and weather",
         "person", ["person"]),
    ]
    for name, split, desc, cls, vocab in p6_variants:
        images = [dict(im) for im in p6_sample]
        proj = _base_meta(f"P6_{name}", "P6", split, cls, "person", desc, images,
                          "P6:metadata-only")
        proj["project_description_noise"] = name
        proj["class_vocabulary"] = {"name": cls, "name_en": "person" if cls != "person" else cls,
                                    "synonyms": vocab}
        projects.append(proj)

    # P7 duplicates / near duplicates / adjacent frames.
    p7_src = core.stratified_sample(base["P1_visible_person"]["images"], 24, "P7")
    p7_dir = out / "projects/P7/images"
    p7_dir.mkdir(parents=True, exist_ok=True)
    p7_images = [dict(im) for im in p7_src]
    duplicate_pairs = []
    for i, im in enumerate(p7_src[:12]):
        original = im["name"]
        exact = i % 3 == 0
        dst = p7_dir / (f"dup_exact_{Path(original).stem}.png" if exact
                        else f"dup_near_{Path(original).stem}.png")
        if not dst.exists():
            img = core.load_rgb(im["image_path"])
            if not exact:
                img = core.transform_image(img, "jpeg")
                img = core.transform_image(img, "downsample")
            img.save(dst)
        row = dict(im)
        row["name"] = dst.name
        row["image_path"] = str(dst)
        row["duplicate_of"] = original
        row["duplicate_kind"] = "exact" if exact else "near"
        p7_images.append(row)
        duplicate_pairs.append({"original": original, "duplicate": dst.name,
                                "kind": row["duplicate_kind"]})
    proj = _base_meta("P7_overlap", "P7", "dev", "person", "person",
                      "LLVIP night pedestrians with injected duplicates", p7_images,
                      "P7:injected-duplicates")
    proj["duplicate_pairs"] = duplicate_pairs
    projects.append(proj)

    # P8 same name different annotation definition.
    p8_src = core.stratified_sample(base["P1_visible_person"]["images"], 32, "P8")
    p8_defs = [
        ("strict_small_excluded", "test",
         "person annotations exclude small or heavily occluded persons (area<400 or h<24)",
         "person_strict_small_excluded"),
        ("tall_only", "dev",
         "person annotations only include persons taller than 40 pixels",
         "person_tall_only"),
    ]
    for name, split, definition, variant in p8_defs:
        images = core.find_box_variant(p8_src, variant)
        proj = _base_meta(f"P8_{name}", "P8", split, "person", "person", definition,
                          images, "P8:label-definition-variant")
        proj["annotation_definition"] = definition
        projects.append(proj)

    # Write manifests and split index.
    split_index: dict[str, list[str]] = {"dev": [], "test": []}
    for proj in projects:
        core.write_json(out / "projects" / proj["project_id"] / "manifest.json", proj)
        split_index[proj["split"]].append(proj["project_id"])
    core.write_json(out / "splits/router_split.json", {
        "seed": core.SEED,
        "rule": "whole project / transform kind; no image set crosses dev and test",
        "dev": sorted(split_index["dev"]),
        "test": sorted(split_index["test"]),
    })
    import hashlib
    digest = hashlib.sha256(
        "\n".join(sorted(json.dumps(p, ensure_ascii=False, sort_keys=True)
                         for p in projects)).encode()
    ).hexdigest()
    core.write_json(out / "splits/suite_digest.json", {"seed": core.SEED, "sha256": digest})
    print(f"[suite] wrote {len(projects)} projects "
          f"(dev={len(split_index['dev'])}, test={len(split_index['test'])})", flush=True)


def load_projects(out: Path = core.OUT) -> dict[str, dict[str, Any]]:
    result = {}
    for p in sorted((out / "projects").glob("*/manifest.json")):
        proj = core.read_json(p)
        result[proj["project_id"]] = proj
    return result
