"""
Processing time, memory and area throughput of the pipeline (measure_runtime)

Reviewer 3 questioned whether the method is usable at map-production scale (R3-4a). That is a
question about cost, and the manuscript answers it in two or three sentences of the Discussion —
not a table (plan §12 S7.3). This script produces the numbers behind those sentences:

    runtime/runtime.csv   component,ms_per_image,peak_gpu_gb,peak_cpu_gb,km2_per_hour,n_images,device

The two halves of the pipeline live in different environments, so they are timed separately and
merged from `runtime/_parts/*.json`:

    --component segmentation   the network forward pass; run it with the conda env that owns the
                               model (`mmseg_test` for Mask2Former), which is the only place torch
                               and mmseg are importable
    --component postprocess    everything after the mask, timed stage by stage, under .venv

Area throughput uses the measured tile footprint: 768 px at 0.2550 m/px is 195.8 m square, so one
tile is 0.0384 km² — four times the first submission's figure, which had used the wrong GSD
(plan §11.3). It is derived from `config.GSD_M_PER_PIXEL` here rather than written down.

The machine is shared, so a timing run is only comparable to another run under the same load. The
`device` column records what the row was measured on and `--note` anything else worth knowing.

The post-processing rows are measured on one core. OpenCV is built with a pthreads pool and ignores
OMP_NUM_THREADS, so the benchmark pins it with cv2.setNumThreads(1) itself; without that call the
thinning, flood fill and dilation inside LaneStitcher spread over every core of the machine and the
"1 core" label would be false.

Usage (from src/):
    ~/anaconda3/envs/mmseg_test/bin/python experiment/measure_runtime.py --component segmentation
    ~/anaconda3/envs/mmseg_test/bin/python experiment/measure_runtime.py --component segmentation --batch 16
    python experiment/measure_runtime.py --component postprocess
    python experiment/measure_runtime.py --component none      # only rebuild the CSV from parts
"""

import os
import sys
import csv
import json
import time
import resource
import argparse

import cv2

SRC_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SRC_ROOT)
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path
import config as cfg
import per_image_metrics
from lane_stitcher import LaneStitcher
from stitch_config import load_stitch_config
from collect_condition import REPORTED_MERGES

FIELDS = ('component', 'ms_per_image', 'peak_gpu_gb', 'peak_cpu_gb', 'km2_per_hour',
          'n_images', 'device', 'note')

DEFAULT_IMAGES = 200      # enough for a stable mean; the full split would take hours for no gain

# Stages of the post-processing, in the order an image passes through them. `output` is the RLE
# encoding the COCO evaluation needs, not a step of the method — a deployment writing polylines
# instead would not pay it, so a throughput sentence that quotes end_to_end is the conservative one.
POSTPROCESS_STAGES = ('read', 'vectorization', 'residual', 'refinement', 'merging', 'output')


def tile_area_km2() -> float:
    """Ground area of one tile, from the measured GSD — never a written-down constant."""
    return (cfg.px_to_m(cfg.TILE_SIZE_PX) ** 2) / 1e6


def throughput_km2_per_hour(ms_per_image: float) -> float:
    if ms_per_image <= 0:
        return 0.0
    return tile_area_km2() * 3600_000.0 / ms_per_image


def peak_cpu_gb() -> float:
    """Peak resident set size of this process (ru_maxrss is in kilobytes on Linux)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0 / 1024.0


class StageTimer:
    """Accumulate wall-clock seconds per named stage."""

    def __init__(self):
        self.seconds = {}

    def add(self, stage: str, elapsed: float):
        self.seconds[stage] = self.seconds.get(stage, 0.0) + elapsed

    def ms_per_image(self, stage: str, n_images: int) -> float:
        return 1000.0 * self.seconds.get(stage, 0.0) / max(n_images, 1)

    def total_seconds(self) -> float:
        return sum(self.seconds.values())


class PostProcessProbe(LaneStitcher):
    """LaneStitcher that times each post-processing stage of every image.

    `extract_lines` runs twice per image — the first pass and the residual pass — so the call
    index within an image tells the two apart without touching the pipeline itself."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.timer = StageTimer()
        self._extract_index = 0

    def _read_image(self, img_file: str):
        self._extract_index = 0
        return self._timed('read', super()._read_image, img_file)

    def extract_lines(self, pred_img, file_name=None):
        stage = 'vectorization' if self._extract_index == 0 else 'residual'
        self._extract_index += 1
        return self._timed(stage, super().extract_lines, pred_img, file_name)

    def _clean_lines(self, lines):
        return self._timed('refinement', super()._clean_lines, lines)

    def merge_lines(self, lines, iter_count=0):
        return self._timed('merging', super().merge_lines, lines, iter_count)

    def convert_to_json(self, lines, image_id):
        return self._timed('output', super().convert_to_json, lines, image_id)

    def _timed(self, stage: str, func, *args):
        start = time.perf_counter()
        result = func(*args)
        self.timer.add(stage, time.perf_counter() - start)
        return result


class PostProcessBenchmark:
    """Time the post-processing at the reported operating point and write its part file."""

    def __init__(self, split: str, n_images: int):
        self._split = split
        self._n_images = n_images
        self._config = load_stitch_config()

    def run(self) -> list:
        cv2.setNumThreads(1)   # one core, as the device column says (OpenCV ignores OMP_NUM_THREADS)
        probe = self._build_probe()
        image_ids = per_image_metrics.split_image_ids(self._split)[:self._n_images]
        probe.detect_lines(image_ids=image_ids, desc=f'runtime[postprocess/{self._split}]')
        return self._rows(probe.timer, len(image_ids))

    def _build_probe(self) -> PostProcessProbe:
        conf = self._config
        probe = PostProcessProbe(
            data_path=cfg.DATASET_PATH, pred_path=conf.model_path, result_path=self._raw_dir(),
            **conf.stitcher_kwargs(), visualize=False, split=self._split)
        probe.turn_penalty = conf.turn_penalty
        probe.num_merges = REPORTED_MERGES   # time the pipeline the paper reports, not two merges
        return probe

    def _raw_dir(self) -> str:
        path = os.path.join(cfg.RESULT_PATH, 'runtime', '_raw', self._split)
        os.makedirs(path, exist_ok=True)
        return path

    def _rows(self, timer: StageTimer, n_images: int) -> list:
        memory = peak_cpu_gb()
        rows = [self._row(stage, timer.ms_per_image(stage, n_images), n_images, memory)
                for stage in POSTPROCESS_STAGES]
        total = 1000.0 * timer.total_seconds() / max(n_images, 1)
        rows.append(self._row('postprocess_total', total, n_images, memory))
        return rows

    def _row(self, component: str, ms: float, n_images: int, memory: float) -> dict:
        return {'component': component, 'ms_per_image': round(ms, 2), 'peak_gpu_gb': '',
                'peak_cpu_gb': round(memory, 3),
                'km2_per_hour': round(throughput_km2_per_hour(ms), 2),
                'n_images': n_images, 'device': 'CPU, 1 core', 'note': ''}


class SegmentationBenchmark:
    """Time the segmentation forward pass; needs the model's own environment (torch, mmseg).

    `batch` images are sent through the network at once. Map production is an offline job, so the
    throughput that matters is the batched one, not the latency of a single tile; batch 1 is kept
    as the reference. Batched inference exists for Mask2Former only (infer_mask2former)."""

    def __init__(self, model_name: str, split: str, n_images: int, warmup: int = 5, batch: int = 1):
        self._model_name = model_name
        self._split = split
        self._n_images = n_images
        self._warmup = warmup
        self._batch = max(1, batch)

    def run(self) -> list:
        import torch
        sys.path.insert(0, os.path.join(SRC_ROOT, 'inference'))
        infer_fn = self._build_infer_fn()
        chunks = self._chunks(self._image_paths())
        for chunk in chunks[:max(1, self._warmup // self._batch)]:
            self._call(infer_fn, chunk)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        for chunk in chunks:
            self._call(infer_fn, chunk)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        n_images = sum(len(chunk) for chunk in chunks)
        return [self._row(1000.0 * elapsed / n_images, n_images,
                          torch.cuda.max_memory_allocated() / 1024 ** 3,
                          torch.cuda.get_device_name(0))]

    def _chunks(self, paths: list) -> list:
        """Consecutive groups of `batch` paths (a list of lists, also for batch 1)."""
        return [paths[i:i + self._batch] for i in range(0, len(paths), self._batch)]

    def _call(self, infer_fn, chunk: list):
        """The single-image function takes one path, the batched one takes the list."""
        return infer_fn(chunk[0]) if self._batch == 1 else infer_fn(chunk)

    def _build_infer_fn(self):
        if 'internimage' in self._model_name.lower():
            import infer_internimage as backend
        else:
            import infer_mask2former as backend
        if self._batch == 1:
            return backend.build_infer_fn(self._model_name)
        assert hasattr(backend, 'build_batch_infer_fn'), \
            f'batched inference is not implemented for {self._model_name}'
        return backend.build_batch_infer_fn(self._model_name)

    def _image_paths(self) -> list:
        image_ids = per_image_metrics.split_image_ids(self._split)[:self._n_images]
        return [os.path.join(cfg.image_dir(self._split), f'{image_id}.png') for image_id in image_ids]

    def _row(self, ms: float, n_images: int, gpu_gb: float, device: str) -> dict:
        return {'component': 'segmentation', 'ms_per_image': round(ms, 2),
                'peak_gpu_gb': round(gpu_gb, 3), 'peak_cpu_gb': round(peak_cpu_gb(), 3),
                'km2_per_hour': round(throughput_km2_per_hour(ms), 2),
                'n_images': n_images, 'device': device,
                'note': f'{self._model_name}, batch={self._batch}'}


class RuntimeReport:
    """Keep each component's measurement as a part file and rebuild the CSV from all of them."""

    def __init__(self, out_path: str):
        self._out_path = out_path
        self._parts_dir = os.path.join(os.path.dirname(out_path), '_parts')

    def store(self, component: str, rows: list, note: str = ''):
        os.makedirs(self._parts_dir, exist_ok=True)
        for row in rows:   # keep what the benchmark wrote (model, batch) and append the free text
            row['note'] = '; '.join(part for part in (row.get('note', ''), note) if part)
        with open(os.path.join(self._parts_dir, f'{component}.json'), 'w', encoding='utf-8') as f:
            json.dump(rows, f, indent=2)

    def rebuild(self) -> list:
        rows = self._load_parts()
        end_to_end = self._end_to_end(rows)
        if end_to_end:
            rows.append(end_to_end)
        write_rows(self._out_path, rows)
        return rows

    def _load_parts(self) -> list:
        if not os.path.isdir(self._parts_dir):
            return []
        rows = []
        for name in sorted(os.listdir(self._parts_dir)):
            with open(os.path.join(self._parts_dir, name), encoding='utf-8') as f:
                rows.extend(json.load(f))
        return rows

    def _end_to_end(self, rows: list) -> dict:
        """Segmentation plus post-processing — the number the throughput sentence quotes."""
        parts = {row['component']: row for row in rows}
        if not {'segmentation', 'postprocess_total'} <= set(parts):
            return {}
        ms = sum(float(parts[key]['ms_per_image']) for key in ('segmentation', 'postprocess_total'))
        return {'component': 'end_to_end', 'ms_per_image': round(ms, 2),
                'peak_gpu_gb': parts['segmentation']['peak_gpu_gb'],
                'peak_cpu_gb': max(float(parts[key]['peak_cpu_gb'])
                                   for key in ('segmentation', 'postprocess_total')),
                'km2_per_hour': round(throughput_km2_per_hour(ms), 2),
                'n_images': min(int(parts[key]['n_images'])
                                for key in ('segmentation', 'postprocess_total')),
                'device': 'GPU + 1 CPU core', 'note': 'segmentation + postprocess'}


def write_rows(out_path: str, rows: list):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(FIELDS))
        writer.writeheader()
        writer.writerows(rows)
    print(f'[runtime] {len(rows)} rows -> {out_path}')
    print(f'[runtime] one tile = {tile_area_km2():.4f} km² '
          f'({cfg.TILE_SIZE_PX} px at {cfg.GSD_M_PER_PIXEL} m/px)')
    for row in rows:
        print(f"  {row['component']:20}{row['ms_per_image']:>9} ms/image   "
              f"{row['km2_per_hour']:>8} km²/h   {row['device']}")


def main():
    parser = argparse.ArgumentParser(description='Measure processing time, memory and throughput')
    parser.add_argument('--component', default='postprocess',
                        choices=('postprocess', 'segmentation', 'none'))
    parser.add_argument('--split', default='test', choices=list(cfg.ALL_SPLITS))
    parser.add_argument('--images', type=int, default=DEFAULT_IMAGES)
    parser.add_argument('--model', default=cfg.BEST_MODEL, help='segmentation model to time')
    parser.add_argument('--batch', type=int, default=1,
                        help='images per forward pass for --component segmentation (default 1)')
    parser.add_argument('--note', default='', help='free text stored with the rows')
    parser.add_argument('--out', default=os.path.join(cfg.RESULT_PATH, 'runtime', 'runtime.csv'))
    args = parser.parse_args()

    report = RuntimeReport(args.out)
    if args.component == 'postprocess':
        report.store('postprocess', PostProcessBenchmark(args.split, args.images).run(), args.note)
    elif args.component == 'segmentation':
        report.store('segmentation',
                     SegmentationBenchmark(args.model, args.split, args.images,
                                           batch=args.batch).run(), args.note)
    report.rebuild()


if __name__ == '__main__':
    main()
