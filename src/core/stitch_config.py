"""Loader for the best combination (model and hyperparameters).

Reads the highest-F1 row of total_performance.csv and provides it as a StitchConfig.
Shared by figure generation (Figure/figure_base) and single-run experiments (run_best_experiment).
"""
import os
import sys
from dataclasses import dataclass, field

import pandas as pd

import config as cfg

DEFAULT_MODEL = cfg.BEST_MODEL

# Per-class endpoint extension, carried through folder names and total_performance.csv as one
# string: "7:12" means class 7 extends 12 px, every other class the shared extend_len. Several
# classes join with '+' ("7:12+9:8"). Empty means no override.
CLASS_EXTEND_KEY = 'cext'


def parse_class_extends(spec) -> dict:
    """'7:12+9:8' -> {7: 12, 9: 8}; empty, None or NaN -> {}."""
    if spec is None or (isinstance(spec, float) and spec != spec):
        return {}
    spec = str(spec).strip()
    if not spec or spec == 'nan':
        return {}
    out = {}
    for item in spec.split('+'):
        class_id, length = item.split(':')
        out[int(class_id)] = int(length)
    return out


def format_class_extends(class_extend_lens: dict) -> str:
    """{7: 12, 9: 8} -> '7:12+9:8' (sorted by class id); {} -> ''."""
    return '+'.join(f'{int(c)}:{int(class_extend_lens[c])}' for c in sorted(class_extend_lens or {}))


def select_best_row(frame, metric=None):
    """The highest-F1(val) row of total_performance.csv among the combinations that use one
    extension length for every class. Rows with a per-class override are a sensitivity experiment
    (Table V) and are never the reported configuration."""
    if 'class_extends' in frame.columns:
        shared = frame['class_extends'].fillna('').astype(str).str.strip() == ''
        frame = frame[shared]
    metric = metric or cfg.primary_metric_col(frame.columns)
    return frame.sort_values(metric, ascending=False, na_position='last').iloc[0]


def param_dir_name(thickness, sample_stride, extend_len, turn_penalty, class_extends='') -> str:
    """Folder name of one parameter combination: thick=3,stride=5,extend=20,turn=5[,cext=7:12].
    The optional tail is only present with a per-class override, so older folders keep their names."""
    turn = int(turn_penalty) if float(turn_penalty) == int(turn_penalty) else turn_penalty
    name = f"thick={int(thickness)},stride={int(sample_stride)},extend={int(extend_len)},turn={turn}"
    spec = class_extends if isinstance(class_extends, str) else format_class_extends(class_extends)
    return name + (f",{CLASS_EXTEND_KEY}={spec}" if spec else '')


@dataclass
class StitchConfig:
    """Model and hyperparameter combination used to configure LaneStitcher."""

    model_name: str
    model_path: str
    pred_dir: str
    thickness: int
    sample_stride: int
    extend_len: int
    turn_penalty: float
    merge_count: int          # 0 = report the un-merged (origin) output, for the S4 ablation
    do_clean: bool = True     # stage 3 refinement (clean_lines) on/off
    residual_pass: bool = True  # stage 2 residual extraction on/off
    class_extend_lens: dict = field(default_factory=dict)  # {class_id: px} overrides of extend_len

    @property
    def class_extends(self) -> str:
        return format_class_extends(self.class_extend_lens)

    @property
    def param_dir(self) -> str:
        return param_dir_name(self.thickness, self.sample_stride, self.extend_len,
                              self.turn_penalty, self.class_extends)

    def stitcher_kwargs(self) -> dict:
        """Constructor arguments of LaneStitcher that this combination fixes."""
        return dict(thickness=self.thickness, sample_stride=self.sample_stride,
                    extend_len=self.extend_len, class_extend_lens=dict(self.class_extend_lens))


def load_stitch_config(prefer_model=DEFAULT_MODEL):
    """Highest-F1 combination of an own sweep (total_performance.csv), else the published one."""
    csv_path = os.path.join(cfg.RESULT_PATH, "total_performance.csv")
    if os.path.exists(csv_path):
        return build_config_from_csv(csv_path)
    print(f"[config] {csv_path} not found -> using the published combination ({prefer_model})")
    return build_default_config(prefer_model)


def build_config_from_csv(csv_path):
    """Select the highest-F1(val) row from the CSV and build a StitchConfig."""
    frame = pd.read_csv(csv_path)
    metric = cfg.primary_metric_col(frame.columns)
    best = select_best_row(frame, metric)
    model_name = str(best["model_name"])
    model_path = resolve_model_path(model_name)
    class_extend_lens = parse_class_extends(best.get('class_extends', ''))
    print(f"[config] best: {model_name} thick={int(best['thicknesses'])} "
          f"stride={int(best['sample_strides'])} extend={int(best['extend_lens'])} "
          f"turn={float(best['turn_penalties'])} merge={int(best['merge_count'])} "
          f"cext={format_class_extends(class_extend_lens) or '-'} "
          f"{metric}={float(best[metric]):.4f}")
    return StitchConfig(
        model_name=model_name,
        model_path=model_path,
        pred_dir=cfg.pred_path(model_path, "validation"),
        thickness=int(best["thicknesses"]),
        sample_stride=int(best["sample_strides"]),
        extend_len=int(best["extend_lens"]),
        turn_penalty=float(best["turn_penalties"]),
        merge_count=max(int(best["merge_count"]), 0),
        class_extend_lens=class_extend_lens,
    )


def build_default_config(model_name):
    """Published combination (config.BEST_PARAMS), used when no sweep CSV is available."""
    model_path = resolve_model_path(model_name)
    return StitchConfig(model_name, model_path, cfg.pred_path(model_path, "validation"),
                        **cfg.BEST_PARAMS)


def resolve_model_path(model_name):
    """Model name -> path of the model directory where segmentation predictions are stored."""
    kind = "Internimage" if "internimage" in model_name.lower() else "mask2former"
    return os.path.join(cfg.DATA_ROOT, kind, cfg.MODEL_PREFIX + model_name)
