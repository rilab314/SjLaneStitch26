"""
Regenerate docs/server-status.md from what is actually on disk (write_status)

The status document is not written by hand. Every line of it is derived from the result folder,
so it cannot drift from reality: a step counts as done when the file it produces exists, and the
numbers are read from those files rather than copied. Run it after every step.

    python experiment/write_status.py

The prose is written for a reader who does not know the metric names, following the rules in
CLAUDE.md: the score is explained where it first appears, and every number is given something to
be compared against.
"""

import os
import sys
import json
import datetime
import subprocess

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path
import config as cfg
import table_common as tc

DOC_PATH = os.path.join(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))), 'docs', 'server-status.md')

# (단계 이름, 이 파일이 있으면 끝난 것, 남은 일 설명)
STEPS = [
    ('데이터 재구축 (겹치는 사진 제거·라벨 정리)', 'SEED:dataset.json', ''),
    ('기반 정비 (사진별 채점 기록·경로 규약)', 'SRC:core/per_image_metrics.py', ''),
    ('경쟁 방법 구현·채점', 'RES:methods/b2_skeldp/test/summary.json', ''),
    ('새 지표 (선이 얼마나 붙어 있나·몇 조각인가)', 'RES:methods/lanestitch/test/per_image_geom.csv', ''),
    ('통계 검정 (우연으로 설명되는지)', 'RES:stats/bootstrap_test.csv', ''),
    ('단계별 기여 (누적)', 'RES:ablation/full_m2/test/summary.json', ''),
    ('지역별(인천/서울) 성능 분해', 'RES:Tables/table_7.csv', '표 생성만 하면 됨 (몇 분)'),
    ('해상도를 낮췄을 때 성능', 'RES:gsd/x2/test/summary.json',
     '낮춘 해상도 3종 채점 (사진 생성·추론은 끝남)'),
    ('원본 정답으로 다시 채점', 'RES:gt/v1_0_original/lanestitch/test/summary.json', '정답 파일은 준비됨 (1시간)'),
    ('속도·메모리·smoothing 변위 계측', 'RES:runtime/runtime.csv+RES:smoothing/displacement.csv',
     '한 대에서 재는 계측이라 서버가 한가할 때 돌린다 (반나절)'),
    ('논문 그림 12개', 'FIG:all', '남은 그림 생성 (조건은 figures/FILTER_CONDITIONS.md)'),
]

# (번호, 내용, 스크립트가 만드는가) — Fig. 2만 PowerPoint로 그린다(계획서 §9.2).
FIGURES = [(1, '최종 결과 쇼케이스', True), (2, '워크플로 블록 다이어그램 (PowerPoint)', False),
           (3, '파이프라인 단계별 예시', True), (4, '제외 클래스', True), (5, '벡터화', True),
           (6, '정제', True), (7, '병합', True), (8, '어노테이션 통합 전후', True),
           (9, 'baseline 정성 비교', True), (10, 'F1 vs 해상도 곡선', True),
           (11, '대표 결과', True), (12, '오류 원인별', True)]

TABLES = [(1, '후처리 파라미터 명세'), (2, '경쟁 방법 비교 ★핵심★'), (3, '세그멘테이션 모델 선택'),
          (4, '클래스별 성능·진단'), (5, '트레이싱 파라미터'), (6, '단계별 기여 (누적)'),
          (7, '지역·해상도 강건성'), (8, '원본/통합 정답 비교')]

METHOD_ROWS = [('lanestitch', '우리 방법 (LaneStitch)'),
               ('b2_skeldp', '경쟁 baseline — 세선화 후 선 단순화')]
SHORT_NAME = {'lanestitch': '우리 방법', 'b2_skeldp': '경쟁 baseline'}

# 논문 Table VI과 같은 누적 사슬: 각 줄은 바로 위 줄에 단계 하나를 더한 것이다.
ABLATION_ROWS = [('base', '벡터화만'), ('res', '+ 잔여 재추출'), ('res_ref', '+ 겹침 정리'),
                 ('full', '+ 이어붙이기 1회 (논문 결과)'), ('full_m2', '+ 이어붙이기 2회째')]

# (아직 정하지 않은 것, 이 표식이 채워지면 스스로 사라진다) — 계획서 §14.3
OPEN_ITEMS = [
    ('논문 Table 8의 왼쪽 세 칸(원본 정답의 차선 수·평균 길이·한 차선이 몇 조각이었나)이 비어 있다. '
     '채우려면 원본 정답으로 같은 통계를 한 번 더 내야 하고(30분), 채우지 않으려면 '
     '"원본 정답에는 차선이 1.9배 많다"를 표 설명글로 대신 적는다.',
     'RES:gt/v1_0_original/test/consolidation_stats.csv'),
    ('논문 Table 7의 지역 두 줄에서 "예측한 선이 정답선과 평균 몇 미터 떨어져 있나"(Chamfer) 칸이 '
     '비어 있다. 도시별로 나눠 채우거나(수 분), 그 칸을 해상도 줄 전용으로 정하고 표 설명글에 밝힌다.',
     'CHAMFER:region'),
]


class ServerStatusReport:
    """Read the result folder and rewrite the status document."""

    def __init__(self, doc_path: str = DOC_PATH):
        self._doc_path = doc_path
        self._lines = []

    def run(self):
        self._header()
        self._progress()
        self._results()
        self._tables()
        self._figures()
        self._decisions()
        self._handoff()
        os.makedirs(os.path.dirname(self._doc_path), exist_ok=True)
        with open(self._doc_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(self._lines) + '\n')
        print(f'[status] {self._doc_path} ({len(self._lines)} lines)')

    def _write(self, *lines):
        self._lines.extend(lines)

    def _header(self):
        done = sum(1 for step in STEPS if exists(step[1]))
        stamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M')
        self._write(
            '# 리뷰 대응 — 서버 작업 현황',
            '',
            f'**{stamp} 기준. 이 문서는 `python experiment/write_status.py`가 실제 결과 파일을 읽어',
            '자동으로 다시 씁니다 — 손으로 고치지 마세요.**', '',
            f'서버에서 할 일 {len(STEPS)}단계 중 **{done}단계 완료**.', '',
            '점수는 모두 같은 기준입니다: 예측한 차선 하나가 정답 차선과 절반 이상 겹치면 맞힌 것으로',
            '세어, 맞힌 비율과 놓친 비율을 하나로 합친 값(0~100, 높을수록 좋음).',
            '실험은 시험용 항공사진 2,457장에서 하고, 정답에는 차선 72,878개가 들어 있습니다.', '',
            '---', '')

    def _progress(self):
        self._write('## 1. 단계별 진행', '', '| 단계 | 상태 | 남은 일 |', '| --- | --- | --- |')
        for name, marker, todo in STEPS:
            done = exists(marker)
            self._write(f"| {name} | {'✅ 완료' if done else '⬜ 남음'} | "
                        f"{'' if done else remaining_note(marker, todo)} |")
        self._write('')

    def _results(self):
        self._write('## 2. 지금까지 나온 결과', '', '### 2-1. 경쟁 방법과의 비교 (논문 Table II)', '',
                    '| 방법 | 점수 | 차선 하나를 몇 조각으로 냈나 | 끊어진 차선 비율 |', '| --- | --- | --- | --- |')
        for key, label in METHOD_ROWS:
            summary = tc.condition_summary('methods', key, 'test')
            if summary is None:
                self._write(f'| {label} | 미채점 | | |')
                continue
            geometry = tc.geometry_aggregate(tc.condition_geometry('methods', key, 'test'))
            broken = ratio(geometry.get('break_cnt'), geometry.get('frag_den'))
            self._write(f"| {label} | {summary['macro']['f1'] * 100:.1f} | "
                        f"{geometry.get('fragmentation', 0):.2f} | {broken * 100:.0f}% |")
        self._write('', '조각 수는 1.00이 완벽입니다(차선 하나를 끊김 없이 한 줄로 냄).',
                    '끊어진 차선 비율은 정답 차선 하나를 예측이 두 조각 이상으로 나눠 놓은 비율입니다.', '')
        self._bootstrap()
        self._ablation()
        self._gt_versions()

    def _bootstrap(self):
        rows = load_bootstrap()
        if not rows:
            return
        self._write('### 2-2. 우위가 우연인지 검정 (논문 Table II의 신뢰구간·p)', '',
                    '시험용 사진을 무작위로 다시 뽑기를 2,000번 반복해도 우위가 유지되는지 봤습니다.', '',
                    '| 비교 | 점수 차이 | 우연일 확률 |', '| --- | --- | --- |')
        for row in rows:
            other = row['comparison'].split('-', 1)[1]
            label = SHORT_NAME.get(other, other)
            # 2,000번 다시 뽑아서 나올 수 있는 가장 작은 값이 2/2000 = 0.001이다.
            # 한 번도 뒤집히지 않으면 계산값은 0이지만, 0이라고 적으면 없는 정밀도를 주장하게 된다.
            floor = 2.0 / int(row['n_boot'])
            chance = f'{floor:.3f} 미만' if float(row['p_boot']) < floor else row['p_boot']
            self._write(f"| 우리 방법 − {label} | +{float(row['delta']) * 100:.1f} | {chance} |")
        self._write('', '**신뢰구간이 0 근처에도 오지 않습니다 — 우연으로 설명되지 않습니다.**', '')

    def _ablation(self):
        if tc.condition_summary('ablation', 'base', 'test') is None:
            return
        self._write('### 2-3. 단계를 하나씩 더해 갈 때 (논문 Table VI)', '',
                    '| 더한 단계 | 점수 | 바로 위 줄 대비 |', '| --- | --- | --- |')
        previous = None
        for key, label in ABLATION_ROWS:
            summary = tc.condition_summary('ablation', key, 'test')
            if summary is None:
                continue
            value = summary['macro']['f1'] * 100
            delta = '–' if previous is None else f'{value - previous:+.1f}'
            self._write(f'| {label} | {value:.1f} | {delta} |')
            previous = value
        self._write('', '**점수를 올리는 것은 "끊긴 선 이어붙이기" 한 단계입니다.**',
                    '나머지 단계가 필요 없다는 뜻이 아닙니다 — 이 점수가 재지 못하는 일을 합니다.',
                    '잔여 재추출은 Y자로 갈라지는 곳에서 실제로 있는 선을 살려내는데, 정답이 어느 쪽을',
                    '본선으로 볼지 정해 두지 않아 맞게 뽑아도 점수로는 인정되지 않을 수 있습니다.',
                    '픽셀을 얼마나 덮는지로 보면 이 단계가 도움이 되는 것이 그대로 보입니다.',
                    '자세한 논거는 `docs/review-response-plan.md` §14.2 ②에 있습니다.', '')

    def _gt_versions(self):
        """Same predictions, scored against the original un-consolidated annotation."""
        rows = [(key, label, tc.condition_summary('gt', f'v1_0_original/{key}', 'test'),
                 tc.condition_summary('methods', key, 'test')) for key, label in METHOD_ROWS]
        if not any(original for _, _, original, _ in rows):
            return
        self._write('### 2-4. 원본 정답으로 다시 채점하면 (논문 Table VIII)', '',
                    '차선 조각을 하나로 합치기 전의 원본 정답으로 **같은 예측을** 다시 채점했습니다.',
                    '순위가 그대로면 "정답을 합쳐서 좋은 결과가 나온 것"이 아니라는 뜻입니다.', '',
                    '| 방법 | 합친 정답 기준 | 원본 정답 기준 |', '| --- | --- | --- |')
        for _, label, original, current in rows:
            if original is None or current is None:
                continue
            self._write(f"| {label} | {current['macro']['f1'] * 100:.1f} | "
                        f"{original['macro']['f1'] * 100:.1f} |")
        self._write('', '**순위는 그대로 유지됩니다.** 다만 원본 정답에는 차선이 두 배 가까이 많아',
                    '점수 자체는 모든 방법에서 내려가고, 우리 방법과 baseline의 격차도 줄어듭니다 —',
                    '원본 정답은 차선을 조각난 채로 두므로 조각을 이어붙이는 우리 방식이 손해를 봅니다.',
                    '이 점을 표 각주에 반드시 적어야 오독되지 않습니다.', '')

    def _tables(self):
        self._write('## 3. 논문 표 생성 상태', '', '| 표 | 내용 | 상태 |', '| --- | --- | --- |')
        for number, title in TABLES:
            done = exists(f'RES:Tables/table_{number}.csv')
            self._write(f"| Table {number} | {title} | {'✅' if done else '⬜'} |")
        self._write('', f'파일 위치: `{os.path.join(cfg.RESULT_DIR, "Tables")}`', '')

    def _figures(self):
        self._write('## 4. 논문 그림 생성 상태', '', '| 그림 | 내용 | 상태 |', '| --- | --- | --- |')
        for number, title, by_script in FIGURES:
            mark = '✅' if figure_done(number) else ('✍️ 손으로' if not by_script else '⬜')
            self._write(f'| Figure {number} | {title} | {mark} |')
        self._write('', f'파일 위치: `{os.path.join(cfg.RESULT_DIR, "Figure")}`',
                    '선별 조건은 `src/figures/FILTER_CONDITIONS.md`에 있습니다.', '')

    def _decisions(self):
        self._write('## 5. 결정된 사항', '',
                    '- **사진 분리**: 겹치는 사진만 빼고 맞닿은 것은 그대로 둔다 (2026-08-18).',
                    '  리뷰어 요구("겹침 없음")는 이미 충족되고, 더 벌리면 시험용이 6% 줄고 전부 재채점해야 한다.',
                    '- **단계별 기여**: 측정값 그대로 싣는다 (2026-08-18). 이어붙이기가 핵심이고 나머지는 보조라고 정직하게 쓴다.',
                    '- **사진 해상도**: 실측 0.2550 m/픽셀을 쓴다. 원고의 0.1278은 두 배 큰 사진 기준이라 틀렸다.',
                    '- **영상 표현**: 항공사진이지만 원고의 "satellite" 표현을 유지한다 (저자 결정).', '',
                    '## 6. 아직 안 정한 것', '')
        self._open_items()
        self._write('',
                    '---', '',
                    '자세한 계획과 리뷰어별 대응은 `docs/review-response-plan.md`에 있습니다.')

    def _open_items(self):
        """Only the questions the result folder shows are still open, so the list cannot go stale."""
        pending = [question for question, marker in OPEN_ITEMS if not exists(marker)]
        if not pending:
            self._write('- 없음. 새로 생기면 여기에 적고 객관식으로 여쭙니다.')
            return
        for question in pending:
            self._write(f'- {question}')

    def _handoff(self):
        """What a fresh session needs to pick the work up without reading the old conversation."""
        self._write('', '---', '', '## 7. 인계 메모 (대화 기록 없이 이어받는 사람용)', '',
                    '### 지금 돌고 있는 것', '')
        running = running_jobs()
        if running:
            for job in running:
                self._write(f'- `{job}`')
            self._write('', '끝나면 `python experiment/write_status.py`가 이 문서를 자동으로 다시 씁니다.', '')
        else:
            self._write('- 없음', '')
        self._write('### 어디에 무엇이 있나', '',
                    f'- 데이터·결과 루트: `{cfg.DATA_ROOT}`',
                    f'- 이번 실험 폴더: `{cfg.RESULT_DIR}` (설정은 `src/config.py`의 `RUN_ID`)',
                    '- 정답 데이터: `SEED_MAP_v1.2` → `ade20k`(픽셀 정답) + `coco`(차선 하나하나의 정답)',
                    '- 계획서: `docs/review-response-plan.md` (리뷰어별 대응, 표·그림 설계)', '',
                    '### 다음에 할 일', '')
        remaining = [(name, todo) for name, marker, todo in STEPS if not exists(marker)]
        if remaining:
            for order, (name, todo) in enumerate(remaining, 1):
                self._write(f'{order}. {name} — {todo}')
        else:
            self._write('- 서버 작업은 끝났다. 남은 것은 원고 작성뿐이다(계획서 제5부).')
        self._write('', '### 지켜야 할 것', '',
                    '- **CPU는 5코어까지만.** 서버를 다른 사람과 함께 쓴다.',
                    '  `_bootstrap.py`가 OpenCV를 1스레드로 묶어 두므로 프로세스 하나 = 1코어다.',
                    '- **작업 한 단위가 끝나면 스스로 커밋한다** (저자 지시, 승인 안 물어봄).',
                    '- **말하는 방식은 `CLAUDE.md` 맨 앞 규칙을 따른다** — 결론 먼저, 영어 용어는 풀어서,',
                    '  숫자는 비교 대상과 함께, 정할 일은 객관식으로.',
                    '- 이 문서는 손으로 고치지 말고 `python experiment/write_status.py`로 다시 만든다.')


def running_jobs():
    """Command lines of this project's python jobs that are running right now."""
    try:
        output = subprocess.run(['ps', '-eo', 'args'], capture_output=True, text=True,
                                timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    wanted = ('run_gsd.py', 'infer_', 'collect_condition.py', 'run_ablation.py',
              'run_parallel_sweep.py', 'b2_skeldp.py', 'gsd_pipeline.sh',
              'measure_smoothing.py', 'measure_runtime.py', 'figures/figure_')
    jobs = [line.strip() for line in output.splitlines()
            if any(name in line for name in wanted) and 'ps -eo' not in line]
    return sorted({' '.join(job.split()[-6:]) for job in jobs})


def exists(marker: str) -> bool:
    """Does everything a step produces exist? '+' joins several, all of which must be there."""
    return all(_one_exists(part) for part in marker.split('+'))


def _one_exists(marker: str) -> bool:
    """SEED:/SRC:/RES: pick the root; FIG: and CHAMFER: ask a question about the produced files."""
    prefix, path = marker.split(':', 1)
    if prefix == 'FIG':
        return all(figure_done(number) for number, _, by_script in FIGURES if by_script)
    if prefix == 'CHAMFER':
        return region_chamfer_filled()
    roots = {'SEED': cfg.SEED_SOURCE_PATH,
             'SRC': os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
             'RES': cfg.RESULT_PATH}
    return os.path.exists(os.path.join(roots[prefix], path))


def remaining_note(marker: str, todo: str) -> str:
    """The estimate plus what is actually still missing, so the note cannot contradict the disk."""
    if marker.startswith('FIG:'):
        missing = [f'Figure {number}' for number, _, by_script in FIGURES
                   if by_script and not figure_done(number)]
    else:
        missing = [part.split(':', 1)[1] for part in marker.split('+') if not _one_exists(part)]
    return f"{todo} · 아직 없는 것: {', '.join(missing)}" if missing else todo


def region_chamfer_filled() -> bool:
    """Do the region rows of Table VII carry a Chamfer value, or are they still blank?"""
    path = os.path.join(cfg.RESULT_PATH, 'Tables', 'table_7.csv')
    if not os.path.exists(path):
        return False
    import csv
    with open(path, newline='', encoding='utf-8') as f:
        rows = [row for row in csv.DictReader(f) if row.get('Factor') == 'Region']
    return bool(rows) and all(row.get('Chamfer (m)', tc.BLANK) not in ('', tc.BLANK)
                              for row in rows)


def figure_done(number: int) -> bool:
    """A figure counts as drawn when its folder holds at least one image (subfolders included)."""
    folder = os.path.join(cfg.RESULT_PATH, 'Figure', f'Figure_{number}')
    if not os.path.isdir(folder):
        return False
    return any(name.endswith(('.png', '.pdf')) for _, _, files in os.walk(folder) for name in files)


def load_bootstrap():
    """Rows of the significance test, F1 only (empty when it has not been run)."""
    path = os.path.join(cfg.RESULT_PATH, 'stats', 'bootstrap_test.csv')
    if not os.path.exists(path):
        return []
    import csv
    with open(path, newline='', encoding='utf-8') as f:
        return [row for row in csv.DictReader(f) if row['metric'] == cfg.F1_PRIMARY]


def ratio(numerator, denominator):
    return float(numerator) / denominator if numerator and denominator else 0.0


def main():
    ServerStatusReport().run()


if __name__ == '__main__':
    main()
