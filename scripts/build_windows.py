"""Build the 2-second windows in ``data/processed/windowed_v2/``.

This is the generation code previously held in ``notebooks/02_quality_checks.ipynb``.
Set ``DATA_DIR`` to the dataset folder first. Without ``--force`` it only checks the
existing outputs; with ``--force`` it rebuilds them and backs up the previous files.

    python scripts/build_windows.py --force
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.io import processed_root, discover_participants, discover_trials, load_recording
from src.preprocessing import select_real_imu_channels, preprocess_imu
from src.windowing import window_recording, validate_window_outputs

SAMPLING_FREQUENCY = 200.0
WINDOW_DURATION = 2.0
OVERLAP = 0.5
WINDOW_SIZE = int(round(WINDOW_DURATION * SAMPLING_FREQUENCY))
STEP_SIZE = int(round(WINDOW_SIZE * (1 - OVERLAP)))
WINDOW_OUTPUT_DIR = PROJECT_ROOT / 'data' / 'processed' / 'windowed_v2'


def inspect_output_layout(output_dir, expected_channels=None, expected_window_size=None,
                          expected_recordings=None):
    paths = {'sensors': output_dir / 'windowed_sensors.npy',
             'labels': output_dir / 'windowed_labels.csv',
             'metadata': output_dir / 'windowed_metadata.csv'}
    exists = {name: path.is_file() for name, path in paths.items()}
    report = {'exists': exists, 'valid': False, 'issues': [], 'shape': None}
    if not all(exists.values()):
        report['issues'] = [f'Missing output: {name}' for name, present in exists.items() if not present]
        return report
    try:
        array = np.load(paths['sensors'], mmap_mode='r')
        labels = pd.read_csv(paths['labels'])
        metadata = pd.read_csv(paths['metadata'])
        report['shape'] = list(array.shape)
        required_labels = {'activity_label', 'left_active', 'right_active'}
        required_metadata = {'window_id', 'participant_id', 'trial_id', 'activity_label',
                             'start_sample', 'end_sample', 'window_duration',
                             'sampling_frequency', 'window_index', 'sensor_channels'}
        missing_labels = required_labels - set(labels.columns)
        missing_metadata = required_metadata - set(metadata.columns)
        if missing_labels:
            report['issues'].append(f'Missing label columns: {sorted(missing_labels)}')
        if missing_metadata:
            report['issues'].append(f'Missing metadata columns: {sorted(missing_metadata)}')
        if array.ndim != 3:
            report['issues'].append('Sensor array is not three-dimensional')
        elif expected_channels is not None and array.shape[2] != expected_channels:
            report['issues'].append('Sensor channel count is incompatible')
        elif expected_window_size is not None and array.shape[1] != expected_window_size:
            report['issues'].append('Sensor window size is incompatible')
        if array.ndim == 3 and (array.shape[0] != len(labels) or array.shape[0] != len(metadata)):
            report['issues'].append('Sensor, label, and metadata window counts differ')
        for column in ('left_active', 'right_active'):
            if column in labels:
                values = pd.to_numeric(labels[column], errors='coerce')
                if values.isna().any() or not values.isin([0, 1]).all():
                    report['issues'].append(f'Label values in {column} are not all binary')
        if 'window_id' in metadata and (metadata['window_id'].isna().any() or metadata['window_id'].duplicated().any()):
            report['issues'].append('Metadata window IDs are missing or duplicated')
        if 'window_index' in metadata:
            indices = pd.to_numeric(metadata['window_index'], errors='coerce')
            if indices.isna().any() or indices.duplicated().any():
                report['issues'].append('Metadata window indices are missing or duplicated')
        if expected_recordings is not None and {'participant_id', 'trial_id'}.issubset(metadata.columns):
            expected = {(str(pid), str(tid)) for pid, tid in expected_recordings}
            actual = set(zip(metadata['participant_id'].astype(str), metadata['trial_id'].astype(str)))
            if expected - actual:
                report['issues'].append(f'Missing expected recordings: {sorted(expected - actual)[:10]}')
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        report['issues'].append(f'Could not inspect output files: {exc}')
    report['valid'] = not report['issues']
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the windowed dataset")
    parser.add_argument("--force", action="store_true", help="rebuild existing outputs")
    FORCE_REGENERATE = parser.parse_args(argv).force

    try:
        DATA_ROOT = processed_root()
    except (ValueError, FileNotFoundError) as exc:
        DATA_ROOT = None
        print('Dataset unavailable:', exc)

    recording_metas = []
    if DATA_ROOT:
        for participant in discover_participants(DATA_ROOT):
            recording_metas.extend(discover_trials(participant, DATA_ROOT))
    print('Recordings discovered:', len(recording_metas))

    # Keep channel ordering stable and real-IMU-only.
    CHANNEL_ORDER = None
    WINDOWED_ARRAY = None
    WINDOW_LABELS = None
    WINDOW_METADATA = None
    WINDOW_LOG = None

    if recording_metas:
        probe = load_recording(recording_metas[0], nrows=20)
        CHANNEL_ORDER = select_real_imu_channels(probe['sensor'].columns)
    EXPECTED_RECORDINGS = [(r['participant_id'], r['trial_id']) for r in recording_metas]

    legacy = (inspect_output_layout(DATA_ROOT, len(CHANNEL_ORDER or []), WINDOW_SIZE)
              if DATA_ROOT else {'valid': False,
                                 'exists': {'sensors': False, 'labels': False, 'metadata': False},
                                 'issues': ['DATA_ROOT is unavailable']})
    print('Mounted root-level legacy output compatibility (read-only):', legacy)
    legacy_xlsx = DATA_ROOT / 'windowed_labels.xlsx' if DATA_ROOT else None
    if legacy_xlsx and legacy_xlsx.exists() and legacy_xlsx.stat().st_size == 0:
        print('Ignoring zero-byte legacy spreadsheet:', legacy_xlsx)

    existing = (inspect_output_layout(WINDOW_OUTPUT_DIR, len(CHANNEL_ORDER or []), WINDOW_SIZE)
                if WINDOW_OUTPUT_DIR else {'valid': False,
                                          'exists': {'sensors': False, 'labels': False, 'metadata': False},
                                          'issues': ['WINDOW_OUTPUT_DIR is unavailable']})
    print('Existing local windowed_v2 output check:', existing)

    if existing['valid'] and not FORCE_REGENERATE:
        print('Compatible local windowed_v2 outputs detected; generation skipped.')
    elif any(existing['exists'].values()) and not FORCE_REGENERATE:
        print('Existing local windowed_v2 outputs are incomplete or invalid; use --force to replace them after staged validation.')
    elif FORCE_REGENERATE:
        print('Explicit local windowed_v2 regeneration requested. Existing files are backed up only after the staged replacement validates.')
        if not DATA_ROOT or not DATA_ROOT.is_dir() or not recording_metas:
            raise ValueError('Set DATA_DIR to the mounted dataset root (or its processed folder) before generation')
        if not CHANNEL_ORDER:
            raise ValueError('No real IMU channels were found; refusing to generate outputs')

        WINDOW_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        try:
            stage_context = tempfile.TemporaryDirectory(prefix='.windowed-stage-', dir=WINDOW_OUTPUT_DIR)
        except OSError as exc:
            raise OSError(f'Cannot create staging files in {WINDOW_OUTPUT_DIR}; check local project-folder write access before regenerating outputs: {exc}') from exc
        with stage_context as temp_name:
            stage = Path(temp_name)
            window_dir = stage / 'recording_windows'
            window_dir.mkdir()
            labels_parts = []
            metadata_parts = []
            recording_logs = []
            eligible_recordings = []
            frequencies = []
            total_windows = 0

            for index, recording_meta in enumerate(recording_metas, start=1):
                if not recording_meta.get('activity_path'):
                    raise ValueError(f"No activity-label file for {recording_meta['participant_id']}/{recording_meta['trial_id']}")
                recording = load_recording(recording_meta)
                selected = select_real_imu_channels(recording['sensor'].columns)
                if selected != CHANNEL_ORDER:
                    raise ValueError(f"Inconsistent sensor channels in {recording['participant_id']}/{recording['trial_id']}")
                recording['sensor'], preprocessing_log = preprocess_imu(recording['sensor'], selected)
                array, labels, metadata, log = window_recording(
                    recording, CHANNEL_ORDER, window_size=WINDOW_SIZE,
                    overlap=OVERLAP, step_size=STEP_SIZE,
                    sampling_frequency=SAMPLING_FREQUENCY)
                record_validation = validate_window_outputs(
                    array, labels, metadata, CHANNEL_ORDER,
                    expected_recordings=[(recording['participant_id'], recording['trial_id'])]
                    if len(metadata) else None)
                if not record_validation['valid']:
                    raise ValueError(f"Invalid generated windows for {recording['participant_id']}/{recording['trial_id']}: {record_validation['issues']}")
                if len(metadata):
                    eligible_recordings.append((recording['participant_id'], recording['trial_id']))
                    metadata = metadata.copy()
                    metadata['window_index'] = range(total_windows, total_windows + len(metadata))
                    total_windows += len(metadata)
                    np.save(window_dir / f'{index:06d}.npy', array)
                    labels_parts.append(labels)
                    metadata_parts.append(metadata)
                frequencies.append(log['sampling_frequency'])
                recording_logs.append({'participant_id': recording['participant_id'],
                                       'trial_id': recording['trial_id'],
                                       'preprocessing': preprocessing_log,
                                       'windowing': log})
                if index % 25 == 0 or index == len(recording_metas):
                    print(f'Processed {index}/{len(recording_metas)} recordings; {total_windows} complete windows staged.')

            if frequencies and max(frequencies) - min(frequencies) > 0.02 * SAMPLING_FREQUENCY:
                raise ValueError('Recordings have inconsistent sampling frequencies; refusing to combine them')
            labels = (pd.concat(labels_parts, ignore_index=True) if labels_parts else
                      pd.DataFrame(columns=['activity_label', 'left_active', 'right_active']))
            metadata_columns = ['window_id', 'participant_id', 'trial_id', 'activity_label',
                                'start_sample', 'end_sample', 'start_time', 'end_time',
                                'window_duration', 'sampling_frequency', 'window_index', 'sensor_channels']
            metadata = (pd.concat(metadata_parts, ignore_index=True) if metadata_parts else
                        pd.DataFrame(columns=metadata_columns))
            stage_array_path = stage / 'windowed_sensors.npy'
            staged_array = np.lib.format.open_memmap(
                stage_array_path, mode='w+', dtype=np.float64,
                shape=(total_windows, WINDOW_SIZE, len(CHANNEL_ORDER)))
            offset = 0
            for saved_array in sorted(window_dir.glob('*.npy')):
                batch = np.load(saved_array, mmap_mode='r')
                staged_array[offset:offset + len(batch)] = batch
                offset += len(batch)
            if offset != total_windows:
                raise ValueError(f'Staged window count mismatch: copied {offset}, expected {total_windows}')
            staged_array.flush()
            del staged_array
            labels.to_csv(stage / 'windowed_labels.csv', index=False)
            metadata.to_csv(stage / 'windowed_metadata.csv', index=False)

            validation = inspect_output_layout(
                stage, expected_channels=len(CHANNEL_ORDER),
                expected_window_size=WINDOW_SIZE,
                expected_recordings=eligible_recordings)
            print('Staged output validation:', validation)
            if not validation['valid']:
                raise ValueError('Generation stopped: staged outputs failed validation; mounted outputs were not changed')

            output_names = ['windowed_sensors.npy', 'windowed_labels.csv', 'windowed_metadata.csv']
            backup_dir = WINDOW_OUTPUT_DIR / f"windowed_backup_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
            backup_dir.mkdir()
            backed_up = []
            installed = []
            try:
                for name in output_names:
                    original = WINDOW_OUTPUT_DIR / name
                    if original.exists():
                        os.replace(original, backup_dir / name)
                        backed_up.append(name)
                for name in output_names:
                    os.replace(stage / name, WINDOW_OUTPUT_DIR / name)
                    installed.append(name)
            except OSError:
                for name in installed:
                    (WINDOW_OUTPUT_DIR / name).unlink(missing_ok=True)
                for name in backed_up:
                    os.replace(backup_dir / name, WINDOW_OUTPUT_DIR / name)
                backup_dir.rmdir()
                raise
            print('Installed validated local windowed_v2 outputs:', {name: str(WINDOW_OUTPUT_DIR / name) for name in output_names})
            if backed_up:
                print('Previous outputs backed up to:', backup_dir)
            WINDOW_LOG = {'n_recordings': len(recording_logs), 'n_windows': total_windows,
                          'recording_logs': recording_logs}
    else:
        print('No output was changed. Use --force to rebuild the local windowed_v2 outputs.')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
