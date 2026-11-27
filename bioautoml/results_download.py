"""Package the saved, user-facing outputs of an opened job."""
from io import BytesIO
import os
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


def results_zip(job_path):
    root = Path(job_path)
    if not root.is_dir():
        raise FileNotFoundError('The opened job is no longer available.')

    # Walk only output directories. Model bundles, uploaded data and feature
    # matrices can be large and may contain copies of the training data.
    output_trees = ('results/metrics', 'results/predictions', 'results/figures',
                    'results/filtered_test_fastas', 'reports', 'logs')
    output_roots = {'results', 'results/descriptors', *output_trees}
    summaries = {'run.json', 'execution_summary.json', 'timings.csv', 'performance_summary.csv'}
    buffer = BytesIO()
    with ZipFile(buffer, 'w', compression=ZIP_DEFLATED, compresslevel=3) as archive:
        for directory, children, names in os.walk(root):
            parent = Path(directory)
            relative = parent.relative_to(root).as_posix()
            inside_output_tree = any(
                relative == tree or relative.startswith(tree + '/') for tree in output_trees)
            children[:] = sorted(name for name in children if not (parent / name).is_symlink() and
                                 (inside_output_tree or (parent / name).relative_to(root).as_posix() in output_roots))
            if relative == 'results':
                continue
            for name in sorted(names):
                path = parent / name
                if path.is_symlink() or not path.is_file():
                    continue
                if relative == '.' and name not in summaries:
                    continue
                if relative == 'results/descriptors' and name not in {'feature_importance.tsv', 'selected_descriptors.csv'}:
                    continue
                archive.write(path, path.relative_to(root))
    return buffer.getvalue()
