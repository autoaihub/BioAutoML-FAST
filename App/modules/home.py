from bioautoml.web_limits import SAMPLE_LIMIT_TEXT, sample_limit_error
from bioautoml.execution import run_path, timed, start_cli
from utils.example_files import InternalUploadedFile
from utils.execution import web_execution
import streamlit as st
import polars as pl
import pandas as pd
from io import StringIO
from Bio import SeqIO
import subprocess
import os
import csv
import string
import utils
import joblib
import time
import re
from pathlib import Path
from functools import partial
from utils.retention import job_directory, jobs_root
from utils import tasks
from rq import get_current_job
from utils.tasks import manager
from utils.db import TaskResultManager, TaskStatus
from utils.feature_extraction import test_extraction as extract_selected_test_features
from bioautoml.homology import DEFAULT_IDENTITY, DEFAULT_COVERAGE, validate_homology_settings, homology_warnings
from bioautoml.model_artifacts import load_model, update_model_summary


def homology_controls(data_type):
    """Percent-based sequence training controls; keep validation shared with CLI."""
    identity = st.number_input('Minimum sequence identity (%)', min_value=1.0, max_value=100.0,
                               value=DEFAULT_IDENTITY, step=1.0, key='homology_identity')
    coverage = st.number_input('Minimum alignment coverage of each sequence (%)', min_value=1.0, max_value=100.0,
                               value=DEFAULT_COVERAGE, step=1.0, key='homology_coverage')
    for message in homology_warnings(identity, coverage, data_type):
        st.warning(message)
    if data_type == 'Protein':
        st.caption('For short peptides, low identity alone is weak evidence of evolutionary relatedness.')
    st.caption('Defaults: 90% identity and 80% coverage of both sequences, for close-sequence redundancy control. '
               'Lower thresholds create broader groups. '
               'Post-selection CV is not nested evaluation. Highly connected datasets may not support the required folds.')
    return identity, coverage


def training_arguments(n_cpu=8, seed=63, search_seed=None, search_jobs=1, homology_aware=False,
                       homology_identity=DEFAULT_IDENTITY, homology_coverage=DEFAULT_COVERAGE, pruning=True,
                       filter_test_overlap=False):
    """Use the same explicit training controls for sequence and structured jobs."""
    arguments = ['--n_cpu', str(n_cpu), '--seed', str(seed),
                 '--search_seed', str(seed if search_seed is None else search_seed),
                 '--search_jobs', str(search_jobs), '--pruning' if pruning else '--no-pruning']
    if homology_aware:
        validate_homology_settings(homology_identity, homology_coverage)
        arguments.extend(['--homology_aware', '--homology_identity', str(homology_identity),
                          '--homology_coverage', str(homology_coverage)])
    if filter_test_overlap:
        if not homology_aware:
            raise ValueError('Test-overlap filtering requires homology-aware CV.')
        arguments.append('--filter_test_overlap')
    return arguments


@web_execution
def submit_job(train_files, test_files, predict_path, data_type, task, training, testing, tuning,
               seed=63, search_seed=None, n_cpu=8, search_jobs=1, homology_aware=False,
               homology_identity=DEFAULT_IDENTITY, homology_coverage=DEFAULT_COVERAGE, pruning=True,
               filter_test_overlap=False):
    """Process a single job - modified to be thread-safe."""

    job = get_current_job()
    job_id = job.get_id()
    manager.store_start(job_id, TaskStatus.RUNNING)

    job_path = os.path.join(predict_path, job_id)
    os.makedirs(job_path, exist_ok=True)

    log_path = run_path(job_path, "subprocess.log")

    try:
        if filter_test_overlap and (not homology_aware or testing != 'Test set' or not test_files):
            raise ValueError('Test-overlap filtering requires homology-aware training and a labelled test set.')
        if homology_aware and (training != 'Training set' or data_type == 'Structured data'):
            raise ValueError('Homology-aware CV requires training from sequence FASTA inputs.')
        if homology_aware:
            validate_homology_settings(homology_identity, homology_coverage)
        if training == "Training set":
            train_path = run_path(job_path, "train")
            os.makedirs(train_path)

            if data_type == "Structured data":
                save_path = os.path.join(train_path, "train.csv")
                with open(save_path, mode="wb") as f:
                    f.write(train_files.getvalue())

                df_train = pl.from_pandas(pd.read_csv(save_path).reset_index())
                df_train = df_train.rename({"index": "nameseq"})
                
                if task == "Regression":
                    df_train = df_train.with_columns(
                        pl.concat_str(["nameseq", "label"], separator="|").alias("nameseq")
                    )
                    
                    df_train = df_train.with_columns(pl.lit(train_files.name.split(".csv")[0]).alias("label"))

                df_labels = df_train.select(["label"])
                df_index = df_train.select(["nameseq"])
                df_train = df_train.drop(["nameseq", "label"])

                feat_path = run_path(job_path, "feat_extraction")
                os.makedirs(feat_path)
                
                df_train.write_csv(os.path.join(feat_path, "train.csv"))
                df_labels.write_csv(os.path.join(feat_path, "train_labels.csv"))
                df_index.write_csv(os.path.join(feat_path, "fnameseqtrain.csv"))

                if task == "Regression":
                    df_train = pl.read_csv(save_path).with_columns(pl.lit(train_files.name.split(".csv")[0]).alias("label"))
                    df_train.write_csv(save_path)

                command = [
                    "python",
                    "generation.py",
                    "--tuning", "150" if tuning else "0",
                    "--task",
                    "1" if task == "Regression" else "0",
                    "--train", os.path.join(feat_path, "train.csv"),
                    "--train_label", os.path.join(feat_path, "train_labels.csv"),
                    "--train_nameseq", os.path.join(feat_path, "fnameseqtrain.csv"),
                ]

                if test_files:
                    test_path = run_path(job_path, "test")
                    os.makedirs(test_path)

                    if testing == "Test set":
                        save_path = os.path.join(test_path, "test.csv")
                        with open(save_path, mode="wb") as f:
                            f.write(test_files.getvalue())
                        
                        df_test = pl.from_pandas(pd.read_csv(save_path).reset_index())
                        df_test = df_test.rename({"index": "nameseq"})
                        
                        if task == "Regression":
                            df_test = df_test.with_columns(
                                pl.concat_str(["nameseq", "label"], separator="|").alias("nameseq")
                            )
                            
                            df_test = df_test.with_columns(pl.lit(test_files.name.split(".csv")[0]).alias("label"))

                        df_labels = df_test.select(["label"])
                        df_index = df_test.select(["nameseq"])
                        df_test = df_test.drop(["nameseq", "label"])

                        df_index.write_csv(os.path.join(feat_path, "fnameseqtest.csv"))
                        df_test.write_csv(os.path.join(feat_path, "test.csv"))
                        df_labels.write_csv(os.path.join(feat_path, "test_labels.csv"))

                        if task == "Regression":
                            df_test = pl.read_csv(save_path).with_columns(pl.lit(test_files.name.split(".csv")[0]).alias("label"))
                            df_test.write_csv(save_path)
                            
                        command.append("--test")
                        command.append(os.path.join(feat_path, "test.csv"))
                        command.append("--test_label")
                        command.append(os.path.join(feat_path, "test_labels.csv"))
                        command.append("--test_nameseq")
                        command.append(os.path.join(feat_path, "fnameseqtest.csv"))
                    else:
                        save_path = os.path.join(test_path, "predicted.csv")
                        with open(save_path, mode="wb") as f:
                            f.write(test_files.getvalue())
                        
                        df_test = pd.read_csv(save_path).reset_index().rename(columns={"index": "nameseq"})
                        df_test["label"] = "Predicted"
                        df_test = pl.from_pandas(df_test)
                        df_index = df_test.select(["nameseq"])
                        df_labels = df_test.select(["label"])
                        df_test = df_test.drop(["nameseq", "label"])

                        df_index.write_csv(os.path.join(feat_path, "fnameseqtest.csv"))
                        df_test.write_csv(os.path.join(feat_path, "test.csv"))
                        df_labels.write_csv(os.path.join(feat_path, "test_labels.csv"))

                        df_test = pl.read_csv(save_path).with_columns(pl.lit("Predicted").alias("label"))
                        df_test.write_csv(save_path)

                        command.append("--test")
                        command.append(os.path.join(feat_path, "test.csv"))
                        command.append("--test_label")
                        command.append(os.path.join(feat_path, "test_labels.csv"))
                        command.append("--test_nameseq")
                        command.append(os.path.join(feat_path, "fnameseqtest.csv"))

                command.extend(training_arguments(n_cpu, seed, search_seed, search_jobs, homology_aware,
                                                  homology_identity, homology_coverage, pruning=pruning,
                                                  filter_test_overlap=filter_test_overlap))
                command.extend(["--output", job_path])

                with open(log_path, "w") as log_file:
                    subprocess.run(command, cwd="..", stdout=log_file, stderr=subprocess.STDOUT, text=True, check=True)

                utils.summary_stats(run_path(job_path, "train"), data_type, job_path, True)

                if test_files:
                    utils.summary_stats(run_path(job_path, "test"), data_type, job_path, True)
            
                update_model_summary(run_path(job_path, "trained_model.sav"),
                                     trust_unsigned=True,
                                     train_stats=pd.read_csv(run_path(job_path, "train_stats.csv")))
            else:
                if task == "Classification":
                    for file in train_files:
                        save_path = os.path.join(train_path, file.name)
                        with open(save_path, mode="wb") as f:
                            f.write(file.getvalue())
                elif task == "Regression":
                    save_path = os.path.join(train_path, train_files.name)
                    with open(save_path, mode="wb") as f:
                        f.write(train_files.getvalue())
                
                train_fasta = {os.path.splitext(f)[0] : os.path.join(train_path, f) for f in os.listdir(train_path) if os.path.isfile(os.path.join(train_path, f))}
            
                command = [
                    "python",
                    "engineering.py",
                    "--dtype", 
                    data_type,
                    "--task",
                    "1" if task == "Regression" else "0",
                    "--tuning",
                    "150" if tuning else "0",
                    "--fasta_train",
                ]

                command.extend(train_fasta.values())
                command.append("--fasta_label_train")
                command.extend(train_fasta.keys())

                if test_files:
                    test_path = run_path(job_path, "test")
                    os.makedirs(test_path)

                    if testing == "Test set":
                        if task == "Classification":
                            for file in test_files:
                                save_path = os.path.join(test_path, file.name)
                                with open(save_path, mode="wb") as f:
                                    f.write(file.getvalue())
                        elif task == "Regression":
                            save_path = os.path.join(test_path, test_files.name)
                            with open(save_path, mode="wb") as f:
                                f.write(test_files.getvalue())
                        
                        test_fasta = {os.path.splitext(f)[0] : os.path.join(test_path, f) for f in os.listdir(test_path) if os.path.isfile(os.path.join(test_path, f))}

                        command.append("--fasta_test")
                        command.extend(test_fasta.values())
                        command.append("--fasta_label_test")
                        command.extend(test_fasta.keys())
                    else:
                        save_path = os.path.join(test_path, "predicted.fasta")
                        with open(save_path, mode="wb") as f:
                            f.write(test_files.getvalue())
                        
                        command.append("--fasta_test")
                        command.append(save_path)
                        command.append("--fasta_label_test")
                        command.append("Predicted")

                command.extend(training_arguments(n_cpu, seed, search_seed, search_jobs, homology_aware,
                                                  homology_identity, homology_coverage, pruning=pruning,
                                                  filter_test_overlap=filter_test_overlap))
                command.extend(["--output", job_path])

                with open(log_path, "w") as log_file:
                    subprocess.run(command, cwd="..", stdout=log_file, stderr=subprocess.STDOUT, text=True, check=True)

                utils.summary_stats(run_path(job_path, "feat_extraction/train"), data_type, job_path, False)

                if test_files:
                    utils.summary_stats(run_path(job_path, "feat_extraction/test"), data_type, job_path, False)
            
                update_model_summary(run_path(job_path, "trained_model.sav"),
                                     trust_unsigned=True,
                                     train_stats=pd.read_csv(run_path(job_path, "train_stats.csv")))

        elif training == "Load model":
            save_path = run_path(job_path, "trained_model.sav")
            with open(save_path, mode="wb") as f:
                f.write(train_files.getvalue())

            model = load_model(save_path)

            command = [
                "python",
                "generation.py", 
                "--task",
                "0" if "label_encoder" in model else "1",
                "-path_model", save_path,
            ]

            if test_files:
                data_type = "Structured data"

                if "descriptors" in model:
                    df_descriptors = model["descriptors"]

                    if "NAC" in df_descriptors.columns:
                        data_type = "DNA/RNA"
                    else:
                        data_type = "Protein"

                if data_type == "Structured data":
                    test_path = run_path(job_path, "test")
                    os.makedirs(test_path)

                    feat_path = run_path(job_path, "feat_extraction")
                    os.makedirs(feat_path)

                    if testing == "Test set":
                        save_path = os.path.join(test_path, "test.csv")
                        with open(save_path, mode="wb") as f:
                            f.write(test_files[0].getvalue())
                        
                        df_test = pl.from_pandas(pd.read_csv(save_path).reset_index())
                        df_test = df_test.rename({"index": "nameseq"})

                        if "label_encoder" not in model:
                            df_test = df_test.with_columns(
                                pl.concat_str(["nameseq", "label"], separator="|").alias("nameseq")
                            )
                            
                            df_test = df_test.with_columns(pl.lit(test_files[0].name.split(".csv")[0]).alias("label"))

                        df_labels = df_test.select(["label"])
                        df_index = df_test.select(["nameseq"])
                        df_test = df_test.drop(["nameseq", "label"])

                        df_index.write_csv(os.path.join(feat_path, "fnameseqtest.csv"))
                        df_test.write_csv(os.path.join(feat_path, "test.csv"))
                        df_labels.write_csv(os.path.join(feat_path, "test_labels.csv"))

                        if "label_encoder" not in model:
                            df_test = pl.read_csv(save_path).with_columns(pl.lit(test_files[0].name.split(".csv")[0]).alias("label"))
                            df_test.write_csv(save_path)
                        
                        command.append("--test")
                        command.append(os.path.join(feat_path, "test.csv"))
                        command.append("--test_label")
                        command.append(os.path.join(feat_path, "test_labels.csv"))
                        command.append("--test_nameseq")
                        command.append(os.path.join(feat_path, "fnameseqtest.csv"))
                    else:
                        save_path = os.path.join(test_path, "predicted.csv")
                        with open(save_path, mode="wb") as f:
                            f.write(test_files.getvalue())
                        
                        df_test = pl.from_pandas(pd.read_csv(save_path).reset_index())
                        df_test = df_test.rename({"index": "nameseq"})
                        df_test = df_test.with_columns(pl.lit("Predicted").alias("label"))
                        df_index = df_test.select(["nameseq"])
                        df_labels = df_test.select(["label"])
                        df_test = df_test.drop(["nameseq", "label"])

                        df_index.write_csv(os.path.join(feat_path, "fnameseqtest.csv"))
                        df_test.write_csv(os.path.join(feat_path, "test.csv"))
                        df_labels.write_csv(os.path.join(feat_path, "test_labels.csv"))

                        df_test = pl.read_csv(save_path).with_columns(pl.lit("Predicted").alias("label"))
                        df_test.write_csv(save_path)

                        command.append("--test")
                        command.append(os.path.join(feat_path, "test.csv"))
                        command.append("--test_label")
                        command.append(os.path.join(feat_path, "test_labels.csv"))
                        command.append("--test_nameseq")
                        command.append(os.path.join(feat_path, "fnameseqtest.csv"))

                    utils.summary_stats(run_path(job_path, "test"), data_type, job_path, True)
                else:
                    test_path = run_path(job_path, "test")
                    os.makedirs(test_path)

                    if testing == "Test set":
                        if "label_encoder" in model:
                            for file in test_files:
                                save_path = os.path.join(test_path, file.name)
                                with open(save_path, mode="wb") as f:
                                    f.write(file.getvalue())
                        else:
                            for file in test_files:
                                save_path = os.path.join(test_path, file.name)
                                with open(save_path, mode="wb") as f:
                                    f.write(file.getvalue())

                        test_fasta = {os.path.splitext(f)[0] : os.path.join(test_path, f) for f in os.listdir(test_path) if os.path.isfile(os.path.join(test_path, f))}

                        extract_selected_test_features(job_path, test_fasta, model, data_type, n_cpu)

                        utils.summary_stats(run_path(job_path, "feat_extraction/test"), data_type, job_path, False)

                        command.extend(["--test", run_path(job_path, "best_descriptors/best_test.csv")])
                        command.extend(["--test_label", run_path(job_path, "feat_extraction/flabeltest.csv")])
                        command.extend(["--test_nameseq", run_path(job_path, "feat_extraction/fnameseqtest.csv")])
                    else:
                        save_path = os.path.join(test_path, "predicted.fasta")
                        with open(save_path, mode="wb") as f:
                            f.write(test_files.getvalue())
                        
                        test_fasta = {"Predicted" : os.path.join(test_path, f) for f in os.listdir(test_path) if os.path.isfile(os.path.join(test_path, f))}

                        extract_selected_test_features(job_path, test_fasta, model, data_type, n_cpu)

                        utils.summary_stats(run_path(job_path, "feat_extraction/test"), data_type, job_path, False)

                        command.extend(["--test", run_path(job_path, "best_descriptors/best_test.csv")])
                        command.extend(["--test_label", run_path(job_path, "feat_extraction/flabeltest.csv")])
                        command.extend(["--test_nameseq", run_path(job_path, "feat_extraction/fnameseqtest.csv")])

            command.extend(["--n_cpu", "-1"])
            command.extend(["--output", job_path])

            with open(log_path, "w") as log_file:
                subprocess.run(command, cwd="..", stdout=log_file, stderr=subprocess.STDOUT, text=True, check=True)
    except Exception as e:
        print(f"Error in job processing: {e}")
        raise

@st.dialog("Job submitted")
def job_submitted_dialog(job_id):
    st.success(
        f'Job submitted to the queue.\n\n'
        f'You can consult the results in **Jobs** using the following link:\n\n'
        f'**https://bioautoml.icmc.usp.br/?id={job_id}**\n\n'
        f'Save this link securely.'
    )
    st.markdown("**Job ID**")
    st.code(job_id, language=None)

import csv

def check_structured_data(uploaded_files, task):
    """
    Check whether each uploaded CSV file:
    1. Contains a column named 'label'
    2. The 'label' column contains only numerical values
    
    Returns:
        True if all conditions are satisfied for all files
        False otherwise
    """
    if not uploaded_files:
        return None

    if not isinstance(uploaded_files, list):
        uploaded_files = [uploaded_files]

    for f in uploaded_files:
        f.seek(0)

        try:
            reader = csv.reader(
                (line.decode("utf-8") if isinstance(line, bytes) else line)
                for line in f
            )

            header = next(reader)

            if "label" not in header:
                return False

            label_idx = header.index("label")

            for row in reader:
                # Skip empty rows
                if not row or len(row) <= label_idx:
                    return False

                value = row[label_idx].strip()

                # Reject empty values
                if value == "":
                    return False

                if task == "Regression":
                    # Check numeric (int or float)
                    try:
                        float(value)
                    except ValueError:
                        return False

        except Exception:
            return False

    return True

# Valid IUPAC nucleotide codes (DNA + RNA, including ambiguous)
_FASTA_NT_CHARS = frozenset("ACGTURYSWKMBDHVNacgturyswkmbdhvn")
# Valid IUPAC amino acid single-letter codes (including ambiguous/special)
_FASTA_AA_CHARS = frozenset("ACDEFGHIKLMNPQRSTVWYUOBZXJacdefghiklmnpqrstvwyuobzxj*-")

def validate_fasta(uploaded_file, data_type, task=None):
    """
    Validates a FASTA file's format and biological content.
    Returns (is_valid, error_message_or_None).
    """
    name = uploaded_file.name

    uploaded_file.seek(0)
    raw = uploaded_file.read()
    uploaded_file.seek(0)

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        try:
            text = raw.decode("latin-1")
        except Exception:
            return False, f"**{name}**: could not be read as a text file. Make sure it is a plain-text FASTA file."

    lines = text.splitlines()
    non_empty = [l for l in lines if l.strip()]

    if not non_empty:
        return False, f"**{name}**: file is empty."

    if not non_empty[0].startswith(">"):
        return False, (
            f"**{name}**: invalid FASTA format — the file must start with a header line "
            f"beginning with '>'. Make sure you are uploading a FASTA file and not a CSV or other format."
        )

    valid_chars = _FASTA_NT_CHARS if data_type == "DNA/RNA" else _FASTA_AA_CHARS

    seq_count = 0
    current_header = None
    header_line_no = 0
    has_sequence = False

    for line_no, raw_line in enumerate(lines, 1):
        line = raw_line.rstrip()
        if not line:
            continue

        if line.startswith(">"):
            if current_header is not None and not has_sequence:
                return False, (
                    f"**{name}**: header '>{current_header}' at line {header_line_no} "
                    f"has no sequence data."
                )

            header = line[1:].strip()
            if not header:
                return False, f"**{name}**: empty sequence header at line {line_no}."

            if task == "Regression":
                if "|" not in header:
                    return False, (
                        f"**{name}**: header '>{header}' at line {line_no} is missing the "
                        f"required '|value' label. Regression FASTA headers must follow the "
                        f"format '>sequence_name|numeric_value' (e.g. '>seq1|0.85')."
                    )
                value_str = header.rsplit("|", 1)[-1].strip()
                try:
                    float(value_str)
                except ValueError:
                    return False, (
                        f"**{name}**: header '>{header}' at line {line_no} has "
                        f"'|{value_str}' which is not a valid number."
                    )

            current_header = header
            header_line_no = line_no
            has_sequence = False
            seq_count += 1

        else:
            if current_header is None:
                return False, (
                    f"**{name}**: sequence data at line {line_no} appears before any header."
                )

            invalid = set(line) - valid_chars
            if invalid:
                inv_str = ", ".join(f"'{c}'" for c in sorted(invalid))
                dtype_label = "DNA/RNA" if data_type == "DNA/RNA" else "Protein"
                return False, (
                    f"**{name}**: unexpected character(s) {inv_str} in sequence at line {line_no} "
                    f"— not valid for {dtype_label}."
                )

            has_sequence = True

    if current_header is not None and not has_sequence:
        return False, (
            f"**{name}**: last header '>{current_header}' (line {header_line_no}) "
            f"has no sequence data."
        )

    if seq_count == 0:
        return False, f"**{name}**: no sequences found in file."

    return True, None


_APP = Path(__file__).resolve().parents[1]
home_logo = st.components.v2.component(
    "home_logo",
    html=(
        '<div class="brand">'
        + (_APP / "imgs/logo-animated.svg").read_text(encoding="utf-8").split("?>")[-1]
        + '<div class="controls"><button class="toggle" type="button"></button>'
        '<button class="replay" type="button" title="Replay logo animation" '
        'aria-label="Replay logo animation">↻</button></div></div>'
    ),
    css=(_APP / "css/home_logo.css").read_text(encoding="utf-8"),
    js=(_APP / "modules/home_logo.js").read_text(encoding="utf-8"),
)


def runUI():
    """Main Streamlit UI function with thread management."""
    if st.session_state.pop('_clear_home_credentials', False):
        st.session_state['home_email'] = ''
        st.session_state['home_password'] = ''

    with st.container(gap=None):
        home_logo(key="home_logo", data={"waiting": "cookie" not in st.session_state})
        st.markdown(
            '<p class="hero-subtitle">Empowering Breakthroughs in Life Sciences with End-to-End Machine Learning</p>',
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    _cards = [
        ("🧬", "Multi-Omics Ready", "Nucleotide, amino acid, and structured biological data — all supported out of the box"),
        ("🤖", "End-to-End AutoML", "Train classifiers or regressors with automatic feature extraction and model selection"),
        ("📊", "Deep Explainability", "SHAP values, confusion matrices, feature distributions, and 3D dimensionality reduction"),
        ("🗂️", "60+ Trained Models", "Ready-to-use models for anticancer peptides, non-coding RNAs, taste prediction, and more"),
    ]
    _c1, _c2, _c3, _c4 = st.columns(4)
    for _col, (_icon, _title, _text) in zip([_c1, _c2, _c3, _c4], _cards):
        with _col:
            st.markdown(
                f'<div class="feature-card">'
                f'<span class="feature-icon">{_icon}</span>'
                f'<div class="feature-title">{_title}</div>'
                f'<div class="feature-text">{_text}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    st.divider()

    with st.expander("Preparing your submission"):
        st.info(f"""
            Here you can **train a new model or load an existing model** to perform **classification or regression** on biological sequences.  
            You may optionally evaluate the model using a **labeled test set** or apply it to **unlabeled data for prediction**.

            {SAMPLE_LIMIT_TEXT}

            Each option and file uploader includes a **tooltip** with instructions about the **required file formats, labels, and submission rules**.
                
            The **Examples button** provides concrete submission examples to help you get started.

            Jobs are executed asynchronously and queued for processing. Once completed, results can be accessed in the **Jobs** module using the generated job ID. Optional email notification and submission encryption are available.
            """
        )

    queue_info = st.container()

    _, excol2, excol3 = st.columns([7, 1.2, 1.2])

    with excol2:
        sample_data = st.toggle("Use example", help="Use example data instead of submitted files.")

    with excol3:
        zip_path = "examples/home_examples.zip"
        with open(zip_path, "rb") as f:
            st.download_button(
                label="Examples",
                data=f,
                file_name="home_examples.zip",
                mime="application/zip",
                use_container_width=True,
                help="Download examples"
            )

    st.markdown('<div class="section-label">Configuration</div>', unsafe_allow_html=True)

    tuning = False  # default; overridden by the checkbox widget below when applicable
    pruning = True
    homology_aware = False
    filter_test_overlap = False
    homology_identity, homology_coverage = DEFAULT_IDENTITY, DEFAULT_COVERAGE

    if sample_data:
        training, testing = "Load model", "Test set"
        task, data_type = "Classification", "Protein"
        example_id = manager.get_example_job_id()
        if not example_id:
            st.info("The signed Model 22 example is unavailable on this installation. Turn off Use example to submit your own files.")
            return
        example_root = job_directory(example_id)
        example_model = Path(run_path(example_root, "trained_model.sav"))
        example_tests = [Path(run_path(example_root, "test", name)) for name in ("negative.fasta", "positive.fasta")]
        if not all(path.is_file() for path in [example_model, *example_tests]):
            st.info("The Model 22 example is missing its model or labeled test files. Turn off Use example to submit your own files.")
            return
    else:
        col1, col2 = st.columns(2)

        with col1:
            training = st.selectbox(":brain: Training", ["Training set", "Load model"],
                                    help="Training set evaluated with 10-fold cross-validation.")

            if training == "Training set":
                task = st.selectbox(":hammer_and_wrench: Task", ["Classification", "Regression"],
                                    help="Choose your machine learning predictive task.")
            else:
                task = None

        data_type_map = {
            "Nucleotide": "DNA/RNA",
            "Amino acid": "Protein",
            "Structured data": "Structured data",
        }

        with col2:
            testing = st.selectbox(":mag_right: Testing", ["No test set", "Test set", "Prediction set"],
                                    help="Whether to use a labeled testing set to evaluate the model, or alternatively, an unlabeled prediction set.")

            if training == "Training set":
                data_type_label = st.selectbox(":dna: Data type", list(data_type_map.keys()),
                                        help="Any sequence that includes ambiguous nucleotides or amino acids will be preprocessed, with all ambiguous characters removed.")

                data_type = data_type_map[data_type_label]
            else:
                data_type = None

    if training == "Training set" and data_type != "Structured data":
        checkcol1, checkcol2, checkcol3 = st.columns(3)

        with checkcol1:
            tuning = st.checkbox("Hyperparameter tuning", help="Whether to use hyperparameter tuning for the model (this can make the training take longer).")

        with checkcol2:
            homology_aware = st.checkbox(
                'Homology-aware cross-validation', value=False,
                help='Automatically keeps detected similar sequences in the same CV fold using MMseqs2. '
                     'Also audits supplied test sequences without changing their membership. Adds processing time.')

        with checkcol3:
            pruning = st.checkbox('Trial pruning', value=True,
                                  help='Stops unpromising search trials during cross-validation in both stages. '
                                       'Disabling it can increase training time; it does not disable search patience or time limits.')

        if homology_aware:
            homology_identity, homology_coverage = homology_controls(data_type)
            if testing == 'Test set':
                filter_test_overlap = st.checkbox(
                    'Exclude test sequences that match the training set', value=False,
                    help=f'Save retained FASTAs and evaluate test sequences without exact or detected similar training matches '
                         f'(identity ≥{homology_identity:g}%, coverage ≥{homology_coverage:g}% of each sequence). '
                         'Original files, predictions and full-test metrics are preserved. Training is unchanged.')
    elif training == "Training set":
        tuning = True
        pruning = st.checkbox('Trial pruning', value=True,
                              help='Stops unpromising tuning trials during cross-validation. '
                                   'Disabling it can increase training time; time limits remain unchanged.')
    checkcol1, checkcol2 = st.columns(2)

    with checkcol1:
        email = st.text_input("Email to notify when job finishes (Optional)", key='home_email', help="Held temporarily in memory for notifications; not saved in job records. The email provider receives this address.")

        # Simple validation (not strict): show warning if looks invalid
        if email:
            if not re.match(r"[^@]+@[^@]+\.[^@]+", email):
                st.warning("That doesn't look like a valid email address.")

    with checkcol2:
        password = st.text_input("Password to encrypt submission (Optional)", key='home_password', type='password', help="Encrypts completed results. The password is not persisted; the server processes plaintext during execution. Temporary credentials can be lost on restart, requiring resubmission.")

    # ── Configuration summary ──────────────────────────────────────────────
    summary = [('🎯', 'Mode', 'Train a new model' if training == 'Training set' else 'Load an existing model'),
               ('🔬', 'Evaluation', testing)]
    if sample_data:
        summary.extend([('🤖', 'Example model', 'Model 22 (blood-brain barrier peptides)'),
                        ('📋', 'Task', 'Classification'), ('🧬', 'Data type', 'Amino acid')])
    if training == 'Training set':
        summary.extend([('📋', 'Task', task), ('🧬', 'Data type', data_type_label),
                        ('⚙️', 'Tuning', 'On' if tuning else 'Off'),
                        ('✂️', 'Trial pruning', 'On' if pruning else 'Off')])
        if data_type != 'Structured data':
            summary.append(('🔁', 'Cross-validation', 'Homology-aware' if homology_aware else 'Standard'))
        if homology_aware:
            summary.extend([('🧩', 'Minimum identity', f'{homology_identity:g}%'),
                            ('📏', 'Minimum coverage (each sequence)', f'{homology_coverage:g}%')])
            if testing == 'Test set':
                summary.append(('🔍', 'Filter test overlap', 'On' if filter_test_overlap else 'Off'))
    if email:
        summary.append(('📧', 'Email notification', 'On'))
    if password:
        summary.append(('🔒', 'Encryption', 'On'))
    st.markdown(
        '<div class="config-summary-card">'
        '<strong class="card-title">Current Configuration</strong>'
        + '<div class="config-summary-items">'
        + ''.join(f'<span><span aria-hidden="true">{icon}</span> <b>{label}:</b> {value}</span>'
                  for icon, label, value in summary)
        + '</div>'
        + "</div>",
        unsafe_allow_html=True,
    )

    if not sample_data:
        st.markdown('<div class="section-label">Upload files</div>', unsafe_allow_html=True)

    with st.form("sequences_submit", clear_on_submit=True):
        if sample_data:
            st.caption("Labeled test set: negative.fasta and positive.fasta from the bundled example job.")
        elif training == "Training set":
            if testing == "No test set":
                if data_type == "Structured data":
                    train_files = st.file_uploader("Training set CSV file", accept_multiple_files=False, help='CSV file with the column "label" to indicate the row labels.')
                else:
                    if task == "Classification":
                        train_files = st.file_uploader("Training set FASTA files", accept_multiple_files=True, 
                                                       help="Separated by class (e.g. sRNA.fasta, rRNA.fasta, tRNA.fasta). Upload one FASTA file per class. If it is only two classes, name them as positive.fasta and negative.fasta.")
                    elif task == "Regression":
                        train_files = st.file_uploader("Training set FASTA file", accept_multiple_files=False, 
                                                       help="Single FASTA file with continuous target values appended to the end of the headers after the | character.")
            elif testing == "Test set":
                set1, set2 = st.columns(2)

                with set1:
                    if data_type == "Structured data":
                        train_files = st.file_uploader("Training set CSV file", accept_multiple_files=False, help='CSV file with the column "label" to indicate the row labels.')
                    else:
                        if task == "Classification":
                            train_files = st.file_uploader("Training set FASTA files", accept_multiple_files=True, 
                                                        help="Separated by class (e.g. sRNA.fasta, rRNA.fasta, tRNA.fasta). Upload one FASTA file per class. If it is only two classes, name them as positive.fasta and negative.fasta.")
                        elif task == "Regression":
                            train_files = st.file_uploader("Training set FASTA file", accept_multiple_files=False, 
                                                        help="Single FASTA file with continuous target values appended to the end of the headers after the | character.")
                with set2:
                    if data_type == "Structured data":
                        test_files = st.file_uploader("Test set CSV file", accept_multiple_files=False, help='CSV file with the column "label" to indicate the row labels.')
                    else:
                        if task == "Classification":
                            test_files = st.file_uploader("Test set FASTA files", accept_multiple_files=True, 
                                                        help="Separated by class (e.g. sRNA.fasta, rRNA.fasta, tRNA.fasta). Upload one FASTA file per class. If it is only two classes, name them as positive.fasta and negative.fasta.")
                        elif task == "Regression":
                            test_files = st.file_uploader("Test set FASTA file", accept_multiple_files=False, 
                                                        help="Single FASTA file with continuous target values appended to the end of the headers after the | character.")
            elif testing == "Prediction set":
                set1, set2 = st.columns(2)

                with set1:
                    if data_type == "Structured data":
                        train_files = st.file_uploader("Training set CSV file", accept_multiple_files=False, help='CSV file with the column "label" to indicate the row labels.')
                    else:
                        if task == "Classification":
                            train_files = st.file_uploader("Training set FASTA files", accept_multiple_files=True, 
                                                        help="Separated by class (e.g. sRNA.fasta, rRNA.fasta, tRNA.fasta). Upload one FASTA file per class. If it is only two classes, name them as positive.fasta and negative.fasta.")
                        elif task == "Regression":
                            train_files = st.file_uploader("Training set FASTA file", accept_multiple_files=False, 
                                                        help="Single FASTA file with continuous target values appended to the end of the headers after the | character.")
                with set2:
                    if data_type == "Structured data":
                        test_files = st.file_uploader("CSV file for prediction", accept_multiple_files=False, help='CSV file without column to indicate row labels.')
                    else:
                        test_files = st.file_uploader("FASTA file for prediction", accept_multiple_files=False, help="Single file for prediction (e.g. predict.fasta)")
        else:
            if testing == "No test set":
                train_files = st.file_uploader("Trained model file", accept_multiple_files=False, help="Only models generated by BioAutoML-FAST are accepted (e.g. trained_model.sav)")
            elif testing == "Test set":
                set1, set2 = st.columns(2)

                with set1:
                    train_files = st.file_uploader("Trained model file", accept_multiple_files=False, help="Only models generated by BioAutoML-FAST are accepted (e.g. trained_model.sav)")
                with set2:
                    test_files = st.file_uploader("Test set files", accept_multiple_files=True, 
                                                    help="Files accordingly to the loaded model (e.g., files separated by class if classification).")
            elif testing == "Prediction set":
                set1, set2 = st.columns(2)

                with set1:
                    train_files = st.file_uploader("Trained model file", accept_multiple_files=False, help="Only models generated by BioAutoML-FAST are accepted (e.g. trained_model.sav)")
                with set2:
                    test_files = st.file_uploader("Test set files", accept_multiple_files=False, 
                                                    help="File accordingly to the loaded model (e.g., continuous numerical value appended to the end of the header after the | character).")

        st.caption('Results are automatically deleted 30 days after completion. Please download them beforehand.')
        submitted = st.form_submit_button("Submit", use_container_width=True, type="primary")

    predict_path = str(jobs_root())

    if submitted:
        if sample_data:
            train_files = InternalUploadedFile(example_model)
            test_files = [InternalUploadedFile(path) for path in example_tests]
        else:
            # For non-structured sequence classification, require >= 2 class files
            if task and data_type != "Structured data":
                if training == "Training set" and task == "Classification":
                    if not train_files or len(train_files) < 2:
                        with queue_info:
                            st.error("Training set (classification) requires at least 2 classes (one FASTA per class).")
                        st.stop()

                # For non-structured sequence test set, require >= 2 class files for classification
                if testing == "Test set" and task == "Classification":
                    if not test_files or len(test_files) < 2:
                        with queue_info:
                            st.error("Test set (classification) requires at least 2 classes (one FASTA per class).")
                        st.stop()

                if training == "Training set" and task == "Regression":
                    if not train_files:
                        with queue_info:
                            st.error("Training set (Regression) requires one FASTA file.")
                        st.stop()

                if testing == "Test set" and task == "Regression":
                    if not test_files:
                        with queue_info:
                            st.error("Test set (Regression) requires one FASTA file.")
                        st.stop()

            if data_type:
                # For structured data training, require a single CSV for both tasks
                if training == "Training set" and data_type == "Structured data" and train_files is None:
                    with queue_info:
                        st.error("Training set requires 1 file with the column for labels (or continuous target for regression).")
                    st.stop()

                # For structured data test set, require single CSV
                if testing == "Test set" and data_type == "Structured data" and test_files is None:
                    with queue_info:
                        st.error("Test set requires 1 file with the column for labels (or continuous target for regression).")
                    st.stop()
            
            if training == "Load model":
                if not train_files:
                    with queue_info:
                        st.error("Please provide the trained model file.")
                    st.stop()

            # Test/prediction files required unless "No test set"
            if testing != "No test set" and not test_files:
                with queue_info:
                    st.error("Please upload the required test or prediction file(s).")
                st.stop()

            if testing == "No test set":
                test_files = None

            if training == "Training set":
                error = sample_limit_error(train_files, data_type, "Training set")
                if error:
                    with queue_info:
                        st.error(error)
                    st.stop()

            if testing in ["Test set", "Prediction set"]:
                error = sample_limit_error(test_files, data_type, testing)
                if error:
                    with queue_info:
                        st.error(error)
                    st.stop()

            # FASTA format and content validation
            if training == "Training set" and data_type in ("DNA/RNA", "Protein"):
                _regression_task = task if task == "Regression" else None

                # Duplicate class filename check for classification
                if task == "Classification" and isinstance(train_files, list):
                    _train_names = [f.name for f in train_files]
                    if len(_train_names) != len(set(_train_names)):
                        with queue_info:
                            st.error(
                                "Training set has duplicate file names. "
                                "Each class must have a unique filename."
                            )
                        st.stop()
                if task == "Classification" and testing == "Test set" and isinstance(test_files, list):
                    _test_names = [f.name for f in test_files]
                    if len(_test_names) != len(set(_test_names)):
                        with queue_info:
                            st.error(
                                "Test set has duplicate file names. "
                                "Each class must have a unique filename."
                            )
                        st.stop()

                # Validate each training FASTA file
                _train_list = train_files if isinstance(train_files, list) else [train_files]
                for _f in _train_list:
                    _ok, _err = validate_fasta(_f, data_type, _regression_task)
                    if not _ok:
                        with queue_info:
                            st.error(_err)
                        st.stop()

                # Validate test/prediction FASTA files
                if testing == "Test set":
                    _test_list = test_files if isinstance(test_files, list) else [test_files]
                    for _f in _test_list:
                        _ok, _err = validate_fasta(_f, data_type, _regression_task)
                        if not _ok:
                            with queue_info:
                                st.error(_err)
                            st.stop()
                elif testing == "Prediction set":
                    _ok, _err = validate_fasta(test_files, data_type, task=None)
                    if not _ok:
                        with queue_info:
                            st.error(_err)
                        st.stop()

            if data_type == "Structured data":
                if training == "Training set":
                    if not check_structured_data(train_files, task):
                        with queue_info:
                            st.error(
                                "Training set doesn't have a column named 'label' with numerical values only."
                            )
                        st.stop()

                if testing == "Test set":
                    if not check_structured_data(test_files, task):
                        with queue_info:
                            st.error(
                                "Test set doesn't have a column named 'label' with numerical values only."
                            )
                        st.stop()

        if homology_aware:
            try:
                validate_homology_settings(homology_identity, homology_coverage)
            except ValueError as error:
                st.error(str(error))
                st.stop()
        fn_kwargs = {
            "train_files": train_files,
            "test_files": test_files,
            "predict_path":  predict_path,
            "data_type": data_type,
            "task":      task,
            "training":  training,
            "testing":   testing,
            "tuning": tuning,
            "homology_aware": homology_aware,
            "filter_test_overlap": filter_test_overlap,
            "pruning": pruning,
            "homology_identity": homology_identity,
            "homology_coverage": homology_coverage,
            "seed": 63,
            "search_seed": 63,
            "n_cpu": 8,
            "search_jobs": 1,
            "email":     email,
            "password":  password
        }

        job_data = {
            "data_type": data_type,
            "task": task,
            "training_set": training == "Training set",
            "testing_set": testing,
            "tuning": tuning,
            "pruning": pruning if training == 'Training set' else None,
        }
        job_id = tasks.enqueue_task(submit_job, fn_kwargs=fn_kwargs, job_info=job_data)
        st.session_state['_clear_home_credentials'] = True

        job_submitted_dialog(job_id)

if __name__ == "__main__":
    runUI()
