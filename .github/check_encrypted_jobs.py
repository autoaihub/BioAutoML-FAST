"""Regression checks for encrypted repository jobs using disposable signed models."""
import base64
from contextlib import chdir
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import Mock, patch
import uuid
from zipfile import ZipFile

from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from sklearn.dummy import DummyRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'App')]

from bioautoml import model_security
from bioautoml.model_artifacts import load_model, save_model, sign_web_model
from bioautoml.results_download import results_zip
from modules import jobs, repo
from utils.privacy import (JobExtractionError, JobUnlockError, decrypt_job_archive,
                           derive_key_from_password, encrypt_job_folder)


class EncryptedJobTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.repository = self.root / 'datasets'
        self.run = self.repository / 'fixture_dataset/runs/run_1'
        self.model = self.run / 'model/trained_model.sav'
        self.model.parent.mkdir(parents=True)
        self.job = self.root / 'jobs' / str(uuid.uuid4())
        self.local = self.job / 'model/trained_model.sav'
        self.local.parent.mkdir(parents=True)
        self.output = self.job / 'results/predictions/test_predictions.csv'
        self.output.parent.mkdir(parents=True)
        self.output.write_bytes(b'prediction\n3\n')
        (self.job / 'logs').mkdir()
        self.password = uuid.uuid4().hex
        self.salt = os.urandom(16)
        self.key = derive_key_from_password(self.password, self.salt)
        key = Ed25519PrivateKey.generate()
        public = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        trust = self.root / 'trust.json'
        trust.write_text(json.dumps({'keys': {'test': base64.b64encode(public).decode()}, 'revoked': []}))
        for ctx in (patch.object(model_security, '_signing_key', key), patch.object(model_security, '_key_id', 'test'),
                    patch.dict(os.environ, {'BIOAUTOML_TRUSTED_KEYS': str(trust)})):
            ctx.start()
            self.addCleanup(ctx.stop)
        save_model({'clf': DummyRegressor().fit([[1]], [3]), 'train': [[1]]}, self.model)
        sign_web_model(self.model)
        self.model_id = load_model(self.model).model_id
        (self.job / 'run.json').write_text(json.dumps({'model_id': self.model_id}))

    def encrypt(self):
        encrypt_job_folder(self.job, self.key, self.salt)
        self.assertFalse(self.local.exists())
        self.assertFalse(self.output.exists())

    def open(self, dirname):
        view = self.root / dirname
        view.mkdir(mode=0o700)
        warning = decrypt_job_archive(self.job, self.password, view, self.repository)
        with ZipFile(io.BytesIO(results_zip(view))) as archive:
            self.assertEqual(archive.read('results/predictions/test_predictions.csv'), b'prediction\n3\n')
            self.assertNotIn('model/trained_model.sav', archive.namelist())
        return view / 'model/trained_model.sav', warning

    def test_new_repository_job_survives_removal_of_repository(self):
        with patch.object(repo, 'get_current_job', return_value=Mock(get_id=lambda: self.job.name)), \
                patch.object(repo, 'manager'), patch.object(repo.subprocess, 'run') as runner:
            repo.submit_job.__wrapped__(str(self.run), None, str(self.job.parent), 'Structured data',
                                        'Load model', 'Prediction set')
        command = runner.call_args.args[0]
        self.assertEqual(command[command.index('--path_model') + 1], str(self.local))
        self.assertFalse(self.local.is_symlink())
        expected = self.model.read_bytes()
        self.encrypt()
        shutil.rmtree(self.repository)
        path, warning = self.open('new')
        self.assertIsNone(warning)
        self.assertFalse(path.is_symlink())
        self.assertEqual(path.read_bytes(), expected)
        self.assertEqual(load_model(path).model_id, self.model_id)

    def test_legacy_recovery_and_results_only(self):
        self.local.symlink_to(self.model)
        self.encrypt()
        enc = self.job / 'job_archive.enc'
        original = enc.read_bytes()
        path, warning = self.open('recovered')
        self.assertIsNone(warning)
        self.assertFalse(path.is_symlink())
        self.assertEqual(path.read_bytes(), self.model.read_bytes())
        # Keep the manifest and signature, but change a lazy section's bytes.
        with ZipFile(self.model) as z:
            members = {k: z.read(k) for k in z.namelist()}
        with ZipFile(self.model, 'w') as z:
            for k, data in members.items():
                z.writestr(k, data + b'changed' if k == 'exploration.joblib' else data)
        path, warning = self.open('tampered')
        self.assertIn('verified', warning)
        self.assertFalse(path.exists())
        self.model.unlink()
        path, warning = self.open('missing')
        self.assertIn('unavailable', warning)
        self.assertFalse(path.exists())
        self.assertEqual(enc.read_bytes(), original)

    def test_legacy_id_must_match(self):
        self.local.symlink_to(self.model)
        (self.job / 'run.json').write_text(json.dumps({'model_id': str(uuid.uuid4())}))
        self.encrypt()
        path, warning = self.open('mismatch')
        self.assertIn('model ID differs', warning)
        self.assertFalse(path.exists())

    def test_legacy_without_run_record_and_revoked_signer(self):
        self.local.symlink_to(self.model)
        (self.job / 'run.json').unlink()
        self.encrypt()
        self.assertIsNone(self.open('without-record')[1])
        (self.root / 'trust.json').write_text(json.dumps({'keys': {}, 'revoked': ['test']}))
        path, warning = self.open('untrusted')
        self.assertIn('verified', warning)
        self.assertFalse(path.exists())

    def test_model_link_resolving_outside_repository_is_never_recovered(self):
        outside = self.root / 'other.sav'
        self.model.rename(outside)
        self.model.symlink_to(outside)
        self.local.symlink_to(self.model)
        self.encrypt()
        path, warning = self.open('outside')
        self.assertIn('unavailable', warning)
        self.assertFalse(path.exists())

    def test_model_at_wrong_run_layout_is_not_recovered(self):
        wrong = self.repository / 'fixture_dataset/runs/run_2/model/trained_model.sav'
        wrong.parent.mkdir(parents=True)
        self.model.rename(wrong)
        self.local.symlink_to(wrong)
        self.encrypt()
        path, warning = self.open('other-run')
        self.assertIn('unavailable', warning)
        self.assertFalse(path.exists())

    def test_authentication_and_extraction_failures(self):
        self.encrypt()
        enc = self.job / 'job_archive.enc'
        (self.root / 'view').mkdir()
        with self.assertRaisesRegex(JobUnlockError, 'unlock'):
            decrypt_job_archive(self.job, self.password + 'x', self.root / 'view')
        enc.write_bytes(b'damaged token')
        with self.assertRaises(JobUnlockError):
            decrypt_job_archive(self.job, self.password, self.root / 'view')
        for name, link in [('unexpected-link', str(self.model)), ('../outside.csv', None)]:
            with self.subTest(name=name):
                buffer = io.BytesIO()
                with tarfile.open(fileobj=buffer, mode='w:gz') as tar:
                    tar.addfile(tarfile.TarInfo('partial.csv'))
                    member = tarfile.TarInfo(name)
                    if link:
                        member.type, member.linkname = tarfile.SYMTYPE, link
                    tar.addfile(member)
                enc.write_bytes(Fernet(self.key).encrypt(buffer.getvalue()))
                with self.assertRaisesRegex(JobExtractionError, 'safely extracted'):
                    decrypt_job_archive(self.job, self.password, self.root / 'view')
                self.assertEqual(list((self.root / 'view').iterdir()), [])
                self.assertFalse((self.root / 'outside.csv').exists())

    def test_results_only_jobs_page(self):
        from streamlit.testing.v1 import AppTest
        self.local.symlink_to(self.model)
        self.encrypt()
        self.model.unlink()
        temp = self.root / 'temp'
        temp.mkdir()
        with chdir(self.root), patch.object(jobs, 'manager') as manager, \
                patch('utils.retention.temporary_root', return_value=temp):
            manager.get_result.return_value = {'status': 'success', 'managed_example': True}
            app = AppTest.from_string('from modules.jobs import _runUI\n_runUI()').run(timeout=30)
            def submit(password):
                app.text_input(key='job_input').set_value(self.job.name)
                app.text_input[1].set_value(password)
                next(b for b in app.button if b.label == 'Submit').click()
                app.run(timeout=30)
                self.assertFalse(list(app.exception))

            submit(self.password)
            self.assertTrue(any('unavailable' in w.value for w in app.warning))
            self.assertEqual(app.get('download_button')[0].label, 'Download results (.zip)')
            submit(self.password + 'x')
            self.assertIn('Could not unlock', app.error[0].value)
            self.assertFalse(app.get('download_button'))
            (self.job / 'job_archive.enc').write_bytes(Fernet(self.key).encrypt(b'invalid tar'))
            submit(self.password)
            self.assertIn('could not be safely extracted', app.error[0].value)
            self.assertFalse(app.get('download_button'))
            self.assertFalse(list(temp.iterdir()))


if __name__ == '__main__':
    unittest.main()
