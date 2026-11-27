"""Ephemeral job credentials, kept separate from the durable RQ database."""
import base64
import io
import json
import os
from pathlib import Path, PurePosixPath
import secrets
import shutil
import tarfile
import tempfile
import zlib
import uuid

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from redis import Redis

from bioautoml.model_artifacts import load_model


SECRET_TTL = 30 * 24 * 3600


def private_store():
    connection = Redis.from_url(os.environ.get('PRIVATE_REDIS_URL', 'redis://127.0.0.1:6380/0'),
                                socket_connect_timeout=3, socket_timeout=3)
    # A different Redis database number is NOT sufficient: persistence is server-wide.
    configuration = {**connection.config_get('appendonly'), **connection.config_get('save')}
    if configuration.get('appendonly') != 'no' or configuration.get('save') != '':
        raise RuntimeError('The private Redis server must have AOF and snapshots disabled.')
    return connection


def private_key(reference):
    return 'bioautoml:private:' + str(uuid.UUID(reference))


def derive_key_from_password(password, salt):
    kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=390000)
    return base64.urlsafe_b64encode(kdf.derive(password.encode('utf-8')))


def store_credentials(email=None, password=None):
    if not email and not password:
        return None
    values = {}
    if email:
        values['email'] = email
    if password:
        salt = secrets.token_bytes(16)
        values.update(key=derive_key_from_password(password, salt), salt=salt)
    reference = str(uuid.uuid4())
    connection = private_store()
    try:
        with connection.pipeline(transaction=True) as pipeline:
            pipeline.hset(private_key(reference), mapping=values)
            pipeline.expire(private_key(reference), SECRET_TTL)
            pipeline.execute()
    except Exception:
        # Redis pipeline errors can include the complete HSET command. Never
        # propagate them to Streamlit/RQ, where arguments could reach logs.
        try:
            connection.delete(private_key(reference))
        except Exception:
            pass
        raise RuntimeError('Temporary credential storage unavailable; please try again.') from None
    return reference


def take_encryption_key(reference):
    if not reference:
        raise RuntimeError('Encryption credentials unavailable; please resubmit the job.')
    connection = private_store()
    with connection.pipeline(transaction=True) as pipeline:
        pipeline.hmget(private_key(reference), 'key', 'salt')
        pipeline.hdel(private_key(reference), 'key', 'salt')
        values, _ = pipeline.execute()
    if not all(values):
        raise RuntimeError('Encryption credentials expired or were lost after a restart; please resubmit.')
    return values


def take_email(reference):
    if not reference:
        return None
    connection = private_store()
    with connection.pipeline(transaction=True) as pipeline:
        pipeline.hget(private_key(reference), 'email')
        pipeline.delete(private_key(reference))
        value, _ = pipeline.execute()
    return value.decode('utf-8') if value else None


def discard_credentials(reference):
    if reference:
        private_store().delete(private_key(reference))


def encrypt_job_folder(job_path, key, salt):
    """Publish an archive only after encryption succeeds; do not ignore deletion errors."""
    root = Path(job_path)
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w:gz', dereference=False) as archive:
        archive.add(root, arcname='.')
    encrypted = Fernet(key).encrypt(buffer.getvalue())
    temporary = root / '.job_archive.enc.tmp'
    temporary.write_bytes(encrypted)
    os.chmod(temporary, 0o600)
    (root / 'job_salt.bin').write_bytes(salt)
    temporary.replace(root / 'job_archive.enc')
    for path in root.iterdir():
        if path.name in {'job_archive.enc', 'job_salt.bin'}:
            continue
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()


class JobUnlockError(ValueError):
    """The encrypted job failed authentication."""


class JobExtractionError(ValueError):
    """The job archive could not be read or safely extracted."""


def _extract_job_members(archive, destination):
    """Extract with the data filter, omitting only the historical repository link."""
    model_name = PurePosixPath('model/trained_model.sav')
    legacy_target = None
    seen_model = False

    def members():
        nonlocal legacy_target, seen_model
        for member in archive:
            name = PurePosixPath(member.name)
            if name.is_absolute() or '..' in name.parts:
                raise tarfile.FilterError('Invalid job member path.')
            if name == model_name:
                if seen_model:
                    raise tarfile.FilterError('Duplicate job model.')
                seen_model = True
                if member.issym() and Path(member.linkname).is_absolute():
                    legacy_target = Path(member.linkname)
                    continue
                if not member.isfile():
                    raise tarfile.FilterError('Unexpected job model member.')
            if member.islnk():
                # Never let tarfile materialize a skipped or forward link target
                # via its fallback lookup in the original archive.
                link = PurePosixPath(member.linkname)
                target = destination / link
                if link.is_absolute() or '..' in link.parts or target.is_symlink() or not target.is_file():
                    raise tarfile.FilterError('Invalid job hard link.')
            yield member

    archive.extractall(destination, members=members(), filter='data')
    return legacy_target


def _recover_repository_model(link, repository, view):
    """Return a display warning if this legacy job can only provide its results."""
    destination = view / 'model' / 'trained_model.sav'
    if destination.parent.is_symlink() or os.path.lexists(destination):
        raise tarfile.FilterError('Ambiguous destination for the repository model.')

    layout = ('runs', 'run_1', 'model', 'trained_model.sav')
    try:
        if '..' in link.parts or link.parts[-4:] != layout:
            raise ValueError('Unexpected repository model layout.')
        source = link.resolve(strict=True)
        relative = source.relative_to(Path(repository).resolve(strict=True))
        if relative.parts[1:] != layout or not source.is_file():
            raise ValueError('Invalid repository model location.')
    except (OSError, ValueError, RuntimeError):
        return 'The original Run 1 model is unavailable in this repository. You can still download the saved results.'

    destination.parent.mkdir(exist_ok=True)
    try:
        # Verify the exact copy that the viewer will use, including sections
        # that the normal lazy model loader would only verify on first access.
        shutil.copyfile(source, destination)
        model = load_model(destination)
        record_path = view / 'run.json'
        if record_path.exists():
            record = json.loads(record_path.read_bytes())
            if record.get('model_id', model.model_id) != model.model_id:
                destination.unlink()
                return 'The repository model ID differs from the one recorded by this job. You can still download the saved results.'
        model.verify_payloads()
    except Exception:
        destination.unlink(missing_ok=True)
        return 'The original Run 1 model could not be verified for this job. You can still download the saved results.'
    return None


def decrypt_job_archive(job_path, password, target_extract_path, repository='datasets'):
    """Open into a fresh private directory. Return a warning for results-only access."""
    job = Path(job_path)
    target = Path(target_extract_path)
    try:
        salt = (job / 'job_salt.bin').read_bytes()
        key = derive_key_from_password(password, salt)
        decrypted = Fernet(key).decrypt((job / 'job_archive.enc').read_bytes())
    except InvalidToken:
        raise JobUnlockError('Could not unlock this job. The password is incorrect or the encrypted file is damaged.') from None
    except OSError:
        raise JobExtractionError('The encrypted job files could not be read.') from None

    try:
        # Publish only a complete view. Failed extractions leave no partial files.
        # Keep the job ID prefix so retention can reclaim an interrupted view.
        with tempfile.TemporaryDirectory(dir=target.parent, prefix=target.name + '_') as staging:
            view = Path(staging)
            with tarfile.open(fileobj=io.BytesIO(decrypted), mode='r:gz', errorlevel=2) as archive:
                link = _extract_job_members(archive, view)
            warning = _recover_repository_model(link, repository, view) if link else None
            # This receipt is created after the encrypted archive is finalized.
            receipt = job / 'execution_summary.json'
            if receipt.is_file():
                output = view / receipt.name
                output.unlink(missing_ok=True)
                shutil.copyfile(receipt, output)
            view.chmod(0o700)
            view.replace(target)
            return warning
    except (tarfile.TarError, OSError, EOFError, ValueError, zlib.error):
        raise JobExtractionError('The job was unlocked, but its archive could not be safely extracted.') from None
