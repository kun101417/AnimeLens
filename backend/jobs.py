"""Process-safe job exclusion and cooperative pause support."""
from contextlib import contextmanager
import sqlite3
import os
from functools import wraps
from .config import DATA

def check_pause():
    if (DATA/'STOP_REQUESTED').exists():
        raise InterruptedError('Pause requested')

@contextmanager
def writer_lock(name):
    path=DATA/f'.{name}_guard.sqlite3'
    c=sqlite3.connect(path,timeout=0)
    try:
        c.execute('CREATE TABLE IF NOT EXISTS guard(value INTEGER)')
        c.commit()
        c.execute('BEGIN IMMEDIATE')
        yield
    except sqlite3.OperationalError as e:
        if 'locked' in str(e):raise RuntimeError(f'Another {name} job is already running') from e
        raise
    finally:c.close()


@contextmanager
def collection_lock():
    # Only pipeline children inherit this marker; standalone collection holds
    # the pipeline guard, too, so it cannot enter during training or evaluation.
    if os.environ.get('ANIMELENS_PIPELINE_PID'):
        with writer_lock('collection'):yield
    else:
        with writer_lock('pipeline'):
            with writer_lock('collection'):yield


def locked_stage(function):
    """Standalone mutation stages cannot race an active supervised pipeline."""
    @wraps(function)
    def wrapped(*args,**kwargs):
        with collection_lock():return function(*args,**kwargs)
    return wrapped
