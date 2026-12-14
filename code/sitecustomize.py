# Debug for the postprocessing hang: `kill -USR1 <pid>` dumps all Python thread stacks.
# Loaded by every Python process (main and forkserver/spawn workers) through PYTHONPATH set in `run`.
# Written to stdout: Nextflow/CO only keep the task's stdout in the run's output log.
import faulthandler
import signal
import sys

faulthandler.register(signal.SIGUSR1, file=sys.stdout, all_threads=True)
