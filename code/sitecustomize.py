# Debug for the postprocessing hang: `kill -USR1 <pid>` dumps all Python thread stacks to stderr.
# Loaded by every Python process (main and forkserver/spawn workers) through PYTHONPATH set in `run`.
import faulthandler
import signal

faulthandler.register(signal.SIGUSR1, all_threads=True)
