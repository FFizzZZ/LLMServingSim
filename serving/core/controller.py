import re
import signal
from collections import deque
from .logger import get_logger

# ASTRA-Sim's per-iteration report, the one line of its stdout the frontend
# has to parse. Compiled once: parse_output runs on every handshake, and at
# 8 NPUs a 10-request run makes 337,786 of them.
_ITERATION_RE = re.compile(
    r"sys\[(\d+)\] iteration (\d+) finished, (\d+) cycles, "
    r"exposed communication (\d+) cycles."
)

# How many of ASTRA-Sim's last stdout and stderr lines an exit error shows.
_TAIL_LINES = 20


class Controller():
    def __init__(self, total_num, stderr_path=None):
        self.end_dict = {}
        self.total_num = total_num
        # File that receives ASTRA-Sim's stderr; quoted by _backend_exit_error.
        self.stderr_path = stderr_path
        self.logger = get_logger(self.__class__)
        for i in range(total_num):
            self.end_dict[i] = -1


    def read_wait(self, p):
        """Read ASTRA-Sim's stdout up to the "Waiting" prompt.

        Every line before the prompt is the iteration report; ASTRA-Sim used
        to interleave a per-tick "Checking ..." line per NPU, which made this
        loop 3.07M reads on a 10-request 8-NPU run against 675k now. See the
        ASTRA_SIM_TRACE_POLLING note in the analytical backend's main.cc.
        """
        out = [""]
        while "Waiting" not in out[-1] and out[-1] != "Checking Non-Exited Systems ...\n":
            line = p.stdout.readline()
            if line == "":
                raise self._backend_exit_error(p, out)
            # For debugging
            # print(line, end='')
            out.append(line)
        return out

    def check_end(self, p):
        out = ["",""]
        while out[-2] != "All Request Has Been Exited\n" and out[-2] != "ERROR: Some Requests Remain\n":
            line = p.stdout.readline()
            if line == "":
                raise self._backend_exit_error(p, out)
            out.append(line)
            p.stdout.flush()
        print(out[-4], end='')
        print(out[-2], end='')
        return out

    def write_flush(self, p, input):
        # For debugging
        # print(input)
        try:
            p.stdin.write(input+'\n')
            p.stdin.flush()
        except BrokenPipeError:
            raise self._backend_exit_error(p, []) from None
        return

    def _backend_exit_error(self, p, stdout_lines):
        """Build the error that stops a run whose ASTRA-Sim exited early.

        ``readline()`` returns "" only at EOF, and a write fails with
        ``BrokenPipeError`` only once the backend has closed its stdin, so
        either way ASTRA-Sim is gone: crashed, exited on an error or killed.
        Reading on returned "" forever without blocking, so the frontend spun
        at 100% CPU and printed nothing (#95).

        ASTRA-Sim reports errors on both streams. Its spdlog loggers write to
        stdout (and to ``astra-sim/log/``); ``std::cerr``, ``assert`` and the
        memory backend write to stderr, which goes to ``self.stderr_path``.
        """
        try:
            p.stdin.close()
        except BrokenPipeError:
            pass
        # Drain stdout before waiting, so a backend still flushing into a full
        # pipe cannot block wait(). The write path has not read what ASTRA-Sim
        # printed after its last prompt; the read path is already at EOF.
        stdout_lines = [line for line in list(stdout_lines) + p.stdout.readlines() if line]
        status = p.wait()
        if status < 0:
            try:
                how = f"was killed by {signal.Signals(-status).name}"
            except ValueError:
                how = f"was killed by signal {-status}"
        else:
            how = f"exited with status {status}"
        message = [f"ASTRA-Sim {how} before the simulation finished."]
        if self.stderr_path is not None:
            try:
                with open(self.stderr_path, errors="replace") as f:
                    stderr_lines = list(deque(f, maxlen=_TAIL_LINES))
            except OSError:
                stderr_lines = []
            message.append(f"Last stderr lines (full output: {self.stderr_path}):")
            message += ["  " + line.rstrip("\n") for line in stderr_lines] or ["  (empty)"]
        message.append("Last stdout lines (backend logs: astra-sim/log/):")
        message += ["  " + line.rstrip("\n") for line in stdout_lines[-_TAIL_LINES:]] or ["  (empty)"]
        return RuntimeError("\n".join(message))

    def parse_output(self, output):
        match = _ITERATION_RE.search(output)
        if match:
            sys = int(match.group(1))
            id = int(match.group(2))
            cycle = int(match.group(3))
            com_cycle = int(match.group(4))

            if self.end_dict[sys] != id:
                self.logger.info(
                    "NPU[%d] iteration %d finished, %d cycles, exposed communication %d cycles.",
                    sys,
                    id,
                    cycle,
                    com_cycle,
                )
                self.end_dict[sys] = id
            return {'sys': sys, 'id': id, 'cycle': cycle}
        return