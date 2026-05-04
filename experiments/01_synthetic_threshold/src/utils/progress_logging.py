"""
experiments/01_synthetic_threshold/src/utils/progress_logging.py

Provides progress logging and ETA tracking for long experiment runs.

"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None


def format_duration(total_seconds: float) -> str:
    seconds = max(0, int(round(total_seconds)))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def build_logger(name: str, log_file: Path | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


class ProgressTracker:
    def __init__(
        self,
        *,
        total_steps: int,
        logger: logging.Logger,
        description: str,
        log_every: int = 2,
        enable_progress: bool = True,
    ) -> None:
        self.total_steps = max(1, total_steps)
        self.logger = logger
        self.description = description
        self.log_every = max(1, log_every)
        self.current_step = 0
        self.start_time = time.perf_counter()
        self.progress_bar = None

        should_show_progress = (
            enable_progress
            and tqdm is not None
            and sys.stdout.isatty()
        )
        if should_show_progress:
            self.progress_bar = tqdm(
                total=self.total_steps,
                desc=description,
                dynamic_ncols=True,
                leave=True,
            )

        self.logger.info("%s started: total_steps=%d", self.description, self.total_steps)

    def step(self, message: str) -> None:
        self.current_step += 1
        elapsed = time.perf_counter() - self.start_time
        average_step = elapsed / self.current_step
        remaining_steps = max(0, self.total_steps - self.current_step)
        eta = average_step * remaining_steps
        percent_complete = 100.0 * self.current_step / self.total_steps

        if self.progress_bar is not None:
            self.progress_bar.update(1)
            self.progress_bar.set_postfix_str(
                f"elapsed={format_duration(elapsed)} eta={format_duration(eta)}",
                refresh=False,
            )

        should_log = (
            self.current_step == 1
            or self.current_step == self.total_steps
            or self.current_step % self.log_every == 0
        )
        if should_log:
            self.logger.info(
                "%s progress %d/%d (%.1f%%) elapsed=%s eta=%s avg_step=%s %s",
                self.description,
                self.current_step,
                self.total_steps,
                percent_complete,
                format_duration(elapsed),
                format_duration(eta),
                format_duration(average_step),
                message,
            )

    def close(self) -> None:
        elapsed = time.perf_counter() - self.start_time
        if self.progress_bar is not None:
            self.progress_bar.close()
        self.logger.info("%s finished in %s", self.description, format_duration(elapsed))
