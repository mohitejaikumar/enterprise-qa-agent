"""Load test of `POST /api/ask`: streams each answer and times it as a reader sees it (Phase 4).

    # 100 distinct dev questions, 4 at a time, then stop (the server must be running)
    QA_LIMIT=100 QA_TAG=load-u4 uv run --group load locust -f loadtest/locustfile.py \
        --headless -u 4 -r 1 --host http://127.0.0.1:8000 --only-summary \
        --csv data/cache/metrics/locust-load-u4
    uv run python -m enterprise_qa.latency --tag load-u4

Locust 2.48 has no flag to stop after a number of requests, so this file stops the run itself
once QA_REQUESTS requests have finished; `-t 10m` also works as a time limit.

Each user sends the next question from a shared counter, so N requests cover N distinct dev
questions (in id order, the first QA_LIMIT of them) before any repeats, and every run sends
the same questions in the same order. Never the test split. The wait between requests is 0,
so the load is a closed loop: as many requests in flight as users (-u).

Step load (capacity test, docs/capacity.md): with QA_STEPS set, the users rise step by step
and the run stops after the first step that fails. A step is judged on the requests that
finished while it ran: it fails when their ttft P99 is over QA_TTFT_P99_MS or more than
QA_MAX_ERRORS of them failed. The last step that passed is the usable capacity. Each request
is tagged TAG-uN (N users at the time it was sent), so the server's stage times can be read
per step; the step table goes to data/cache/metrics/ramp-TAG.json.

    QA_STEPS=1,2,4,8,12,16,20,24 QA_LIMIT=300 QA_TAG=ramp uv run --group load locust \
        -f loadtest/locustfile.py --headless --host http://127.0.0.1:8000 --only-summary

Environment:
    QA_LIMIT        distinct questions to cycle through (default 100)
    QA_REQUESTS     requests to send before stopping (default QA_LIMIT, or 0 with QA_STEPS;
                    0 runs until -t)
    QA_TAG          sent as `tag`, so the request log can be filtered (default "load")
    QA_WAIT         seconds each user waits between requests (default 0)
    QA_STEPS        users per step, e.g. 1,2,4,8 (default: no steps, -u users throughout)
    QA_STEP_S       seconds per step (default 120)
    QA_TTFT_P99_MS  a step fails above this ttft P99 (default 12000)
    QA_MAX_ERRORS   a step fails above this share of failed requests (default 0.01)

Locust rows, request type SSE: `ttft` (start to the first token, or to the answer when the
request abstains), `answer` (start to the answer event), `total` (start to done). A request
that gets a non-200, an `error` event or no `done` is a failure on `total`; its ttft and
answer still count when they arrived. The POST row is the time to the response headers.
"""

import itertools
import json
import os
import time
from datetime import UTC, datetime

from locust import HttpUser, LoadTestShape, constant, task
from locust.exception import StopUser

from enterprise_qa import retries
from enterprise_qa.config import load_config
from enterprise_qa.data import load_questions
from enterprise_qa.eval_sets import load_split
from enterprise_qa.latency import count_retries, format_ramp, parse_sse, ramp_step

LIMIT = int(os.environ.get("QA_LIMIT", "100"))
STEPS = [int(n) for n in os.environ.get("QA_STEPS", "").split(",") if n.strip()]
REQUESTS = int(os.environ.get("QA_REQUESTS", "0" if STEPS else str(LIMIT)))
TAG = os.environ.get("QA_TAG", "load")
WAIT = float(os.environ.get("QA_WAIT", "0"))
STEP_S = float(os.environ.get("QA_STEP_S", "120"))
TTFT_P99_MS = float(os.environ.get("QA_TTFT_P99_MS", "12000"))
MAX_ERRORS = float(os.environ.get("QA_MAX_ERRORS", "0.01"))
TIMEOUT = 300  # seconds; a slow answer is a data point, a hung one a failure


def dev_questions(limit: int) -> list[str]:
    ids = set(load_split()["dev"])
    return [q.question for q in load_questions() if q.question_id in ids][:limit]


QUESTIONS = dev_questions(LIMIT)
_issued = itertools.count()  # gevent runs users on one thread, so next() needs no lock
_finished = itertools.count(1)
_users = {"now": 0}  # users in the current step, for the tag
_samples: list[tuple[float, str, float, bool]] = []  # (finished at, name, ms, failed)


def utc(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, UTC).isoformat(timespec="milliseconds")


class StreamError(Exception):
    pass


class AskUser(HttpUser):
    host = "http://127.0.0.1:8000"
    wait_time = constant(WAIT)

    def report(self, name: str, ms: float, error: Exception | None = None) -> None:
        _samples.append((time.time(), name, ms, error is not None))
        self.environment.events.request.fire(
            request_type="SSE", name=name, response_time=ms, response_length=0,
            exception=error, context={"tag": TAG},
        )  # fmt: skip

    @task
    def ask(self) -> None:
        index = next(_issued)
        if REQUESTS and index >= REQUESTS:
            raise StopUser()
        try:
            self.stream(QUESTIONS[index % len(QUESTIONS)])
        finally:
            if REQUESTS and next(_finished) == REQUESTS:
                self.environment.runner.quit()

    def stream(self, question: str) -> None:
        body = {"question": question, "tag": f"{TAG}-u{_users['now']}" if STEPS else TAG}
        start = time.perf_counter()

        def since() -> float:
            return (time.perf_counter() - start) * 1000

        seen: set[str] = set()
        error: Exception | None = None
        with self.client.post(
            "/api/ask", json=body, stream=True, catch_response=True, timeout=TIMEOUT,
            name="/api/ask (headers)",
        ) as response:  # fmt: skip
            if response.status_code != 200:  # 0 when the connection failed
                error = StreamError(f"HTTP {response.status_code}")
                response.failure(error)
                self.report("total", since(), error)
                return
            response.success()
            try:
                lines = (b.decode() for b in response.iter_lines(chunk_size=None))
                for event, data in parse_sse(lines):
                    if event in ("token", "answer") and "ttft" not in seen:
                        seen.add("ttft")
                        self.report("ttft", since())
                    if event == "answer":
                        seen.add("answer")
                        self.report("answer", since())
                    elif event == "error" and error is None:
                        failed = json.loads(data)
                        error = StreamError(f"{failed.get('stage')}: {failed.get('message')}")
                    elif event == "done":
                        seen.add("done")
                        break
                if "done" not in seen:
                    error = error or StreamError("stream ended without done")
            except Exception as e:  # a dropped connection or a bad event is a failed request
                error = error or e
            self.report("total", since(), error)


class StepLoad(LoadTestShape):
    """Users per QA_STEPS; stops after the first step that fails, or after the last one."""

    abstract = not STEPS  # without QA_STEPS, -u sets the users as before

    def __init__(self) -> None:
        super().__init__()
        self.began: float | None = None
        self.rows: list[dict] = []

    def judge(self, step: int) -> bool:
        start = self.began + step * STEP_S
        end = start + STEP_S
        window = [x for x in _samples if start <= x[0] < end]
        row = ramp_step(
            STEPS[step], STEP_S,
            ttfts=[ms for _, name, ms, _ in window if name == "ttft"],
            totals=[ms for _, name, ms, bad in window if name == "total" and not bad],
            failed=sum(1 for _, name, _, bad in window if name == "total" and bad),
            target_ms=TTFT_P99_MS, max_error_rate=MAX_ERRORS,
        )  # fmt: skip
        row["retries"] = count_retries(retries.log_path(), utc(start), utc(end))
        row["from"], row["to"] = utc(start), utc(end)
        self.rows.append(row)
        out = load_config().paths.cache / "metrics" / f"ramp-{TAG}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        settings = {"steps": STEPS, "step_s": STEP_S, "ttft_p99_ms": TTFT_P99_MS,
                    "max_errors": MAX_ERRORS, "questions": LIMIT}  # fmt: skip
        out.write_text(json.dumps({"tag": TAG, **settings, "rows": self.rows}, indent=2) + "\n")
        print(format_ramp(self.rows), flush=True)
        return row["passed"]

    def tick(self) -> tuple[int, float] | None:
        now = time.time()
        if self.began is None:
            self.began = now
        step = int((now - self.began) // STEP_S)
        while len(self.rows) < min(step, len(STEPS)):
            if not self.judge(len(self.rows)):
                return None
        if step >= len(STEPS):
            return None
        _users["now"] = STEPS[step]
        return STEPS[step], STEPS[step]
