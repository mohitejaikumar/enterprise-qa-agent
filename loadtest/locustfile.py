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

Environment:
    QA_LIMIT     distinct questions to cycle through (default 100)
    QA_REQUESTS  requests to send before stopping (default QA_LIMIT; 0 runs until -t)
    QA_TAG       sent as `tag`, so the request log can be filtered (default "load")
    QA_WAIT      seconds each user waits between requests (default 0)

Locust rows, request type SSE: `ttft` (start to the first token, or to the answer when the
request abstains), `answer` (start to the answer event), `total` (start to done). A request
that gets a non-200, an `error` event or no `done` is a failure on `total`; its ttft and
answer still count when they arrived. The POST row is the time to the response headers.
"""

import itertools
import json
import os
import time

from locust import HttpUser, constant, task
from locust.exception import StopUser

from enterprise_qa.data import load_questions
from enterprise_qa.eval_sets import load_split
from enterprise_qa.latency import parse_sse

LIMIT = int(os.environ.get("QA_LIMIT", "100"))
REQUESTS = int(os.environ.get("QA_REQUESTS", str(LIMIT)))
TAG = os.environ.get("QA_TAG", "load")
WAIT = float(os.environ.get("QA_WAIT", "0"))
TIMEOUT = 300  # seconds; a slow answer is a data point, a hung one a failure


def dev_questions(limit: int) -> list[str]:
    ids = set(load_split()["dev"])
    return [q.question for q in load_questions() if q.question_id in ids][:limit]


QUESTIONS = dev_questions(LIMIT)
_issued = itertools.count()  # gevent runs users on one thread, so next() needs no lock
_finished = itertools.count(1)


class StreamError(Exception):
    pass


class AskUser(HttpUser):
    host = "http://127.0.0.1:8000"
    wait_time = constant(WAIT)

    def report(self, name: str, ms: float, error: Exception | None = None) -> None:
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
        body = {"question": question, "tag": TAG}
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
