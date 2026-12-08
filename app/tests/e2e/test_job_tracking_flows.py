# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

"""
E2E tests for operations that outlive the page that started them.

Job endpoints are answered by the test so every state can be held while the
user navigates, reloads or loses the connection. Everything else is live.
"""

from __future__ import annotations

import re
import time
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

import pytest
from playwright.sync_api import APIRequestContext
from playwright.sync_api import Locator
from playwright.sync_api import Page
from playwright.sync_api import Route
from playwright.sync_api import expect

JOBS_URL = re.compile(r".*/api/jobs(/[^?]*)?$")


###############################################################################
class JobServer:
    """Plays the server side of one dataset validation job."""

    def __init__(self, page: Page, subject: str) -> None:
        self.subject = subject
        self.job: dict[str, Any] | None = None
        self.offline = False
        self.hold_start = False
        self.held_starts: list[Route] = []
        self.status_requests = 0
        self.cancel_requests = 0
        page.route("**/api/datasets/analyze", self._start)
        page.route(JOBS_URL, self._jobs)

    def _start(self, route: Route) -> None:
        if self.hold_start:
            self.held_starts.append(route)
            return
        self.accept(route)

    def accept(self, route: Route) -> None:
        self.job = {
            "job_id": uuid4().hex,
            "job_type": "dataset_validation",
            "status": "running",
            "progress": 40,
            "result": None,
            "error": None,
            "subject": self.subject,
            "cancel_requested": False,
            "created_at": time.time(),
        }
        route.fulfill(
            json={
                **self.job,
                "message": "Dataset validation started.",
                "poll_interval": 0.5,
            }
        )

    def _jobs(self, route: Route) -> None:
        if self.offline:
            route.abort("connectionrefused")
            return
        path = urlparse(route.request.url).path.rstrip("/")
        if path.endswith("/api/jobs"):
            route.fulfill(json=[self.job] if self.job else [])
            return
        assert self.job is not None
        if path.endswith("/cancel"):
            self.cancel_requests += 1
            self.job["cancel_requested"] = True
        else:
            self.status_requests += 1
        route.fulfill(json=self.job)

    def settle(self, status: str, **changes: Any) -> None:
        assert self.job is not None
        self.job.update(status=status, **changes)


###############################################################################
@pytest.fixture(scope="module")
def validation_report(
    api_context: APIRequestContext,
    uploaded_dataset: dict,
    job_waiter,
) -> dict:
    """A real persisted report, reused as the result of the simulated jobs."""
    response = api_context.post(
        "/api/datasets/analyze",
        data={"dataset_name": uploaded_dataset["dataset_name"]},
    )
    assert response.ok, f"Analysis failed to start: {response.text()}"
    status = job_waiter(response.json()["job_id"], poll_interval=0.5)
    assert status["status"] == "completed", status.get("error")
    return status["result"]


###############################################################################
def _go_to(page: Page, name: str) -> None:
    if name == "Settings":
        page.get_by_role("link", name="Open settings").click()
        expect(page).to_have_url(re.compile(r"/settings$"))
        return
    page.get_by_role("navigation", name="Primary").get_by_role(
        "button", name=name
    ).click()
    slug = {"Datasets": "dataset", "Tokenizers": "tokenizers"}.get(
        name, "cross-benchmark"
    )
    expect(page).to_have_url(re.compile(rf"/{slug}$"))


###############################################################################
def _start_validation(page: Page, dataset_name: str) -> None:
    page.get_by_role(
        "button", name=f"Run validation pipeline for {dataset_name}"
    ).click()
    page.get_by_role("button", name="Next", exact=True).click()
    page.get_by_role("button", name="Next", exact=True).click()
    page.get_by_role("button", name="Run Validation", exact=True).click()


###############################################################################
def _dataset_row(page: Page, dataset_name: str) -> Locator:
    return page.locator(".dataset-preview-row").filter(
        has=page.get_by_role(
            "button", name=f"Run validation pipeline for {dataset_name}"
        )
    )


###############################################################################
def _remove_button(page: Page, dataset_name: str) -> Locator:
    """Disabled exactly while the page knows a job is using the dataset."""
    return _dataset_row(page, dataset_name).get_by_role("button", name="Remove dataset")


###############################################################################
def _expect_job_state(page: Page, state: str) -> None:
    page.get_by_role("button", name="Toggle jobs panel").click()
    panel = page.get_by_role("dialog", name="Jobs")
    expect(panel.locator(".jobs-item-state")).to_have_text([state], timeout=20_000)
    page.keyboard.press("Escape")
    expect(panel).to_be_hidden()


###############################################################################
def _open_datasets(page: Page, base_url: str, report: dict) -> JobServer:
    server = JobServer(page, report["dataset_name"])
    page.goto(f"{base_url}/dataset")
    expect(_remove_button(page, report["dataset_name"])).to_be_enabled()
    return server


###############################################################################
def _report_heading(page: Page, report: dict) -> Locator:
    return page.get_by_text(f"Latest persisted session for {report['dataset_name']}")


###############################################################################
def test_pending_and_running_job_follows_the_user(
    page: Page, base_url: str, validation_report: dict
) -> None:
    name = validation_report["dataset_name"]
    server = _open_datasets(page, base_url, validation_report)
    server.hold_start = True

    _start_validation(page, name)
    _go_to(page, "Tokenizers")
    _go_to(page, "Datasets")
    expect(_remove_button(page, name)).to_be_disabled()

    server.accept(server.held_starts.pop())
    _expect_job_state(page, "Running")
    _go_to(page, "Settings")
    _go_to(page, "Datasets")
    expect(_remove_button(page, name)).to_be_disabled()

    page.reload()
    expect(_remove_button(page, name)).to_be_disabled()
    _expect_job_state(page, "Running")

    for destination in ("Tokenizers", "Datasets", "Cross Benchmark", "Datasets"):
        _go_to(page, destination)
    server.status_requests = 0
    page.wait_for_timeout(3_000)
    assert 2 <= server.status_requests <= 4, "expected exactly one poller"
    assert server.cancel_requests == 0

    _go_to(page, "Tokenizers")
    server.settle("completed", progress=100, result=validation_report)
    _expect_job_state(page, "Completed")
    _go_to(page, "Datasets")
    expect(_report_heading(page, validation_report)).to_be_visible()
    expect(_remove_button(page, name)).to_be_enabled()


###############################################################################
def test_failure_while_away_is_shown_on_return(
    page: Page, base_url: str, validation_report: dict
) -> None:
    name = validation_report["dataset_name"]
    server = _open_datasets(page, base_url, validation_report)

    _start_validation(page, name)
    _go_to(page, "Cross Benchmark")
    server.settle("failed", error="Corpus could not be read.")
    _expect_job_state(page, "Failed")

    _go_to(page, "Datasets")
    failure = page.get_by_role("alert").filter(has_text="Corpus could not be read.")
    expect(failure).to_be_visible()
    expect(_remove_button(page, name)).to_be_enabled()
    _go_to(page, "Tokenizers")
    _go_to(page, "Datasets")
    expect(failure).to_be_visible()

    page.reload()
    _expect_job_state(page, "Failed")


###############################################################################
def test_only_the_user_cancels_a_job(
    page: Page, base_url: str, validation_report: dict
) -> None:
    name = validation_report["dataset_name"]
    server = _open_datasets(page, base_url, validation_report)

    _start_validation(page, name)
    _go_to(page, "Tokenizers")
    _go_to(page, "Datasets")
    assert server.cancel_requests == 0

    page.get_by_role("button", name="Toggle jobs panel").click()
    page.get_by_role("dialog", name="Jobs").get_by_role("button", name="Cancel").click()
    page.keyboard.press("Escape")
    _expect_job_state(page, "Cancelling…")

    page.reload()
    _expect_job_state(page, "Cancelling…")
    _go_to(page, "Tokenizers")
    server.settle("cancelled")
    _expect_job_state(page, "Cancelled")

    _go_to(page, "Datasets")
    expect(_remove_button(page, name)).to_be_enabled()
    expect(page.get_by_role("alert")).to_have_count(0)
    assert server.cancel_requests == 1


###############################################################################
def test_connection_loss_does_not_fail_the_job(
    page: Page, base_url: str, validation_report: dict
) -> None:
    name = validation_report["dataset_name"]
    server = _open_datasets(page, base_url, validation_report)

    _start_validation(page, name)
    _expect_job_state(page, "Running")
    server.offline = True
    _expect_job_state(page, "Reconnecting…")
    page.wait_for_timeout(6_000)
    _go_to(page, "Tokenizers")
    _go_to(page, "Datasets")
    expect(_remove_button(page, name)).to_be_disabled()
    _expect_job_state(page, "Reconnecting…")

    server.settle("completed", progress=100, result=validation_report)
    server.offline = False
    _expect_job_state(page, "Completed")
    expect(_report_heading(page, validation_report)).to_be_visible()


###############################################################################
def test_export_finishes_after_leaving_the_page(
    page: Page, base_url: str, validation_report: dict
) -> None:
    name = validation_report["dataset_name"]
    held: list[Route] = []
    page.route("**/api/exports/dashboard/pdf", lambda route: held.append(route))
    page.goto(f"{base_url}/dataset")
    _dataset_row(page, name).locator(".dataset-preview-select").click()
    expect(_report_heading(page, validation_report)).to_be_visible()
    export = page.get_by_role("button", name="Export dashboard report as PDF")

    export.click()
    _go_to(page, "Tokenizers")
    _go_to(page, "Datasets")
    expect(export).to_be_disabled()
    _go_to(page, "Tokenizers")

    assert len(held) == 1
    with page.expect_download() as download:
        held.pop().fulfill(
            body=b"%PDF-1.4 test",
            content_type="application/pdf",
            headers={"content-disposition": 'attachment; filename="held.pdf"'},
        )
    assert download.value.suggested_filename == "held.pdf"
    _go_to(page, "Datasets")
    expect(export).to_be_enabled()


###############################################################################
def test_directory_save_survives_leaving_settings(page: Page, base_url: str) -> None:
    held: list[Route] = []

    def hold_writes(route: Route) -> None:
        if route.request.method == "PUT":
            held.append(route)
        else:
            route.continue_()

    page.route("**/api/settings/paths", hold_writes)
    page.goto(f"{base_url}/settings")
    page.get_by_role("tab", name="Storage").click()
    data_directory = page.get_by_label("Data directory")
    expect(data_directory).not_to_have_value("")
    current = data_directory.input_value()
    data_directory.fill(f"{current}-moved")
    page.get_by_role("button", name="Save directories").click()

    _go_to(page, "Datasets")
    _go_to(page, "Settings")
    page.get_by_role("tab", name="Storage").click()
    expect(page.get_by_role("button", name="Saving…")).to_be_disabled()

    assert len(held) == 1
    held.pop().fulfill(status=400, json={"detail": "Directory is not writable."})
    expect(
        page.get_by_role("alert").filter(has_text="Directory is not writable.")
    ).to_be_visible()
    expect(page.get_by_role("button", name="Save directories")).to_be_visible()
