// Copyright © 2023 Thomas Virdis
// Licensed under the MIT License.

import { TestBed } from '@angular/core/testing';
import { NEVER, Observable, Subject, defer, of, throwError } from 'rxjs';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { JobStartResponse, JobStatusResponse, JobSummaryResponse } from '../api/api.models';
import { JobsApiService } from '../api/jobs-api.service';
import { JobsStore } from '../state/jobs.store';
import { JobTrackerService, type JobOutcome } from './job-tracker.service';

const started: JobStartResponse = { job_id: 'a', job_type: 'benchmark_run', status: 'running', message: '', poll_interval: 1 };
const running: JobStatusResponse = { job_id: 'a', job_type: 'benchmark_run', status: 'running', progress: 20 };
const completed: JobStatusResponse = { ...running, status: 'completed', progress: 100, result: { report_id: 1 } };
const summary: JobSummaryResponse = { job_id: 'a', job_type: 'benchmark_run', status: 'running', progress: 20, created_at: 1, subject: 'run one' };
const offline = () => throwError(() => ({ status: 0 }));

describe('JobTrackerService', () => {
  beforeEach(() => vi.useFakeTimers());

  afterEach(() => {
    TestBed.resetTestingModule();
    vi.useRealTimers();
  });

  /** Like HttpClient, each subscription of a returned observable is a new request. */
  function setup() {
    const server = {
      list: (): Observable<JobSummaryResponse[]> => of([]),
      status: (jobId: string): Observable<JobStatusResponse> => of({ ...running, job_id: jobId }),
    };
    const requests = { list: vi.fn(), status: vi.fn() };
    const api = {
      list: () => defer(() => { requests.list(); return server.list(); }),
      status: (jobId: string) => defer(() => { requests.status(); return server.status(jobId); }),
      cancel: vi.fn((): Observable<JobStatusResponse> => of(running)),
    };
    TestBed.configureTestingModule({ providers: [{ provide: JobsApiService, useValue: api }] });
    const tracker = TestBed.inject(JobTrackerService);
    const outcomes: JobOutcome[] = [];
    tracker.settled$.subscribe((outcome) => outcomes.push(outcome));
    return { api, server, requests, tracker, outcomes, store: TestBed.inject(JobsStore) };
  }

  const start = (tracker: JobTrackerService) => tracker.start('benchmark_run', 'run one', of(started)).subscribe();

  it('is busy from the click until the job settles, even before the server answers', () => {
    const { server, tracker, outcomes } = setup();
    const response = new Subject<JobStartResponse>();

    tracker.start('benchmark_run', 'run one', response).subscribe();
    expect(tracker.activeSubjects('benchmark_run')).toEqual(['run one']);

    response.next(started);
    response.complete();
    expect(tracker.activeSubjects('benchmark_run')).toEqual(['run one']);

    server.status = () => of(completed);
    vi.advanceTimersByTime(1000);

    expect(tracker.isActive('benchmark_run')).toBe(false);
    expect(outcomes).toEqual([{ jobId: 'a', type: 'benchmark_run', subject: 'run one', state: 'completed', result: { report_id: 1 }, error: null }]);
  });

  it('releases a rejected start and checks whether the server took the job anyway', () => {
    const { requests, tracker } = setup();
    let failure: unknown;

    tracker.start('benchmark_run', 'run one', offline()).subscribe({ error: (error: unknown) => { failure = error; } });

    expect(failure).toEqual({ status: 0 });
    expect(tracker.isActive('benchmark_run')).toBe(false);
    expect(requests.list).toHaveBeenCalledTimes(1);
  });

  it('keeps tracking through a long connection loss and never fails the job for it', () => {
    const { server, requests, tracker, outcomes, store } = setup();
    server.status = offline;
    start(tracker);
    vi.advanceTimersByTime(120_000);

    expect(requests.status.mock.calls.length).toBeGreaterThan(10);
    expect(store.jobs()[0]).toMatchObject({ state: 'running', reconnecting: true });
    expect(outcomes).toEqual([]);

    server.status = () => of(completed);
    vi.advanceTimersByTime(10_000);

    expect(store.jobs()[0]).toMatchObject({ state: 'completed', reconnecting: false });
    expect(outcomes.map((outcome) => outcome.state)).toEqual(['completed']);
  });

  it('retries a status request that never answers', () => {
    const { server, requests, tracker, store } = setup();
    server.status = () => requests.status.mock.calls.length === 1 ? NEVER : of(completed);
    start(tracker);
    vi.advanceTimersByTime(17_000);

    expect(store.jobs()[0]?.state).toBe('completed');
  });

  it('fails a job only when the server no longer knows it', () => {
    const { server, requests, tracker, outcomes, store } = setup();
    server.status = () => throwError(() => ({ status: 404 }));
    start(tracker);
    vi.advanceTimersByTime(5_000);

    expect(requests.status).toHaveBeenCalledTimes(1);
    expect(store.jobs()[0]).toMatchObject({ state: 'failed', error: 'This job is no longer available on the server.' });
    expect(outcomes.map((outcome) => outcome.state)).toEqual(['failed']);
  });

  it('resumes server jobs after a reload with a single poller per job', () => {
    const { server, requests, tracker } = setup();
    server.list = () => requests.list.mock.calls.length === 1 ? offline() : of([summary]);

    tracker.restore();
    vi.advanceTimersByTime(1_000);
    expect(tracker.activeSubjects('benchmark_run')).toEqual(['run one']);

    tracker.restore();
    start(tracker);
    vi.advanceTimersByTime(0);
    requests.status.mockClear();
    vi.advanceTimersByTime(3_000);

    expect(requests.status).toHaveBeenCalledTimes(3);
  });

  it('cancels only on request and reports the server verdict', () => {
    const { api, server, tracker, outcomes, store } = setup();
    start(tracker);

    api.cancel.mockReturnValueOnce(offline());
    tracker.cancel('a');
    expect(store.jobs()[0]?.cancelRequested).toBe(false);

    tracker.cancel('a');
    expect(store.jobs()[0]?.cancelRequested).toBe(true);

    server.status = () => of({ ...running, status: 'cancelled' });
    vi.advanceTimersByTime(1_000);
    expect(outcomes.map((outcome) => outcome.state)).toEqual(['cancelled']);
  });

  it('tracks simultaneous jobs independently', () => {
    const { server, tracker, outcomes, store } = setup();
    server.status = (jobId) => of(jobId === 'a' ? completed : { ...running, job_id: 'b', progress: 60 });
    start(tracker);
    tracker.start('benchmark_run', 'run two', of({ ...started, job_id: 'b' })).subscribe();
    vi.advanceTimersByTime(1_000);

    expect(tracker.activeSubjects('benchmark_run')).toEqual(['run two']);
    expect(store.jobs().find((job) => job.id === 'b')?.progress).toBe(60);
    expect(outcomes.map((outcome) => outcome.jobId)).toEqual(['a']);
  });
});
