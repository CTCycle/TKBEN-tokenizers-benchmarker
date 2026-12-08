// Copyright © 2023 Thomas Virdis
// Licensed under the MIT License.

import { DestroyRef, Injectable, inject, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { Observable, Subject, catchError, defer, exhaustMap, filter, finalize, map, retry, takeWhile, tap, throwError, timeout, timer } from 'rxjs';
import type { JobStartResponse, JobStatusResponse } from '../api/api.models';
import { isNotFoundError } from '../api/error-utils';
import { JobsApiService } from '../api/jobs-api.service';
import { JobsStore, type TrackedJobState } from '../state/jobs.store';

export type JobType =
  | 'dataset_download'
  | 'dataset_upload'
  | 'dataset_validation'
  | 'tokenizer_download'
  | 'tokenizer_report'
  | 'benchmark_run';

export interface JobOutcome {
  readonly jobId: string;
  readonly type: string;
  readonly subject: string;
  readonly state: Exclude<TrackedJobState, 'running'>;
  readonly result: unknown;
  readonly error: string | null;
}

interface StartingJob {
  readonly type: JobType;
  readonly subject: string;
}

const DEFAULT_POLL_INTERVAL_MS = 1_000;
const MIN_POLL_INTERVAL_MS = 250;
/** Bounds one HTTP request, never the job: a request that hangs is retried. */
const REQUEST_TIMEOUT_MS = 15_000;
const MAX_RETRY_DELAY_MS = 10_000;
const MISSING_JOB_ERROR = 'This job is no longer available on the server.';

const retryDelay = (baseMs: number, attempt: number): number =>
  Math.min(MAX_RETRY_DELAY_MS, baseMs * 2 ** (attempt - 1));
const isUnfinished = (status: JobStatusResponse): boolean =>
  status.status !== 'completed' && status.status !== 'failed' && status.status !== 'cancelled';

/**
 * The single owner of job tracking. It is application-scoped, so navigation never
 * stops a poll, and it rebuilds its state from the server after a reload.
 */
@Injectable({ providedIn: 'root' })
export class JobTrackerService {
  private readonly api = inject(JobsApiService);
  private readonly store = inject(JobsStore);
  private readonly destroyRef = inject(DestroyRef);
  private readonly watched = new Set<string>();
  private readonly outcomes = new Subject<JobOutcome>();
  /** Jobs requested but not yet acknowledged with an id. */
  private readonly starting = signal<readonly StartingJob[]>([]);
  private restoring = false;

  /** One event per job that finishes while being tracked, however it was discovered. */
  readonly settled$ = this.outcomes.asObservable();

  /** Subjects of the starting and running jobs of one type. Reactive inside computed(). */
  activeSubjects(type: JobType): readonly string[] {
    const running = this.store.jobs()
      .filter((job) => job.type === type && job.state === 'running')
      .map((job) => job.subject ?? '')
      .reverse();
    return [...running, ...this.starting().filter((job) => job.type === type).map((job) => job.subject)];
  }

  isActive(type: JobType): boolean {
    return this.activeSubjects(type).length > 0;
  }

  /** Sends a start request and tracks the resulting job until it finishes. */
  start(type: JobType, subject: string, request$: Observable<JobStartResponse>): Observable<JobStartResponse> {
    return defer(() => {
      const entry: StartingJob = { type, subject };
      this.starting.update((jobs) => [...jobs, entry]);
      const release = (): void => this.starting.update((jobs) => jobs.filter((job) => job !== entry));
      return request$.pipe(
        tap((job) => {
          this.store.track({ ...job, subject: job.subject ?? subject });
          release();
          if (this.store.isRunning(job.job_id)) this.watch(job.job_id, Math.round(job.poll_interval * 1000));
        }),
        catchError((error: unknown) => {
          // The server may have accepted the job before the response was lost.
          this.restore();
          return throwError(() => error);
        }),
        finalize(release),
      );
    });
  }

  /** Reconciles with the server's job list and resumes polling of unfinished jobs. */
  restore(): void {
    if (this.restoring) return;
    this.restoring = true;
    this.api.list().pipe(
      timeout(REQUEST_TIMEOUT_MS),
      retry({ delay: (_error, attempt) => timer(retryDelay(DEFAULT_POLL_INTERVAL_MS, attempt)) }),
      takeUntilDestroyed(this.destroyRef),
    ).subscribe((summaries) => {
      this.restoring = false;
      this.store.restore(summaries);
      this.store.jobs()
        .filter((job) => job.state === 'running')
        .forEach((job) => this.watch(job.id));
    });
  }

  /** The only way the application cancels a job: an explicit user request. */
  cancel(jobId: string): void {
    this.store.markCancelRequested(jobId, true);
    this.api.cancel(jobId).pipe(takeUntilDestroyed(this.destroyRef)).subscribe({
      // A job that already finished (409) is reported by its poll.
      error: () => this.store.markCancelRequested(jobId, false),
    });
  }

  private watch(jobId: string, intervalMs = DEFAULT_POLL_INTERVAL_MS): void {
    if (this.watched.has(jobId)) return;
    this.watched.add(jobId);
    const interval = Math.max(MIN_POLL_INTERVAL_MS, intervalMs || DEFAULT_POLL_INTERVAL_MS);
    timer(0, interval).pipe(
      exhaustMap(() => this.api.status(jobId).pipe(
        timeout(REQUEST_TIMEOUT_MS),
        retry({
          // A lost connection says nothing about the job, so keep asking. Only
          // the server saying the job does not exist ends the tracking.
          delay: (error, attempt) => {
            if (isNotFoundError(error)) return throwError(() => error);
            this.store.markReconnecting(jobId);
            return timer(retryDelay(interval, attempt));
          },
        }),
      )),
      map((status): JobStatusResponse =>
        status.status === 'completed' && (status.result === undefined || status.result === null)
          ? { ...status, status: 'failed', error: 'Job completed without a result payload.' }
          : status),
      tap((status) => this.store.update(status)),
      takeWhile(isUnfinished, true),
      filter((status) => !isUnfinished(status)),
      takeUntilDestroyed(this.destroyRef),
    ).subscribe({
      next: (status) => this.settle(jobId, status.status as JobOutcome['state'], status.result, status.error ?? null),
      error: () => {
        this.store.fail(jobId, MISSING_JOB_ERROR);
        this.settle(jobId, 'failed', null, MISSING_JOB_ERROR);
      },
    });
  }

  private settle(jobId: string, state: JobOutcome['state'], result: unknown, error: string | null): void {
    this.watched.delete(jobId);
    const job = this.store.jobs().find((item) => item.id === jobId);
    if (!job) return;
    this.outcomes.next({ jobId, type: job.type, subject: job.subject ?? '', state, result: result ?? null, error });
  }
}
