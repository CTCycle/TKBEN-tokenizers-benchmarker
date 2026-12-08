// Copyright © 2023 Thomas Virdis
// Licensed under the MIT License.

import { Injectable, computed, signal } from '@angular/core';
import type { JobStartResponse, JobStatusResponse, JobSummaryResponse } from '../api/api.models';

export type TrackedJobState = 'running' | 'completed' | 'failed' | 'cancelled';

export interface TrackedJob {
  readonly id: string;
  readonly type: string;
  readonly label: string;
  readonly subject: string | null;
  readonly state: TrackedJobState;
  readonly progress: number;
  readonly error: string | null;
  readonly warning: string | null;
  readonly cancelRequested: boolean;
  readonly reconnecting: boolean;
  readonly startedAt: number;
}

export const DISMISSED_JOBS_STORAGE_KEY = 'tkben.dismissedJobs';
const MAX_DISMISSED_IDS = 1000;
const MAX_RESTORED_FINISHED_JOBS = 50;

const JOB_LABELS:Readonly<Record<string, string>> = {
  dataset_download: 'Dataset download',
  dataset_upload: 'Dataset upload',
  dataset_validation: 'Dataset benchmark',
  tokenizer_download: 'Tokenizer download',
  tokenizer_report: 'Tokenizer report',
  benchmark_run: 'Cross benchmark',
};

function jobState(status: string): TrackedJobState {
  return status === 'completed' || status === 'failed' || status === 'cancelled' ? status : 'running';
}

/** A job can complete while some of its items failed. */
function resultWarning(result: unknown): string | null {
  const failed = (result as { failed?: unknown } | null | undefined)?.failed;
  return Array.isArray(failed) && failed.length ? `Failed: ${failed.join(', ')}` : null;
}

function readDismissed(): string[] {
  try {
    const stored: unknown = JSON.parse(localStorage.getItem(DISMISSED_JOBS_STORAGE_KEY) ?? '[]');
    return Array.isArray(stored) ? stored.filter((id): id is string => typeof id === 'string') : [];
  } catch {
    return [];
  }
}

@Injectable({ providedIn: 'root' })
export class JobsStore {
  readonly jobs = signal<readonly TrackedJob[]>([]);
  readonly activeCount = computed(() => this.jobs().filter((job) => job.state === 'running').length);
  readonly hasFinished = computed(() => this.jobs().some((job) => job.state !== 'running'));

  track(job: JobStartResponse): void {
    // A restore may have listed the job before its start response arrived.
    if (this.jobs().some((item) => item.id === job.job_id)) return;
    const entry: TrackedJob = {
      id: job.job_id,
      type: job.job_type,
      label: JOB_LABELS[job.job_type] ?? job.job_type,
      subject: job.subject ?? null,
      state: 'running',
      progress: 0,
      error: null,
      warning: null,
      cancelRequested: false,
      reconnecting: false,
      startedAt: Date.now(),
    };
    this.jobs.update((jobs) => [entry, ...jobs]);
  }

  update(status: JobStatusResponse): void {
    this.patch(status.job_id, (job) => ({
      state: jobState(status.status),
      progress: status.status === 'completed' ? 100 : status.progress,
      error: status.error ?? null,
      warning: resultWarning(status.result),
      subject: status.subject ?? job.subject,
      cancelRequested: job.cancelRequested || status.cancel_requested === true,
      reconnecting: false,
    }));
  }

  restore(summaries: readonly JobSummaryResponse[]): void {
    const dismissed = new Set(readDismissed());
    this.jobs.update((current) => {
      const known = new Set(current.map((job) => job.id));
      const restored = summaries
        .filter((summary) => !known.has(summary.job_id) && !dismissed.has(summary.job_id))
        .map((summary): TrackedJob => ({
          id: summary.job_id,
          type: summary.job_type,
          label: JOB_LABELS[summary.job_type] ?? summary.job_type,
          subject: summary.subject ?? null,
          state: jobState(summary.status),
          progress: summary.status === 'completed' ? 100 : summary.progress,
          error: summary.error ?? null,
          warning: null,
          cancelRequested: summary.cancel_requested === true,
          reconnecting: false,
          startedAt: summary.created_at * 1000,
        }))
        .sort((a, b) => b.startedAt - a.startedAt);
      // The cap trims history only; an unfinished job is never dropped.
      const running = restored.filter((job) => job.state === 'running');
      const finished = restored.filter((job) => job.state !== 'running').slice(0, MAX_RESTORED_FINISHED_JOBS);
      return [...current, ...running, ...finished].sort((a, b) => b.startedAt - a.startedAt);
    });
  }

  isRunning(jobId: string): boolean {
    return this.jobs().some((job) => job.id === jobId && job.state === 'running');
  }

  fail(jobId: string, message: string): void {
    this.patch(jobId, () => ({ state: 'failed', error: message, reconnecting: false }));
  }

  markCancelRequested(jobId: string, requested: boolean): void {
    this.patch(jobId, () => ({ cancelRequested: requested }));
  }

  markReconnecting(jobId: string): void {
    this.patch(jobId, () => ({ reconnecting: true }));
  }

  clearFinished(): void {
    const cleared = this.jobs().filter((job) => job.state !== 'running').map((job) => job.id);
    const dismissed = [...readDismissed(), ...cleared].slice(-MAX_DISMISSED_IDS);
    localStorage.setItem(DISMISSED_JOBS_STORAGE_KEY, JSON.stringify(dismissed));
    this.jobs.update((jobs) => jobs.filter((job) => job.state === 'running'));
  }

  /** Finished jobs are final, so only running entries change. */
  private patch(jobId: string, changes: (job: TrackedJob) => Partial<TrackedJob>): void {
    this.jobs.update((jobs) => jobs.map((job) => (job.id === jobId && job.state === 'running' ? { ...job, ...changes(job) } : job)));
  }
}
