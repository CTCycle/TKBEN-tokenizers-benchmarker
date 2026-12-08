// Copyright © 2023 Thomas Virdis
// Licensed under the MIT License.

import { Component, HostListener, inject, signal } from '@angular/core';
import { DecimalPipe } from '@angular/common';
import { JobTrackerService } from '../core/services/job-tracker.service';
import { JobsStore, type TrackedJob } from '../core/state/jobs.store';

@Component({
  selector: 'app-jobs-panel',
  imports: [DecimalPipe],
  templateUrl: './jobs-panel.component.html',
})
export class JobsPanelComponent {
  protected readonly jobsStore = inject(JobsStore);
  private readonly tracker = inject(JobTrackerService);
  protected readonly open = signal(false);

  constructor() {
    this.tracker.restore();
  }

  protected toggle(): void {
    this.open.update((value) => !value);
    // Picks up jobs started elsewhere, such as in another tab.
    if (this.open()) this.tracker.restore();
  }

  @HostListener('document:keydown.escape')
  protected close(): void {
    this.open.set(false);
  }

  protected cancel(job: TrackedJob): void {
    if (job.cancelRequested) return;
    this.tracker.cancel(job.id);
  }

  protected stateLabel(job: TrackedJob): string {
    if (job.state === 'running') {
      if (job.reconnecting) return 'Reconnecting…';
      return job.cancelRequested ? 'Cancelling…' : 'Running';
    }
    return job.state === 'completed' ? 'Completed' : job.state === 'cancelled' ? 'Cancelled' : 'Failed';
  }
}
