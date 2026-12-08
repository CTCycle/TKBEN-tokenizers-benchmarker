// Copyright © 2023 Thomas Virdis
// Licensed under the MIT License.

import { DestroyRef, Injectable, computed, inject, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { Observable, Subject, catchError, debounce, distinctUntilChanged, map, of, switchMap, timer } from 'rxjs';
import { DatasetsApiService, type DatasetCatalogFilters } from '../api/datasets-api.service';
import { errorMessage, isNotFoundError } from '../api/error-utils';
import type { DatasetAnalysisRequest, DatasetAnalysisResponse, DatasetDownloadRequest, DatasetDownloadResponse, DatasetMetricCatalogCategory, DatasetPreviewItem, JobStartResponse } from '../api/api.models';
import { JobTrackerService, type JobOutcome, type JobType } from '../services/job-tracker.service';
import { ViewChoice } from './view-choice';

interface DatasetRefreshRequest {
  readonly filters: DatasetCatalogFilters;
  readonly force: boolean;
}

const JOB_FAILURES: Readonly<Record<string, string>> = {
  dataset_download: 'Failed to download dataset.',
  dataset_upload: 'Failed to upload dataset.',
  dataset_validation: 'Failed to analyze dataset.',
};

@Injectable({ providedIn: 'root' })
export class DatasetStore {
  private readonly api = inject(DatasetsApiService);
  private readonly jobs = inject(JobTrackerService);
  private readonly destroyRef = inject(DestroyRef);
  private readonly refreshRequests = new Subject<DatasetRefreshRequest>();
  private readonly view = new ViewChoice();
  private lastFilters: DatasetCatalogFilters = {};
  private reportLoadSequence = 0;
  private activated = false;

  readonly datasets = signal<readonly DatasetPreviewItem[]>([]);
  readonly selectedDataset = signal<string | null>(null);
  readonly loading = signal(false);
  readonly catalogError = signal<string | null>(null);
  readonly error = signal<string | null>(null);
  readonly metricCategories = signal<readonly DatasetMetricCatalogCategory[]>([]);
  readonly loadingMetricCatalog = signal(false);
  readonly report = signal<DatasetAnalysisResponse | null>(null);
  readonly removing = signal<string | null>(null);
  readonly loadingReport = signal<string | null>(null);
  readonly downloading = computed(() => this.jobs.isActive('dataset_download'));
  readonly uploading = computed(() => this.jobs.isActive('dataset_upload'));
  readonly analyzingDatasets = computed(() => this.jobs.activeSubjects('dataset_validation'));
  readonly busy = computed(() => this.downloading() || this.uploading() || this.removing() !== null || this.loadingReport() !== null);

  constructor() {
    this.refreshRequests.pipe(
      debounce((request) => request.force ? of(0) : timer(250)),
      map(({ filters, force }) => ({
        filters: { ...filters, search: filters.search?.trim() || undefined },
        force,
      })),
      distinctUntilChanged((a, b) => !a.force && !b.force && JSON.stringify(a.filters) === JSON.stringify(b.filters)),
      switchMap(({ filters }) => {
        this.loading.set(true);
        this.catalogError.set(null);
        return this.api.list(filters).pipe(
          map((response) => response.datasets ?? []),
          catchError((error: unknown) => {
            this.catalogError.set(errorMessage(error, 'Failed to fetch datasets.'));
            return of(null);
          }),
        );
      }),
      takeUntilDestroyed(this.destroyRef),
    ).subscribe((datasets) => {
      this.loading.set(false);
      // A failed reload says nothing about the catalog, so keep what is shown.
      if (!datasets) return;
      this.datasets.set(datasets);
      if (this.selectedDataset() && !datasets.some((dataset) => dataset.dataset_name === this.selectedDataset())) {
        this.selectedDataset.set(null);
      }
    });
    this.jobs.settled$.pipe(takeUntilDestroyed(this.destroyRef)).subscribe((outcome) => this.onSettled(outcome));

    this.loadMetricCatalog();
    this.refresh();
  }

  /** Called on page entry; the first entry is already covered by construction. */
  activate(): void {
    if (!this.activated) {
      this.activated = true;
      return;
    }
    this.reload();
    if (!this.metricCategories().length) this.loadMetricCatalog();
  }

  get filters(): DatasetCatalogFilters {
    return this.lastFilters;
  }

  loadMetricCatalog(): void {
    this.loadingMetricCatalog.set(true);
    this.api.metricsCatalog().pipe(
      catchError((error: unknown) => {
        this.catalogError.set(errorMessage(error, 'Failed to fetch dataset metrics catalog.'));
        return of({ categories: [] as DatasetMetricCatalogCategory[] });
      }),
      takeUntilDestroyed(this.destroyRef),
    ).subscribe((response) => {
      this.metricCategories.set(response.categories ?? []);
      this.loadingMetricCatalog.set(false);
    });
  }

  refresh(filters: DatasetCatalogFilters = this.lastFilters): void {
    this.lastFilters = { ...filters };
    this.refreshRequests.next({ filters: this.lastFilters, force: false });
  }

  private reload(): void {
    this.refreshRequests.next({ filters: this.lastFilters, force: true });
  }

  select(datasetName: string): void {
    this.view.changed();
    this.selectedDataset.set(datasetName);
  }

  loadLatest(datasetName: string, options: { suppressNotFoundError?: boolean } = {}): void {
    const sequence = ++this.reportLoadSequence;
    this.select(datasetName);
    if (this.report()?.dataset_name !== datasetName) this.setReport(null);
    this.loadingReport.set(datasetName);
    this.error.set(null);
    this.api.latestReport(datasetName).pipe(takeUntilDestroyed(this.destroyRef)).subscribe({
      next: (report) => {
        if (sequence !== this.reportLoadSequence) return;
        if (report) this.setReport(report);
        else {
          this.setReport(null);
          if (!options.suppressNotFoundError) this.error.set('No validation report found.');
        }
        this.loadingReport.set(null);
      },
      error: (error: unknown) => {
        if (sequence !== this.reportLoadSequence) return;
        const message = errorMessage(error, 'Failed to load latest dataset report.');
        const isNoReportFound = isNotFoundError(error) || message.toLowerCase().includes('no validation report found');
        if (options.suppressNotFoundError && isNoReportFound) this.setReport(null);
        else this.error.set(message);
        this.loadingReport.set(null);
      },
    });
  }

  analyze(request: DatasetAnalysisRequest): void {
    this.cancelReportLoad();
    this.startJob('dataset_validation', request.dataset_name, this.api.analyze(request));
  }

  download(request: DatasetDownloadRequest): void {
    this.startJob('dataset_download', request.corpus, this.api.download(request));
  }

  upload(file: File): void {
    this.startJob('dataset_upload', file.name, this.api.upload(file));
  }

  remove(datasetName: string): void {
    if (this.busy() || this.analyzingDatasets().includes(datasetName)) return;
    this.cancelReportLoad();
    this.removing.set(datasetName);
    this.error.set(null);
    this.api.delete(datasetName).pipe(takeUntilDestroyed(this.destroyRef)).subscribe({
      next: () => { this.removeFromState(datasetName); this.reload(); this.removing.set(null); },
      error: (error: unknown) => {
        if (isNotFoundError(error)) {
          this.removeFromState(datasetName);
          this.reload();
        } else this.error.set(errorMessage(error, 'Failed to delete dataset.'));
        this.removing.set(null);
      },
    });
  }

  private startJob(type: JobType, subject: string, request$: Observable<JobStartResponse>): void {
    const mark = this.view.mark();
    this.error.set(null);
    this.jobs.start(type, subject, request$).pipe(takeUntilDestroyed(this.destroyRef)).subscribe({
      next: (job) => this.view.remember(job.job_id, mark),
      error: (error: unknown) => this.error.set(errorMessage(error, JOB_FAILURES[type])),
    });
  }

  private onSettled(outcome: JobOutcome): void {
    const failure = JOB_FAILURES[outcome.type];
    if (!failure) return;
    const stillChosen = this.view.take(outcome.jobId);
    // Failed and cancelled imports may still have changed the catalog.
    if (outcome.type !== 'dataset_validation') this.reload();
    if (outcome.state === 'failed') this.error.set(outcome.error || failure);
    if (outcome.state !== 'completed') return;

    if (outcome.type === 'dataset_validation') {
      const report = outcome.result as DatasetAnalysisResponse;
      const shown = this.report()?.dataset_name ?? this.selectedDataset() ?? report.dataset_name;
      if (!(stillChosen ?? shown === report.dataset_name)) return;
      this.cancelReportLoad();
      this.setReport(report);
    } else if (stillChosen ?? this.selectedDataset() === null) {
      this.selectedDataset.set((outcome.result as DatasetDownloadResponse).dataset_name);
    }
  }

  private cancelReportLoad(): void {
    this.reportLoadSequence += 1;
    this.loadingReport.set(null);
  }

  private removeFromState(datasetName: string): void {
    this.datasets.update((datasets) => datasets.filter((dataset) => dataset.dataset_name !== datasetName));
    if (this.selectedDataset() === datasetName) this.selectedDataset.set(null);
    if (this.report()?.dataset_name === datasetName) {
      this.cancelReportLoad();
      this.setReport(null);
    }
  }

  private setReport(report: DatasetAnalysisResponse | null): void {
    this.report.set(report);
  }
}
