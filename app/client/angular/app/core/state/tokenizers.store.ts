// Copyright © 2023 Thomas Virdis
// Licensed under the MIT License.

import { DestroyRef, Injectable, computed, inject, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { Observable, Subject, catchError, debounce, distinctUntilChanged, map, of, switchMap, timer } from 'rxjs';
import { TokenizersApiService, type TokenizerCatalogFilters } from '../api/tokenizers-api.service';
import { errorMessage, isNotFoundError } from '../api/error-utils';
import type {
  JobStartResponse,
  TokenizerDiscoveryItem,
  TokenizerDiscoveryQuery,
  TokenizerDownloadRequest,
  TokenizerDownloadResponse,
  TokenizerListItem,
  TokenizerPreviewRequest,
  TokenizerPreviewResult,
  TokenizerReportResponse,
  TokenizerVocabularyPageResponse,
} from '../api/api.models';
import { JobTrackerService, type JobOutcome, type JobType } from '../services/job-tracker.service';
import { ViewChoice } from './view-choice';

interface TokenizerRefreshRequest {
  readonly filters: TokenizerCatalogFilters;
  readonly force: boolean;
}

const JOB_FAILURES: Readonly<Record<string, string>> = {
  tokenizer_download: 'Failed to download tokenizers.',
  tokenizer_report: 'Failed to generate tokenizer report.',
};

@Injectable({ providedIn: 'root' })
export class TokenizersStore {
  private readonly api = inject(TokenizersApiService);
  private readonly jobs = inject(JobTrackerService);
  private readonly destroyRef = inject(DestroyRef);
  private readonly refreshRequests = new Subject<TokenizerRefreshRequest>();
  private readonly view = new ViewChoice();
  private lastFilters: TokenizerCatalogFilters = {};
  private activated = false;
  /** Tokenizers whose saved report is being looked up before any generation. */
  private readonly openingReports = signal<readonly string[]>([]);

  readonly tokenizers = signal<readonly TokenizerListItem[]>([]);
  readonly selectedTokenizer = signal<string | null>(null);
  readonly loading = signal(false);
  readonly catalogError = signal<string | null>(null);
  readonly error = signal<string | null>(null);
  readonly report = signal<TokenizerReportResponse | null>(null);
  readonly vocabulary = signal<TokenizerVocabularyPageResponse | null>(null);
  readonly uploading = signal(false);
  readonly removing = signal<string | null>(null);
  readonly loadingReport = signal<string | null>(null);
  readonly downloading = computed(() => this.jobs.isActive('tokenizer_download'));
  readonly reportingTokenizers = computed(() => [...this.openingReports(), ...this.jobs.activeSubjects('tokenizer_report')]);
  readonly busy = computed(() => this.downloading() || this.uploading() || this.removing() !== null || this.loadingReport() !== null);
  readonly discoveryResults = signal<readonly TokenizerDiscoveryItem[]>([]);
  readonly discoveryLoading = signal(false);
  readonly discoveryError = signal<string | null>(null);
  readonly selectedDiscoveryIds = signal<readonly string[]>([]);
  readonly downloadWarning = signal<string | null>(null);
  readonly previewResults = signal<readonly TokenizerPreviewResult[]>([]);
  readonly previewLoading = signal(false);
  readonly previewError = signal<string | null>(null);
  // Playground inputs live with their results so both survive navigation.
  readonly playgroundOpen = signal(false);
  readonly playgroundText = signal('');
  readonly playgroundAddSpecialTokens = signal(true);
  readonly playgroundSelection = signal<readonly string[]>([]);
  private discoverySequence = 0;
  private previewSequence = 0;
  private reportLoadSequence = 0;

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
          map((response) => response.tokenizers ?? []),
          catchError((error: unknown) => {
            this.catalogError.set(errorMessage(error, 'Failed to fetch tokenizers.'));
            return of(null);
          }),
        );
      }),
      takeUntilDestroyed(this.destroyRef),
    ).subscribe((tokenizers) => {
      this.loading.set(false);
      // A failed reload says nothing about the catalog, so keep what is shown.
      if (!tokenizers) return;
      this.tokenizers.set(tokenizers);
      if (this.selectedTokenizer() && !tokenizers.some((tokenizer) => tokenizer.tokenizer_name === this.selectedTokenizer())) {
        this.selectedTokenizer.set(null);
      }
    });
    this.jobs.settled$.pipe(takeUntilDestroyed(this.destroyRef)).subscribe((outcome) => this.onSettled(outcome));

    this.refresh();
  }

  /** Called on page entry; the first entry is already covered by construction. */
  activate(): void {
    if (!this.activated) {
      this.activated = true;
      return;
    }
    this.reload();
  }

  get filters(): TokenizerCatalogFilters {
    return this.lastFilters;
  }

  refresh(filters: TokenizerCatalogFilters = this.lastFilters): void {
    this.lastFilters = { ...filters };
    this.refreshRequests.next({ filters: this.lastFilters, force: false });
  }

  private reload(): void {
    this.refreshRequests.next({ filters: this.lastFilters, force: true });
  }

  select(tokenizerName: string): void {
    this.view.changed();
    this.cancelReportLoad();
    this.selectedTokenizer.set(tokenizerName);
  }

  discover(query: TokenizerDiscoveryQuery): void {
    const sequence = ++this.discoverySequence;
    this.discoveryLoading.set(true);
    this.discoveryError.set(null);
    this.api.discover(query).pipe(takeUntilDestroyed(this.destroyRef)).subscribe({
      next: (response) => {
        if (sequence !== this.discoverySequence) return;
        const results = response.items ?? [];
        const availableIds = new Set(results.map((item) => item.identifier));
        this.discoveryResults.set(results);
        this.selectedDiscoveryIds.update((selected) => selected.filter((id) => availableIds.has(id)));
        this.discoveryLoading.set(false);
      },
      error: (error: unknown) => {
        if (sequence !== this.discoverySequence) return;
        this.discoveryError.set(errorMessage(error, 'Failed to discover Hugging Face tokenizers.'));
        this.discoveryLoading.set(false);
      },
    });
  }

  preview(request: TokenizerPreviewRequest): void {
    const sequence = ++this.previewSequence;
    this.previewLoading.set(true);
    this.previewError.set(null);
    this.api.preview(request).pipe(takeUntilDestroyed(this.destroyRef)).subscribe({
      next: (response) => { if (sequence !== this.previewSequence) return; this.previewResults.set(response.results ?? []); this.previewLoading.set(false); },
      error: (error: unknown) => { if (sequence !== this.previewSequence) return; this.previewError.set(errorMessage(error, 'Failed to tokenize preview text.')); this.previewLoading.set(false); },
    });
  }

  toggleDiscoverySelection(identifier: string, enabled: boolean): void {
    this.selectedDiscoveryIds.update((selected) => {
      const next = new Set(selected);
      if (enabled) next.add(identifier); else next.delete(identifier);
      return [...next];
    });
  }

  generateReport(tokenizerName: string): void {
    if (this.reportingTokenizers().includes(tokenizerName)) return;
    this.cancelReportLoad();
    this.selectedTokenizer.set(tokenizerName);
    this.startReport(tokenizerName, this.view.mark());
  }

  openReport(tokenizerName: string): void {
    if (this.reportingTokenizers().includes(tokenizerName)) return;
    this.cancelReportLoad();
    const sequence = this.reportLoadSequence;
    const mark = this.view.mark();
    this.selectedTokenizer.set(tokenizerName);
    this.error.set(null);
    this.openingReports.update((names) => [...names, tokenizerName]);
    const release = (): void => this.openingReports.update((names) => names.filter((name) => name !== tokenizerName));
    this.api.latestReport(tokenizerName).pipe(takeUntilDestroyed(this.destroyRef)).subscribe({
      next: (report) => {
        if (!report) this.startReport(tokenizerName, mark);
        release();
        if (!report || sequence !== this.reportLoadSequence) return;
        this.view.changed();
        this.setReport(report);
      },
      error: (error: unknown) => { release(); this.error.set(errorMessage(error, 'Failed to open tokenizer report.')); },
    });
  }

  loadLatest(tokenizerName: string): void {
    this.select(tokenizerName);
    const sequence = this.reportLoadSequence;
    this.loadingReport.set(tokenizerName);
    this.api.latestReport(tokenizerName).pipe(takeUntilDestroyed(this.destroyRef)).subscribe({
      next: (report) => { if (sequence !== this.reportLoadSequence) return; if (report) this.setReport(report); else { this.clearReport(); this.error.set('No persisted tokenizer report found.'); } this.loadingReport.set(null); },
      error: (error: unknown) => { if (sequence !== this.reportLoadSequence) return; this.error.set(errorMessage(error, 'Failed to load latest tokenizer report.')); this.loadingReport.set(null); },
    });
  }

  loadVocabulary(offset = 0, limit = 500): void {
    const reportId = this.report()?.report_id;
    if (reportId === undefined) return;
    this.api.vocabularyPage(reportId, offset, limit).pipe(takeUntilDestroyed(this.destroyRef)).subscribe({
      next: (page) => { if (this.report()?.report_id === reportId) this.vocabulary.set(page); },
      error: (error: unknown) => this.error.set(errorMessage(error, 'Failed to load tokenizer vocabulary.')),
    });
  }

  upload(file: File): void {
    this.uploading.set(true);
    this.error.set(null);
    this.api.upload(file).pipe(takeUntilDestroyed(this.destroyRef)).subscribe({
      next: () => { this.reload(); this.uploading.set(false); },
      error: (error: unknown) => { this.error.set(errorMessage(error, 'Failed to upload tokenizer.')); this.uploading.set(false); },
    });
  }

  download(request: TokenizerDownloadRequest): void {
    this.downloadWarning.set(null);
    this.startJob('tokenizer_download', request.tokenizers.join(', '), this.api.download(request), this.view.mark());
  }

  remove(tokenizerName: string): void {
    if (this.busy() || this.reportingTokenizers().includes(tokenizerName)) return;
    this.cancelReportLoad();
    this.removing.set(tokenizerName);
    this.error.set(null);
    this.api.delete(tokenizerName).pipe(takeUntilDestroyed(this.destroyRef)).subscribe({
      next: () => { this.removeFromState(tokenizerName); this.reload(); this.removing.set(null); },
      error: (error: unknown) => {
        if (isNotFoundError(error)) {
          this.removeFromState(tokenizerName);
          this.reload();
        } else this.error.set(errorMessage(error, 'Failed to remove tokenizer.'));
        this.removing.set(null);
      },
    });
  }

  private startReport(tokenizerName: string, mark: number): void {
    this.startJob('tokenizer_report', tokenizerName, this.api.generateReport({ tokenizer_name: tokenizerName }), mark);
  }

  private startJob(type: JobType, subject: string, request$: Observable<JobStartResponse>, mark: number): void {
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
    // A failed or cancelled download may still have saved some tokenizers.
    if (outcome.type === 'tokenizer_download') this.reload();
    if (outcome.state === 'failed') this.error.set(outcome.error || failure);
    if (outcome.state !== 'completed') return;

    if (outcome.type === 'tokenizer_download') {
      const { failed } = outcome.result as TokenizerDownloadResponse;
      if (failed?.length) this.downloadWarning.set(`Some tokenizers could not be downloaded: ${failed.join(', ')}`);
      return;
    }
    const report = outcome.result as TokenizerReportResponse;
    this.markReported(report);
    const shown = this.report()?.tokenizer_name ?? this.selectedTokenizer() ?? report.tokenizer_name;
    if (!(stillChosen ?? shown === report.tokenizer_name)) return;
    this.cancelReportLoad();
    this.setReport(report);
  }

  private cancelReportLoad(): void {
    this.reportLoadSequence += 1;
    this.loadingReport.set(null);
  }

  private removeFromState(tokenizerName: string): void {
    this.tokenizers.update((tokenizers) => tokenizers.filter((tokenizer) => tokenizer.tokenizer_name !== tokenizerName));
    if (this.selectedTokenizer() === tokenizerName) this.selectedTokenizer.set(null);
    if (this.report()?.tokenizer_name === tokenizerName) this.clearReport();
  }

  private markReported(report: TokenizerReportResponse): void {
    this.tokenizers.update((tokenizers) => tokenizers.map((tokenizer) => tokenizer.tokenizer_name === report.tokenizer_name
      ? { ...tokenizer, has_report: true, vocabulary_size: report.vocabulary_size }
      : tokenizer));
  }

  private setReport(report: TokenizerReportResponse): void {
    this.report.set(report);
    this.markReported(report);
    this.loadVocabulary();
  }

  private clearReport(): void {
    this.report.set(null);
    this.vocabulary.set(null);
  }
}
